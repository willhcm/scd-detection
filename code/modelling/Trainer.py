"""Training orchestration for the Mask R-CNN and veto models.

The trainers sit between the dataset wrappers in
``loaders.DatasetTools`` and the model implementations in this package.
``DatasetWrapper`` supplies batches of four-band DEM tiles, instance targets,
and training-set normalization statistics to :class:`Trainer`. The resulting
Mask R-CNN checkpoint preserves those statistics because deployment must
normalize inference tiles in exactly the same way.

``VetoDatasetWrapper`` and :class:`VetoTrainer` form the second training
stage. They load candidate/context samples generated from Mask R-CNN
predictions, train :class:`modelling.Veto.Vetoer`, and save its weights with
the corresponding normalization statistics for the deployment veto stage.
"""

from pathlib import Path
import sys
from xml.parsers.expat import model
CODE_DIR = Path("../../code").resolve()
sys.path.insert(0, str(CODE_DIR))

from modelling.MaskRCNN import MaskRCNN
from modelling.Veto import Vetoer
from loaders.DatasetTools import DatasetWrapper, VetoDatasetWrapper
from helpers.MaskRCNNFunctions import FP_GRID, RECALL_GRID, evaluate_maskrcnn_metrics, build_staged_optimizer, apply_training_stage, collate_fn, set_stage_progress, val_loss
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
import copy
from tqdm import tqdm
REPO_ROOT = Path(__file__).resolve().parent.parent

import re

def vit_param_groups(model, depth, backbone_lr, head_lr, decay=0.9, weight_decay=1e-4):
    encoder = model.model.backbone.body.encoder
    encoder_ids = {id(p) for p in encoder.parameters()}
    block_re = re.compile(r"blocks\.(\d+)\.")

    groups = {}

    def add(params_key, lr, wd, name, p):
        g = groups.setdefault(params_key, {"params": [], "lr": lr, "weight_decay": wd})
        g["params"].append(p)

    for name, p in encoder.named_parameters():
        if not p.requires_grad:
            continue
        m = block_re.search(name)
        if m:
            layer = int(m.group(1)) + 1
        elif name.startswith(("patch_embed", "pos_embed", "cls_token")):
            layer = 0
        else:
            layer = depth + 1
        lr = backbone_lr * decay ** (depth + 1 - layer)
        wd = 0.0 if (p.ndim == 1 or name.endswith(".bias")) else weight_decay
        add((layer, wd), lr, wd, name, p)

    rest = [p for p in model.parameters() if id(p) not in encoder_ids and p.requires_grad]
    return list(groups.values()) + [{"params": rest, "lr": head_lr, "weight_decay": weight_decay}]

def convnext_param_groups(
    model,
    backbone_lr,
    head_lr,
    decay=0.9,
    weight_decay=0.1,
):
    if model.backbone_name != "convnextv2_tiny":
        raise ValueError("ConvNeXt parameter groups require backbone_name='convnextv2_tiny'")

    backbone = model.model.backbone.body
    layers = [
        (backbone.stem_0, backbone.stem_1),
        (backbone.stages_0,),
        (backbone.stages_1,),
        (backbone.stages_2,),
        (backbone.stages_3,),
    ]

    layer_for_param = {}
    for layer_index, modules in enumerate(layers):
        for module in modules:
            for parameter in module.parameters():
                layer_for_param[id(parameter)] = layer_index

    groups = {}
    backbone_ids = {id(parameter) for parameter in backbone.parameters()}

    for name, parameter in backbone.named_parameters():
        if not parameter.requires_grad:
            continue

        layer_index = layer_for_param.get(id(parameter))
        if layer_index is None:
            raise ValueError(f"Unmapped ConvNeXt encoder parameter: {name}")

        lr = backbone_lr * decay ** (len(layers) - 1 - layer_index)
        wd = 0.0 if parameter.ndim == 1 or name.endswith(".bias") else weight_decay
        key = (layer_index, wd)
        group = groups.setdefault(
            key,
            {"params": [], "lr": lr, "weight_decay": wd},
        )
        group["params"].append(parameter)

    head_params = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad and id(parameter) not in backbone_ids
    ]
    if head_params:
        groups[("heads", weight_decay)] = {
            "params": head_params,
            "lr": head_lr,
            "weight_decay": weight_decay,
        }

    return list(groups.values())

class Trainer():
    """Train the Mask R-CNN detector from tiled ``.npz`` training data.

    The dataset wrapper owns splitting, metadata analysis, normalization, and
    batch collation. This class owns the optimization loop, validation
    metrics, staged unfreezing, early stopping, and checkpoint packaging.
    Methods that create folds all eventually call :meth:`train_fold`, so the
    checkpoint and metric format stays consistent across training strategies.
    """

    def __init__(
        self,
        root,
        device,
        pretrained_encoder=None,
        backbone_name="resnet50",
        pretrained=False,
        vit_patch_size=16,
        vit_embed_dim=192,
        vit_depth=12,
        vit_num_heads=3,
        image_size=800,
        vit_drop_path_rate=0.1,
        upgrade_heads=False,
        encode_resolution=None):

        """Create a trainer and connect it to a dataset wrapper.

        Parameters
        ----------
        root : str or pathlib.Path
            Directory of detector-training ``.npz`` tiles.
        device : str
            Device used for model training and batch placement.
        pretrained : bool, default=False
            Initialize the ResNet-50 Mask R-CNN from TorchVision weights and
            use staged learning rates instead of scratch-training schedule.
        """
        self.root = root
        self.dset = DatasetWrapper(root)
        self.device = device
        self.pretrained_encoder = pretrained_encoder
        self.backbone_name = backbone_name
        self.pretrained = pretrained
        self.vit_patch_size = vit_patch_size
        self.vit_embed_dim = vit_embed_dim
        self.vit_depth = vit_depth
        self.vit_num_heads = vit_num_heads
        self.vit_drop_path_rate = vit_drop_path_rate
        self.upgrade_heads = upgrade_heads
        self.image_size = image_size
        self.set_seed(42)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch and NumPy, including all visible CUDA devices."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train_fold(
        self,
        folded_out_region,
        epochs=50,
        batch_size=8,
        out_path=None,
        random_train=False,
        exclude_region=None,
        test_size=0.2,
        num_workers=4,
        finetune_vit=False,
        backbone_lr=1e-4,
        head_lr=1e-3):

        """Train and validate one detector split.

        ``DatasetWrapper.get_loaders`` determines whether this is a geographic
        holdout or a random split, then returns augmented training batches and
        non-augmented validation batches using statistics computed from the
        training paths only. The best validation-loss state is saved together
        with those statistics so the checkpoint can be consumed by
        ``deployment.Deployer``.

        Parameters
        ----------
        folded_out_region : str or None
            Region excluded from training for a geographic holdout.
        epochs : int, default=50
            Maximum number of epochs.
        batch_size : int, default=8
            Number of tiles per optimization batch.
        num_workers : int, default=4
            Number of data-loading worker processes.
        finetune_vit : bool, default=False
            Backwards-compatible explicit ViT request. ViT and ConvNeXt
            automatically use fine-tuning when ``pretrained_encoder`` is set.
        backbone_lr, head_lr : float
            Base learning rates shared by both pretrained-encoder fine-tuning
            paths; each backbone retains its own parameter-group construction.
        out_path : pathlib.Path
            Directory for metrics, distributions, and the checkpoint.
        random_train : bool, default=False
            Request the random 80/20 split instead of a region holdout.
        exclude_region : str or None
            Retained for compatibility; the split is controlled by
            ``folded_out_region``.

        Returns
        -------
        tuple
            The metric dictionary and the best model state dictionary.
        """
        train_loader, val_loader = self.dset.get_loaders(
            folded_out_region,
            batch_size,
            random_train=random_train,
            test_size=test_size,
            num_workers=num_workers,
            pin_memory=self.device.startswith("cuda"))
        
        train_loader.dataset.record_stats = False
        train_loader.dataset.return_diagnostics = True
        val_loader.dataset.record_stats = False

        model = MaskRCNN(
            backbone_name=self.backbone_name,
            pretrained=self.pretrained,
            vit_patch_size=self.vit_patch_size,
            vit_embed_dim=self.vit_embed_dim,
            vit_depth=self.vit_depth,
            vit_num_heads=self.vit_num_heads,
            vit_drop_path_rate=self.vit_drop_path_rate,
            upgrade_heads=self.upgrade_heads,
            image_size=self.image_size)
        
        if finetune_vit and self.backbone_name != "vit":
            raise ValueError("ViT fine-tuning requires backbone_name='vit'")
        if finetune_vit and not self.pretrained_encoder:
            raise ValueError("ViT fine-tuning requires a pretrained encoder")
        if finetune_vit and self.pretrained:
            raise ValueError("ViT fine-tuning cannot use ResNet pretrained weights")
        finetune_encoder = (
            self.backbone_name in {"vit", "convnextv2_tiny"}
            and self.pretrained_encoder is not None
        )
        if self.pretrained_encoder:
            encoder_path = Path(self.pretrained_encoder)
            if not encoder_path.is_file():
                raise FileNotFoundError(
                    f"Pretrained encoder checkpoint not found: {encoder_path}"
                )
            encoder_state = torch.load(
                encoder_path,
                map_location="cpu",
                weights_only=True,
            )
            if self.backbone_name == "convnextv2_tiny":
                model.model.backbone.body.load_state_dict(
                    encoder_state,
                    strict=True,
                )
            elif self.backbone_name == "vit":
                model.model.backbone.body.encoder.load_state_dict(
                    encoder_state,
                    strict=True,
                )
            else:
                model.model.backbone.load_state_dict(
                    encoder_state,
                    strict=True,
                )
            print(f"Loaded pretrained backbone from {encoder_path}")

        print(f"Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples.")
        print(f"Training device: {self.device}; batches per epoch: {len(train_loader)}.", flush=True)
        print(f"Training with {len(train_loader)} batches of size {batch_size}.")
        print(f'Input channels: {model.in_channels}.')

        device = torch.device(self.device)
        model.to(device)

        train_losses = []
        val_losses = []
        val_precisions = []
        val_recalls = []
        val_f1s = []
        val_ious = []
        pixel_precisions = []
        pixel_recalls = []
        pixel_f1s = []
        mask_ap50s = []
        froc = pr = None
        bbox_ious = []
        patience = epochs if finetune_encoder else 30
        bad_epochs = 0
        best_ap = 0.0
        best_state = None
        best_epoch = -1
        seen_resolutions = []
        object_sizes = []
        real_object_diameters = []

        if finetune_encoder:
            if self.backbone_name == "vit":
                model.set_training_stage(stage="ViT")
                parameter_groups = vit_param_groups(
                    model,
                    self.vit_depth,
                    backbone_lr,
                    head_lr,
                    decay=0.8,
                    weight_decay=0.1)

            else:
                model.set_training_stage(stage="ConvNeXt")
                parameter_groups = convnext_param_groups(
                    model,
                    backbone_lr=backbone_lr,
                    head_lr=head_lr,
                    decay=0.8,
                    weight_decay=0.1,
                )

            optimizer = torch.optim.AdamW(parameter_groups)
            
            warm = 5
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.01, total_iters=warm)

            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - warm, eta_min=1e-6)

            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer, [warmup, cosine], milestones=[warm])
            
        elif model.pretrained:
            current_stage = 1
            stage_start = {1: 0, 2: 35, 3: 60, 4: 80, 5: 100}
            stage_end = {1: 35, 2: 60, 3: 80, 4: 100, 5: epochs}
            optimizer = build_staged_optimizer(model, weight_decay=1e-4)
            apply_training_stage(model, optimizer, current_stage)
            scheduler = None
            
        else:
            model.set_training_stage(stage=5)
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
                weight_decay=1e-4,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=epochs,
                eta_min=1e-6,
            )

        for epoch in range(epochs):
            if model.pretrained:
                if epoch == 35:
                    current_stage = 2
                    apply_training_stage(model, optimizer, current_stage)
                elif epoch == 60:
                    current_stage = 3
                    apply_training_stage(model, optimizer, current_stage)
                elif epoch == 80:
                    current_stage = 4
                    apply_training_stage(model, optimizer, current_stage)
                elif epoch == 100:
                    current_stage = 5
                    apply_training_stage(model, optimizer, current_stage)

                stage_begin = stage_start[current_stage]
                stage_finish = stage_end[current_stage]

            model.train()
            train_loss = 0.0
            train_loss_parts = {}

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}")

            for i, (images, targets) in enumerate(pbar):
                if model.pretrained:
                    frac = (
                        epoch - stage_begin + i / len(train_loader)
                    ) / (stage_finish - stage_begin)
                    set_stage_progress(optimizer, current_stage, frac)
                non_blocking = device.type == "cuda"
                # Save one epoch of diagnostics instead of growing them every epoch.
                if epoch == 0:
                    for target in targets:
                        physical_res = target.pop("_physical_resolution").item()
                        areas = target["area"].numpy()
                        seen_resolutions.append(target["resolution"].item())
                        sizes = np.sqrt(areas)
                        object_sizes.extend(sizes)
                        real_object_diameters.append(sizes * physical_res)
                else:
                    for target in targets:
                        target.pop("_physical_resolution")

                optimizer.zero_grad(set_to_none=True)
                images = [
                    img.to(device, non_blocking=non_blocking)
                    for img in images
                ]
                targets = [
                    {
                        k: v.to(device, non_blocking=non_blocking)
                        for k, v in t.items()
                    }
                    for t in targets
                ]

                resolutions = torch.stack(
                    [t["resolution"] for t in targets]
                ).to(device, non_blocking=non_blocking)
                
                loss_dict = model(images, resolutions, targets)
                for name, value in loss_dict.items():
                    detached_value = value.detach()
                    if name in train_loss_parts:
                        train_loss_parts[name] += detached_value
                    else:
                        train_loss_parts[name] = detached_value.clone()

                losses = sum(loss for loss in loss_dict.values())

                losses.backward()
                optimizer.step()

                loss_names = list(loss_dict)
                batch_loss_parts = dict(zip(
                    loss_names,
                    torch.stack(
                        [loss_dict[name].detach() for name in loss_names]
                    ).cpu().tolist(),
                ))
                loss_value = sum(batch_loss_parts.values())
                train_loss += loss_value

                pbar.set_postfix({
                    "loss": loss_value,
                    **batch_loss_parts,
                })

            train_loss /= len(train_loader)
            train_loss_parts = {
                name: (value / len(train_loader)).item()
                for name, value in train_loss_parts.items()
            }
            train_losses.append(train_loss)

            _val_loss, _ = val_loss(model, val_loader, device)
            val_losses.append(_val_loss)

            metrics = evaluate_maskrcnn_metrics(
                model,
                val_loader,
                device,
                mask_thresh=0.50,
                score_thresh=0.50)



            val_precisions.append(metrics["object_precision"])
            val_recalls.append(metrics["object_recall"])
            val_f1s.append(metrics["object_f1"])
            val_ious.append(metrics["pixel_iou"])
            pixel_precisions.append(metrics["pixel_precision"])
            pixel_recalls.append(metrics["pixel_recall"])
            pixel_f1s.append(metrics["pixel_f1"])
            bbox_ious.append(metrics["mean_box_iou"])
            mask_ap50s.append(metrics["mask_ap50"])
            froc, pr = metrics["froc_recall"], metrics["pr_precision"]

            print(
                f"Epoch {epoch+1:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {_val_loss:.4f} | "
                f"Box IoU: {metrics['mean_box_iou']:.4f} | "
                f"Mask AP50: {metrics['mask_ap50']:.4f} | "
                f"IoU: {metrics['pixel_iou']:.4f} | "
                f"Val P: {metrics['object_precision']:.4f} | "
                f"Val R: {metrics['object_recall']:.4f} | "
                f"Val F1: {metrics['object_f1']:.4f} | "
                f'FP: {metrics["fp"]} | '
                f'FN: {metrics["fn"]} | '
                f'TP: {metrics["tp"]} | ')

            if scheduler is not None:
                scheduler.step()

            if metrics['mask_ap50'] > best_ap:
                best_ap = metrics['mask_ap50']
                best_epoch = epoch + 1
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                tpr, fpr = metrics['tpr'], metrics['fpr']

                print(
                    f"Saved new best model at epoch {best_epoch} "
                    f"with Mask AP50={best_ap:.4f}"
                )
                bad_epochs = 0
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        results = {'train_losses': train_losses,
                   'val_losses': val_losses,
                   'val_recalls': val_recalls,
                   'val_precisions': val_precisions,
                   'val_ious': val_ious,
                   'val_f1s': val_f1s,
                   'pixel_recalls': pixel_recalls,
                   'pixel_precisions': pixel_precisions,
                   'pixel_f1s': pixel_f1s,
                   'bbox_ious': bbox_ious,
                   'Mask AP50': mask_ap50s,
                   'best_epoch': best_epoch,
                   'froc_recall': froc,
                    'pr_precision': pr,
                    'fp_grid': FP_GRID,
                    'recall_grid': RECALL_GRID,}

        np.savez_compressed(out_path / f"training_metrics_fold_{folded_out_region}.npz", **results)
        np.savez_compressed(
            out_path / "res_size_distributions.npz",
            seen_resolutions=np.asarray(seen_resolutions, dtype=np.float32),
            object_sizes=np.asarray(object_sizes, dtype=np.float32),
            real_object_diameters=np.concatenate(real_object_diameters))

        self.save_model(best_state, out_path, folded_out_region)

        return results, best_state 

    def LORO_CV(self, regions, out_path, epochs=50, batch_size=8, num_workers=4):
        """Run :meth:`train_fold` once for each held-out region.

        Each fold receives its own directory and checkpoint. A compressed
        aggregate archive is written at ``out_path/LORO_CV_results.npz``;
        this method itself returns no value.
        """
        results = {}
        for region in regions: # where region is the region being folded out.
            fold_out_path = out_path / f"fold_{region}"
            fold_out_path.mkdir(parents=True, exist_ok=True)
            print(f"\n holding out {region}")
            results[region] = self.train_fold(
                region,
                out_path=fold_out_path,
                epochs=epochs,
                batch_size=batch_size,
                num_workers=num_workers)

        np.savez_compressed(out_path / "LORO_CV_results.npz", **results)
        

    def random_split(
        self,
        out_path,
        epochs=50,
        batch_size=8,
        exclude_region=None,
        test_size=0.2,
        num_workers=4,
    ):
        """Train one reproducible random 80/20 split.

        The split is delegated to :class:`DatasetWrapper`, and all outputs are
        placed below ``out_path/random_split``. The additional
        ``random_split_results.npz`` archive contains the fold metrics.
        """
        fold_out_path = out_path / "random_split"
        fold_out_path.mkdir(parents=True, exist_ok=True)

        results, state = self.train_fold(
            folded_out_region=exclude_region,
            epochs=epochs,
            batch_size=batch_size,
            out_path=fold_out_path,
            random_train=True,
            test_size=test_size,
            num_workers=num_workers,
        )

        np.savez_compressed(fold_out_path / "random_split_results.npz", **results)

        self.save_model(state, fold_out_path, exclude_region)

    def save_model(self, state, out_path, folded_out_region):
        """Save detector weights with normalization metadata for deployment."""
        out = {'model_state_dict': state, 
               'norm_stats': self.dset.normalization_stats,
               'folded_out_region': folded_out_region,
               'backbone_name': self.backbone_name,
               'upgrade_heads': self.upgrade_heads}

        torch.save(out, out_path / f"MaskRCNN.pt")

class VetoTrainer():
    """Train the classifier that filters detector candidates.

    ``VetoDatasetWrapper`` partitions candidate samples, estimates statistics
    from the training partition, and returns batches shaped for
    :class:`modelling.Veto.Vetoer`. The saved ``Vetoer.pt`` checkpoint stores
    both the classifier state and those statistics, matching the structure
    expected by ``deployment.Deployer``.
    """

    def __init__(self, root, device):
        """Create a veto trainer connected to candidate-level training data."""

        self.root = root
        self.dset = VetoDatasetWrapper(root)
        self.device = device
        self.set_seed(42)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch and NumPy, including all visible CUDA devices."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self, folded_out_region, epochs, batch_size, out_path, veto_threshold=0.5):
        """Train, validate, and save the candidate veto classifier.

        The wrapper supplies context images, candidate masks, scalar features,
        and binary labels. Validation predictions are thresholded only for
        reporting metrics; optimization uses the raw logits and
        ``BCEWithLogitsLoss``. The best validation-loss state is saved with
        normalization metadata for inference.

        Returns
        -------
        dict
            Per-epoch loss, accuracy, precision, recall, and F1 histories.
        """

        random_train = folded_out_region is None
        train_loader, val_loader = self.dset.get_loaders(random_train=random_train, folded_out_region=folded_out_region, batch_size=batch_size)
        if len(train_loader) == 0 or len(val_loader) == 0:
            raise RuntimeError("Veto training requires non-empty train and validation loaders.")
        if epochs < 1:
            raise ValueError("epochs must be at least 1.")
        print(f"Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples.")

        model = Vetoer()
        criterion = nn.BCEWithLogitsLoss()

        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

        train_losses = []
        val_losses = []
        accuracies = []
        precisions = []
        recalls = []
        f1s = []
        best_loss = 100000
        best_state = None
        patience = 20
        bad_epochs = 0

        print("Starting training...", flush=True)
        for epoch in range(epochs):

            model.train()
            train_loss = 0.0

            for contexts, candidates, scalars, labels in train_loader:
                contexts = contexts.to(self.device)
                candidates = candidates.to(self.device)
                scalars = scalars.to(self.device)
                labels = labels.to(self.device)

                optimizer.zero_grad()
                outputs = model(contexts, candidates, scalars)
                loss = criterion(outputs.squeeze(), labels.float())
                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            train_loss /= len(train_loader)
            train_losses.append(train_loss)

            model.eval()
            val_loss = 0.0
            all_labels = []
            all_preds = []
            embeddings = []

            with torch.no_grad():
                for contexts, candidates, scalars, labels in val_loader:
                    contexts = contexts.to(self.device)
                    candidates = candidates.to(self.device)
                    scalars = scalars.to(self.device)
                    labels = labels.to(self.device)

                    outputs, embeds = model(contexts, candidates, scalars, return_embeddings=True)

                    embeddings.append(embeds.cpu())
                    loss = criterion(outputs.squeeze(), labels.float())
                    val_loss += loss.item()

                    preds = torch.sigmoid(outputs).squeeze() > veto_threshold
                    all_labels.extend(labels.cpu().view(-1).numpy())
                    all_preds.extend(preds.cpu().view(-1).numpy())

            scheduler.step()

            val_loss /= len(val_loader)
            val_losses.append(val_loss)

            # Calculate metrics
            all_labels = np.array(all_labels)
            all_preds = np.array(all_preds)

            accuracy = np.mean(all_labels == all_preds)
            precision = np.sum((all_preds == 1) & (all_labels == 1)) / (np.sum(all_preds == 1) + 1e-8)
            recall = np.sum((all_preds == 1) & (all_labels == 1)) / (np.sum(all_labels == 1) + 1e-8)
            f1_score = 2 * (precision * recall) / (precision + recall + 1e-8)

            accuracies.append(accuracy)
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1_score)

            print(
                f"Epoch {epoch+1:03d} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Accuracy: {accuracy:.4f} | "
                f"Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | "
                f"F1 Score: {f1_score:.4f}",
                flush=True)

            if val_loss < best_loss:
                best_loss = copy.copy(val_loss)
                best_state = copy.deepcopy(model.state_dict()) # prevents accidental overwriting of best model state with more training epochs.
                bad_epochs = 0
                print(f"New best model at epoch {epoch+1} with Val Loss={best_loss:.4f}")
            else:
                bad_epochs += 1

            if bad_epochs >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        results = {
            "train_losses": train_losses,
            "val_losses": val_losses,
            "accuracies": accuracies,
            "precisions": precisions,
            "recalls": recalls,
            "f1s": f1s
        }

        self.save_model(best_state, out_path, folded_out_region)
        print(f"Saving model with best loss: {best_loss:.4f} at epoch {epoch+1 - bad_epochs}")
        np.savez_compressed(out_path / f"veto_training_metrics_fold_{folded_out_region}.npz", **results)
        validation_embeddings = torch.cat(embeddings, dim=0).numpy()
        validation_labels = np.asarray(all_labels)
        np.savez_compressed(
            out_path / f"veto_embeddings.npz",
            embeddings=validation_embeddings,
            labels=validation_labels,
        )
        return results

    def save_model(self, state, out_path, folded_out_region):
        """Save veto weights with normalization and fold metadata."""
        print('saving model...')
        norm_stats = self.dset.normalization_stats
        out = {'state': state,
               'norm_stats': norm_stats,
               'folded_out_region': folded_out_region}

        torch.save(out, out_path / f"Vetoer.pt")

        print(f"Saved Vetoer model to {out_path / f'Vetoer.pt'}")

        return


    