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
CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
from sklearn.metrics import average_precision_score
from torchinfo import summary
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

def convnext_param_groups(
    model,
    backbone_lr,
    head_lr,
    decay=0.9,
    weight_decay=0.1):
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
        staged=False,
        image_size=800,
        upgrade_heads=False,
        seed=42):

        """Create a trainer and connect it to a dataset wrapper.

        Parameters
        ----------
        root : str or pathlib.Path
            Directory of detector-training ``.npz`` tiles.
        device : str
            Device used for model training and batch placement.
        staged : bool, default=False
            Use staged learning rates instead of scratch-training schedule.
        seed : int, default=42
            Random seed for reproducibility.
        """

        self.root = root
        self.dset = DatasetWrapper(root, seed)
        self.device = device
        self.pretrained_encoder = pretrained_encoder
        self.backbone_name = backbone_name
        self.staged = staged
        self.upgrade_heads = upgrade_heads
        self.image_size = image_size
        self.set_seed(seed)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch and NumPy, including all visible CUDA devices."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def build_model(self):
        return MaskRCNN(
            backbone_name=self.backbone_name,
            staged=self.staged,
            upgrade_heads=self.upgrade_heads,
            image_size=self.image_size)

    def build_optimizer(self, model, epochs, backbone_lr, head_lr):
        if model.staged:
            optimizer = build_staged_optimizer(model, weight_decay=1e-4)
            apply_training_stage(model, optimizer, 1)
            return optimizer, None

        if self.backbone_name == "convnextv2_tiny" and self.pretrained_encoder is not None:
            model.requires_grad_(True)
            optimizer = torch.optim.AdamW(convnext_param_groups(
                model, backbone_lr=backbone_lr, head_lr=head_lr, decay=0.8, weight_decay=0.1))
            warm = 5
            warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warm)
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warm, eta_min=1e-6)
            scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warm])
            return optimizer, scheduler

        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
        return optimizer, scheduler

    def report_lrs(self, optimizer):
        """Return a dictionary of learning rates for each parameter group."""
        return {f"group_{i}": param_group["lr"] for i, param_group in enumerate(optimizer.param_groups)}

    def save_paths(self, train_loader, val_loader, run, folded_out_region):
        """Save the training and validation paths for reproducibility."""
        train_loader.dataset.save_paths(
            run=run,
            name="train",
            folded_out_region=folded_out_region)

        val_loader.dataset.save_paths(
            run=run,
            name="val",
            folded_out_region=folded_out_region)

    def populate_model(self, model):
        encoder_path = Path(self.pretrained_encoder)

        if not encoder_path.is_file():
            raise FileNotFoundError(f"Pretrained encoder checkpoint not found: {encoder_path}")
        
        encoder_state = torch.load(encoder_path, map_location="cpu", weights_only=True)

        if self.backbone_name == "convnextv2_tiny":
            model.model.backbone.body.load_state_dict(encoder_state, strict=True)
        else:
            model.model.backbone.load_state_dict(encoder_state, strict=True)

        print(f"Loaded pretrained backbone from {encoder_path}")
        return model

    def summarise(self, model, train_loader, val_loader):
        """Print a summary of the model architecture and parameter counts."""

        print(f"Training on {len(train_loader.dataset)} samples, validating on {len(val_loader.dataset)} samples.")
        print(f"Training device: {self.device}; batches per epoch: {len(train_loader)}.", flush=True)
        print(f"Training with {len(train_loader)} batches of size {next(iter(train_loader)).__len__()}.")
        print(f'Input channels: {model.in_channels}.')
        images, targets = next(iter(train_loader))
        images = list(images)
        targets = [{k: v for k, v in t.items() if k != "_physical_resolution"} for t in targets]
        resolutions = torch.stack([t["resolution"] for t in targets])

        print('\nModel summary:\n')
        print(summary(
            model,
            input_data=[images, resolutions, targets],
            device=self.device,
            depth=4,
            col_names=["input_size", "output_size", "num_params", "trainable"],
            verbose=0), flush=True)

    def train_fold(
        self,
        folded_out_region,
        epochs=120,
        batch_size=8,
        out_path=None,
        run=None,
        random_train=False,
        test_size=0.2,
        num_workers=4,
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
        epochs : int, default=120
            Maximum number of epochs.
        batch_size : int, default=8
            Number of tiles per optimization batch.
        num_workers : int, default=4
            Number of data-loading worker processes.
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

        # save the training and validation paths for reproducibility and validity checks
        self.save_paths(train_loader, val_loader, run, folded_out_region)

        # build the model
        model = self.build_model()

        # populate weights (if pretrained_encoder is specified)
        if self.pretrained_encoder:
            model = self.populate_model(model)

        # report the model architecture and parameter counts for transparency during training
        self.summarise(model, train_loader, val_loader)

        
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
        patience = epochs if model.staged else 30
        bad_epochs = 0
        best_ap = -1.0
        best_state = None
        best_epoch = -1
        seen_resolutions = []
        object_sizes = []
        real_object_diameters = []

        if model.staged:
            current_stage = 1
            stage_start = {1: 0, 2: 35, 3: 60, 4: 80, 5: 100}
            stage_end = {1: 35, 2: 60, 3: 80, 4: 100, 5: epochs}

        optimizer, scheduler = self.build_optimizer(model, epochs, backbone_lr, head_lr)

        for epoch in range(epochs):
            if model.staged:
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
                if model.staged:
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
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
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
                best_epoch = epoch # remove +1 so that it is zero-indexed for saving metrics
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }

                froc, pr = metrics["froc_recall"], metrics["pr_precision"]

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
                    'recall_grid': RECALL_GRID,
                    'best_ap': best_ap,}

        np.savez_compressed(out_path / f"training_metrics_fold_{folded_out_region}.npz", **results)
        np.savez_compressed(
            out_path / "res_size_distributions.npz",
            seen_resolutions=np.asarray(seen_resolutions, dtype=np.float32),
            object_sizes=np.asarray(object_sizes, dtype=np.float32),
            real_object_diameters=np.concatenate(real_object_diameters))

        self.save_model(best_state, out_path, folded_out_region)

        return results, best_state 

    def LORO_CV(self, regions, out_path, epochs=50, batch_size=8, num_workers=4, run=None):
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
                num_workers=num_workers,
                run=run)

        np.savez_compressed(out_path / "LORO_CV_results.npz", **results)
        

    def random_split(
        self,
        out_path,
        epochs=50,
        batch_size=8,
        exclude_region=None,
        test_size=0.2,
        num_workers=4,
        run=None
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
            run=run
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

    def __init__(self, root, device, encoder):
        """Create a veto trainer connected to candidate-level training data."""

        self.root = root
        self.dset = VetoDatasetWrapper(root)
        self.device = device
        self.encoder = encoder
        self.set_seed(42)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch and NumPy, including all visible CUDA devices."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self, folded_out_region, epochs, batch_size, out_path, veto_threshold=0.5, resume_from=None, resume=None):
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

        model = Vetoer(n_regions=len(self.dset.normalization_stats["regions"]), pretrained_encoder=self.encoder)
        criterion = nn.BCEWithLogitsLoss()
        region_criterion = nn.CrossEntropyLoss()

        model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-5, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-7)

        if resume is not None:
            checkpoint = torch.load(resume, map_location='cuda')
            required_keys = {
                "state",
                "optimizer_state",
                "scheduler_state",
            }
            missing_keys = required_keys.difference(checkpoint)
            if missing_keys:
                missing = ", ".join(sorted(missing_keys))
                raise ValueError(f"Checkpoint is missing required state: {missing}")
    
            start_epoch = resume_from
            if start_epoch >= epochs:
                raise ValueError(
                    f"Checkpoint is at epoch {start_epoch}; --epochs must be greater "
                    "to continue training."
                )
            model.load_state_dict(checkpoint["state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
    
            print(f"Resuming from epoch {start_epoch} using {resume}")

        train_losses = []
        val_losses = []
        accuracies = []
        precisions = []
        recalls = []
        f1s = []
        aps = []
        best_ap, best_epoch = -1.0, 0
        best_state = None
        patience = 20
        bad_epochs = 0

        print("Starting training...", flush=True)
        for epoch in range(epochs):

            model.train()
            train_loss = 0.0

            for context, candidate, mask, scalars, labels, region in train_loader:
                context = context.to(self.device)
                candidate = candidate.to(self.device)
                mask = mask.to(self.device)
                scalars = scalars.to(self.device)
                labels = labels.to(self.device)
                region = region.to(self.device)


                optimizer.zero_grad()
                logits, region_logits = model(candidate, mask, context, scalars)
                cls_loss = criterion(logits.squeeze(1), labels)
                loss = cls_loss + region_criterion(region_logits, region)
                loss.backward()
                optimizer.step()
                train_loss += cls_loss.item()

            train_loss /= len(train_loader)
            train_losses.append(train_loss)

            model.eval()
            val_loss = 0.0
            all_labels, all_probs = [], []

            with torch.no_grad():
                for context, candidate, mask, scalars, labels, _ in val_loader:
                    labels = labels.to(self.device)
                    logits, _ = model(
                        candidate.to(self.device),
                        mask.to(self.device),
                        context.to(self.device),
                        scalars.to(self.device))
                    
                    logits = logits.squeeze(1)
                    val_loss += criterion(logits, labels).item()
                    all_probs.extend(torch.sigmoid(logits).cpu().tolist())
                    all_labels.extend(labels.cpu().tolist())

            val_loss /= len(val_loader)
            val_losses.append(val_loss)
            scheduler.step()

            all_labels = np.array(all_labels)
            all_probs = np.array(all_probs)
            all_preds = all_probs > veto_threshold

            ap = average_precision_score(all_labels, all_probs)
            aps.append(ap)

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
                f"Average Precision: {ap:.4f}",
                flush=True)

            if ap > best_ap:
                best_ap, best_epoch = ap, epoch + 1
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
                print(f"New best model at epoch {best_epoch} with AP={best_ap:.4f}")
                opt_state = copy.deepcopy(optimizer.state_dict())
                sched_state = copy.deepcopy(scheduler.state_dict())
                self.save_checkpoint(best_state, out_path, opt_state, sched_state, folded_out_region)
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
            "aps": aps,
            "f1s": f1s}

        self.save_model(best_state, out_path, folded_out_region)
        print(f"Saved model with best AP: {best_ap:.4f} from epoch {best_epoch}")
        np.savez_compressed(out_path / f"veto_training_metrics_fold_{folded_out_region}.npz", **results)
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

    def save_checkpoint(self, state, out_path, opt_state, sched_state, folded_out_region):
        """Save veto weights with normalization and fold metadata."""
        print('saving checkpoint...')
        norm_stats = self.dset.normalization_stats
        out = {'state': state,
               'norm_stats': norm_stats,
               'optimizer_state': opt_state,
               'scheduler_state': sched_state,
               'folded_out_region': folded_out_region}

        torch.save(out, out_path / f"Vetoer_checkpoint.pt")

        print(f"Saved Vetoer checkpoint to {out_path / f'Vetoer_checkpoint.pt'}")

        return