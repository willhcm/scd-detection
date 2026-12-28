"""Training loops for the Mask R-CNN detector and the veto classifier.

Both save normalisation stats in the checkpoint, because inference must normalise tiles the same way.
"""

from pathlib import Path
import copy

from sklearn.metrics import average_precision_score
from torchinfo import summary
from tqdm import tqdm
import torch
import torch.nn as nn
import numpy as np

from scd.modelling.maskrcnn import MaskRCNN
from scd.modelling.veto import Vetoer
from scd.utils.datasets import DatasetWrapper, VetoDatasetWrapper
from scd.utils.training import FP_GRID, RECALL_GRID, evaluate_maskrcnn_metrics, build_staged_optimizer, apply_training_stage, set_stage_progress, val_loss

REPO_ROOT = Path(__file__).resolve().parents[3]

def convnext_param_groups(
    model,
    backbone_lr,
    head_lr,
    decay=0.9,
    weight_decay=0.1):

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
    """Trains the Mask R-CNN detector from .npz tiles."""

    def __init__(
        self,
        root,
        device,
        pretrained_encoder=None,
        staged=False,
        image_size=800,
        seed=42):

        """root: directory of .npz training tiles.
        device: training device, as a string.
        pretrained_encoder: optional ConvNeXt V2 encoder state dict.
        staged: unfreeze the backbone in stages instead of training end to end.
        image_size: detector input size in pixels.
        seed: seed for the split, PyTorch and NumPy.
        """

        self.root = root
        self.dset = DatasetWrapper(root, seed)
        self.device = device
        self.pretrained_encoder = pretrained_encoder
        self.staged = staged
        self.image_size = image_size
        self.set_seed(seed)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch, CUDA and NumPy."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def build_model(self):
        return MaskRCNN(
            staged=self.staged,
            image_size=self.image_size)

    def build_optimizer(self, model, epochs, backbone_lr, head_lr):
        if model.staged:
            optimizer = build_staged_optimizer(model, weight_decay=1e-4)
            apply_training_stage(model, optimizer, 1)
            return optimizer, None

        model.requires_grad_(True)

        optimizer = torch.optim.AdamW(convnext_param_groups(
            model, backbone_lr=backbone_lr, head_lr=head_lr, decay=0.8, weight_decay=0.1))
        warm = 5
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.01, total_iters=warm)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs - warm, eta_min=1e-6)
        scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, [warmup, cosine], milestones=[warm])
        return optimizer, scheduler

    def report_lrs(self, optimizer):
        """Return the learning rate of each parameter group."""
        return {f"group_{i}": param_group["lr"] for i, param_group in enumerate(optimizer.param_groups)}

    def populate_model(self, model):
        encoder_path = Path(self.pretrained_encoder)

        if not encoder_path.is_file():
            raise FileNotFoundError(f"Pretrained encoder checkpoint not found: {encoder_path}")
        
        encoder_state = torch.load(encoder_path, map_location="cpu", weights_only=True)

        model.model.backbone.body.load_state_dict(encoder_state, strict=True)


        print(f"Loaded pretrained backbone from {encoder_path}")
        return model

    def summarise(self, model, train_loader, val_loader):
        """Print the dataset sizes and a model summary."""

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

        """Train and validate one split, saving metrics and the checkpoint with the best mask AP50.

        folded_out_region: region held out for validation. With random_train, it is excluded entirely instead.
        epochs: maximum epochs. Unstaged training stops after 50 epochs without improvement.
        out_path: output directory.
        random_train: use a random split instead of a region holdout.
        test_size: validation fraction for a random split.
        backbone_lr, head_lr: base learning rates for unstaged training. Backbone rates decay towards the stem.

        Returns (metrics, best state dict).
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

        # build the model
        model = self.build_model()

        # populate weights (if pretrained_encoder is specified)
        if self.pretrained_encoder:
            model = self.populate_model(model)
        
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
        patience = epochs if model.staged else 50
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

        # report the model architecture and parameter counts for transparency during training
        self.summarise(model, train_loader, val_loader)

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

    def LORO_CV(self, regions, out_path, epochs=120, batch_size=8, num_workers=4, run=None):
        """Leave-one-region-out: run train_fold once per region.

        Each fold is saved to out_path/fold_<region>, with all results in LORO_CV_results.npz.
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
        epochs=120,
        batch_size=8,
        exclude_region=None,
        test_size=0.2,
        num_workers=4,
        run=None
    ):
        """Train on one random split, saving to out_path/random_split. exclude_region is left out of both sets."""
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
        """Save detector weights, normalisation stats and split paths to MaskRCNN.pt."""
        out = {'model_state_dict': state, 
               'norm_stats': self.dset.normalization_stats,
               'train_paths': [str(p) for p in self.dset.train_paths],
               'val_paths': [str(p) for p in self.dset.val_paths],
               'folded_out_region': folded_out_region}

        torch.save(out, out_path / f"MaskRCNN.pt")

class VetoTrainer():
    """Trains the veto classifier that filters detector candidates."""

    def __init__(self, root, device, encoder):
        """root: directory of candidate .npz files.
        encoder: path to a pretrained ViT encoder state dict.
        """

        self.root = root
        self.dset = VetoDatasetWrapper(root)
        self.device = device
        self.encoder = encoder
        self.set_seed(42)

    @staticmethod
    def set_seed(seed):
        """Seed PyTorch, CUDA and NumPy."""
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def train(self, folded_out_region, epochs, batch_size, out_path, veto_threshold=0.5, resume=None):
        """Train the veto classifier and save the model with the best average precision.

        folded_out_region: region held out for validation, or None for a random 80/20 split.
        veto_threshold: only used for the reported accuracy, precision, recall and F1.
        resume: Vetoer_checkpoint.pt to continue from, starting at the epoch after it was saved. epochs is the total, not the number to add.

        Returns per-epoch metrics.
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

        start_epoch, best_ap, best_epoch, best_state = 0, -1.0, 0, None

        if resume is not None:
            checkpoint = torch.load(resume, map_location=self.device)
            if checkpoint["folded_out_region"] != folded_out_region:
                raise ValueError(f"Checkpoint held out {checkpoint['folded_out_region']}, but this run holds out {folded_out_region}.")
            model.load_state_dict(checkpoint["state"])
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            scheduler.load_state_dict(checkpoint["scheduler_state"])
            scheduler.T_max = epochs # loading restores the old T_max, so reset it in case epochs has changed

            start_epoch = scheduler.last_epoch # the scheduler steps once per epoch
            if start_epoch >= epochs:
                raise ValueError(f"Checkpoint is at epoch {start_epoch}, so epochs must be greater to continue training.")
            best_ap, best_epoch, best_state = checkpoint.get("best_ap", -1.0), start_epoch, copy.deepcopy(model.state_dict())
            print(f"Resuming after epoch {start_epoch} using {resume}")

        train_losses = []
        val_losses = []
        accuracies = []
        precisions = []
        recalls = []
        f1s = []
        aps = []
        patience = 20
        bad_epochs = 0

        print("Starting training...", flush=True)
        for epoch in range(start_epoch, epochs):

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
                self.save_checkpoint(best_state, out_path, opt_state, sched_state, folded_out_region, best_ap)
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
        """Save veto weights and normalisation stats to Vetoer.pt."""
        print('saving model...')
        norm_stats = self.dset.normalization_stats
        out = {'state': state,
               'norm_stats': norm_stats,
               'folded_out_region': folded_out_region}

        torch.save(out, out_path / f"Vetoer.pt")

        print(f"Saved Vetoer model to {out_path / f'Vetoer.pt'}")

        return

    def save_checkpoint(self, state, out_path, opt_state, sched_state, folded_out_region, best_ap):
        """Save veto weights, normalisation stats, optimiser and scheduler to Vetoer_checkpoint.pt."""
        print('saving checkpoint...')
        norm_stats = self.dset.normalization_stats
        out = {'state': state,
               'norm_stats': norm_stats,
               'optimizer_state': opt_state,
               'scheduler_state': sched_state,
               'best_ap': float(best_ap),
               'folded_out_region': folded_out_region}

        torch.save(out, out_path / f"Vetoer_checkpoint.pt")

        print(f"Saved Vetoer checkpoint to {out_path / f'Vetoer_checkpoint.pt'}")

        return