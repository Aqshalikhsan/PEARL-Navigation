"""
Stage 1: HAA-UQ Perception Training.

Trains CNN + HAA-UQ on Oil Palm datasets (V1, V2, Simulation).
Run:
    python training/train_haauq.py --config configs/config_haauq.yaml
"""

from training.logger import TrainLogger
from perception.haauq import HAAUQ
from perception.cnn_encoder import CNNEncoder
from tqdm import tqdm
from torchvision import transforms
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from sklearn.metrics import (cohen_kappa_score, f1_score, recall_score,
                             roc_auc_score)
from PIL import Image
import yaml
import torch.optim as optim
import torch.nn as nn
import torch
import numpy as np
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ─────────────────────────────────────────────────────────────────────────────
class OilPalmDataset(Dataset):
    """
    Simple folder-based dataset.
    Structure: data/<split>/class_0/ and data/<split>/class_1/
    """

    def __init__(self, root: str, split: str = "train", transform=None):
        self.transform = transform
        self.samples = []
        split_dir = os.path.join(root, split)
        if not os.path.isdir(split_dir):
            print(f"[Dataset] {split_dir} not found — using empty dataset.")
            return
        for label, cls in enumerate(sorted(os.listdir(split_dir))):
            cls_dir = os.path.join(split_dir, cls)
            if not os.path.isdir(cls_dir):
                continue
            for fn in os.listdir(cls_dir):
                if fn.lower().endswith((".jpg", ".jpeg", ".png")):
                    self.samples.append((os.path.join(cls_dir, fn), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ─────────────────────────────────────────────────────────────────────────────
def build_transforms(cfg: dict, train: bool):
    mean = cfg["training"].get("normalize_mean", [0.485, 0.456, 0.406])
    std = cfg["training"].get("normalize_std", [0.229, 0.224, 0.225])
    size = cfg["training"].get("image_size", [224, 224])

    t_list = [transforms.Resize(size)]
    if train:
        if cfg["training"].get("random_flip", True):
            t_list.append(transforms.RandomHorizontalFlip())
        if cfg["training"].get("random_crop", True):
            t_list.append(transforms.RandomCrop(size, padding=16))
        if cfg["training"].get("color_jitter", True):
            t_list.append(transforms.ColorJitter(0.4, 0.4, 0.4, 0.1))
    t_list += [transforms.ToTensor(), transforms.Normalize(mean, std)]
    return transforms.Compose(t_list)


def build_datasets(cfg: dict):
    data_root = cfg["training"]["data_root"]
    dataset_names = cfg["training"]["datasets"]
    t_train = build_transforms(cfg, train=True)
    t_val = build_transforms(cfg, train=False)
    train_ds, val_ds = [], []
    for name in dataset_names:
        root = os.path.join(data_root, name)
        train_ds.append(OilPalmDataset(root, split="train", transform=t_train))
        val_ds.append(OilPalmDataset(root, split="val", transform=t_val))
    return ConcatDataset(train_ds), ConcatDataset(val_ds)


# ─────────────────────────────────────────────────────────────────────────────
class HAA_UQSystem(nn.Module):
    """Combined CNN + HAA-UQ perception system for training."""

    def __init__(self, cfg: dict):
        super().__init__()
        m = cfg["model"]
        self.cnn = CNNEncoder(
            backbone=m["cnn_backbone"],
            pretrained=m["cnn_pretrained"],
            embed_dim=m["embed_dim"],
            num_scales=m["num_scales"],
        )
        self.haauq = HAAUQ(
            embed_dim=m["embed_dim"],
            num_heads=m["num_heads"],
            num_layers=m["num_layers"],
            num_scales=m["num_scales"],
            mlp_ratio=m["mlp_ratio"],
            similarity_threshold=m["similarity_threshold"],
            uncertainty_influence=m["uncertainty_influence"],
            uncertainty_head_hidden=m["uncertainty_head_hidden"],
            num_classes=m["num_classes"],
            dropout=m["dropout"],
        )

    def forward(self, x):
        features = self.cnn(x)
        Z_t, sigma_t, logits = self.haauq(features)
        return logits, sigma_t


# ─────────────────────────────────────────────────────────────────────────────
def evaluate(model, loader, device, num_classes):
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            logits, _ = model(imgs)
            probs = torch.softmax(logits, dim=-1)
            preds = logits.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    acc = (all_preds == all_labels).mean() * 100
    f1 = f1_score(all_labels, all_preds,
                  average="weighted", zero_division=0) * 100
    recall = (
        recall_score(all_labels, all_preds,
                     average="weighted", zero_division=0) * 100
    )
    kappa = (
        cohen_kappa_score(all_labels, all_preds) * 100
        if len(set(all_labels)) > 1
        else 0.0
    )
    try:
        auc = roc_auc_score(all_labels, all_probs, multi_class="ovr") * 100
    except Exception:
        auc = 0.0

    return {"accuracy": acc, "f1": f1, "auc": auc, "recall": recall, "kappa": kappa}


def train(cfg_path: str):
    # Load config
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_haauq] Device: {device}")

    # Data
    train_ds, val_ds = build_datasets(cfg)
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]
    train_loader = DataLoader(
        train_ds, bs, shuffle=True, num_workers=nw, pin_memory=True
    )
    val_loader = DataLoader(val_ds, bs, shuffle=False,
                            num_workers=nw, pin_memory=True)
    print(f"[train_haauq] Train: {len(train_ds)} | Val: {len(val_ds)}")

    # Model
    model = HAA_UQSystem(cfg).to(device)

    # Optimizer + scheduler
    lr = cfg["training"]["learning_rate"]
    wd = cfg["training"]["weight_decay"]
    opt = optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    sched_type = cfg["training"].get("lr_scheduler", "cosine")
    if sched_type == "cosine":
        sched = optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=cfg["training"]["num_epochs"]
        )
    else:
        sched = optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.5)

    warmup_epochs = cfg["training"].get("warmup_epochs", 5)
    warmup_sched = optim.lr_scheduler.LinearLR(
        opt, start_factor=0.1, total_iters=warmup_epochs
    )

    # Loss
    cls_loss_fn = nn.CrossEntropyLoss()
    w_cls = cfg["training"].get("loss_cls_weight", 1.0)
    w_unc = cfg["training"].get("loss_uncertainty_weight", 0.1)

    # Logger
    logger = TrainLogger(cfg["logging"]["log_dir"], tag="HAA-UQ")
    save_dir = cfg["checkpoint"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    best_acc = 0.0
    num_classes = cfg["model"]["num_classes"]

    for epoch in range(1, cfg["training"]["num_epochs"] + 1):
        model.train()
        epoch_loss = []

        with tqdm(
            train_loader, desc=f"Epoch {epoch}/{cfg['training']['num_epochs']}"
        ) as pbar:
            for imgs, labels in pbar:
                imgs, labels = imgs.to(device), labels.to(device)
                opt.zero_grad()

                logits, sigma_t = model(imgs)

                # Classification loss
                loss_cls = cls_loss_fn(logits, labels)
                # Uncertainty regularization: encourage non-degenerate sigma
                loss_unc = -sigma_t.abs().mean()
                loss = w_cls * loss_cls + w_unc * loss_unc

                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()

                epoch_loss.append(loss.item())
                logger.record("train/loss", loss.item())
                logger.record("train/loss_cls", loss_cls.item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        # LR schedule
        if epoch <= warmup_epochs:
            warmup_sched.step()
        else:
            sched.step()

        # Validation
        metrics = evaluate(model, val_loader, device, num_classes)
        print(
            f"  Val → ACC={metrics['accuracy']:.2f}% | F1={metrics['f1']:.2f}% | "
            f"AUC={metrics['auc']:.2f}% | Recall={metrics['recall']:.2f}% | "
            f"Kappa={metrics['kappa']:.2f}%"
        )
        for k, v in metrics.items():
            logger.record(f"val/{k}", v)
        logger.record("train/loss_epoch", float(np.mean(epoch_loss)))
        logger.dump(step=epoch)

        # Checkpoint
        if epoch % cfg["checkpoint"]["save_every"] == 0:
            ckpt_path = os.path.join(save_dir, f"haauq_ep{epoch}.pth")
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "opt": opt.state_dict(),
                    "metrics": metrics,
                },
                ckpt_path,
            )

        # Best model
        if metrics["accuracy"] > best_acc:
            best_acc = metrics["accuracy"]
            torch.save(
                {"epoch": epoch, "model": model.state_dict(), "metrics": metrics},
                os.path.join(save_dir, "best_haauq.pth"),
            )
            print(f"  ✓ Best model saved (ACC={best_acc:.2f}%)")

    logger.close()
    print(f"[train_haauq] Done. Best ACC = {best_acc:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_haauq.yaml")
    args = parser.parse_args()
    train(args.config)
