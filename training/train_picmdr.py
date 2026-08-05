"""
Stage 2: PI-CMDR Depth Refinement Training.

Self-supervised training using AirSim frame pairs + ground-truth depth
from DepthPerspective sensor.

Run:
    python training/train_picmdr.py --config configs/config_picmdr.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from glob import glob

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
from perception.depth_nets.midas_wrapper import MiDaSWrapper
from perception.picmdr import PICMDR
from training.logger import TrainLogger


# ─────────────────────────────────────────────────────────────────────────────
class DepthPairDataset(Dataset):
    """
    Dataset of (rgb_t, rgb_t+1, action, depth_gt) tuples
    collected from AirSim via scripts/collect_data.py
    """

    def __init__(self, root: str, img_h: int = 480, img_w: int = 640):
        self.img_h = img_h
        self.img_w = img_w
        # Expected structure: root/rgb_t/, root/rgb_t1/, root/depth_gt/, root/actions.npy
        self.rgb_t_files = sorted(glob(os.path.join(root, "rgb_t", "*.png")))
        self.rgb_t1_files = sorted(glob(os.path.join(root, "rgb_t1", "*.png")))
        self.depth_files = sorted(glob(os.path.join(root, "depth_gt", "*.npy")))
        actions_path = os.path.join(root, "actions.npy")
        self.actions = (
            np.load(actions_path)
            if os.path.exists(actions_path)
            else np.zeros((len(self.rgb_t_files), 2), np.float32)
        )
        n = min(len(self.rgb_t_files), len(self.rgb_t1_files), len(self.depth_files))
        self.rgb_t_files = self.rgb_t_files[:n]
        self.rgb_t1_files = self.rgb_t1_files[:n]
        self.depth_files = self.depth_files[:n]
        self.actions = self.actions[:n]
        print(f"[DepthPairDataset] {n} samples from {root}")

    def _load_img(self, path: str) -> torch.Tensor:
        img = cv2.imread(path)
        if img is None:
            img = np.zeros((self.img_h, self.img_w, 3), np.uint8)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.img_w, self.img_h))
        t = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        # ImageNet normalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        return (t - mean) / std

    def __len__(self):
        return len(self.rgb_t_files)

    def __getitem__(self, idx):
        img_t = self._load_img(self.rgb_t_files[idx])
        img_t1 = self._load_img(self.rgb_t1_files[idx])
        depth_gt = torch.from_numpy(
            np.load(self.depth_files[idx]).astype(np.float32)
        ).unsqueeze(
            0
        )  # (1, H, W)
        action = torch.from_numpy(self.actions[idx].astype(np.float32))  # (2,)
        return img_t, img_t1, action, depth_gt


# ─────────────────────────────────────────────────────────────────────────────
def depth_metrics(pred: torch.Tensor, gt: torch.Tensor):
    """Compute Abs Rel, RMSE, delta<1.25, scale consistency error."""
    mask = gt > 0.1
    p = pred[mask].clamp(1e-3)
    g = gt[mask]

    abs_rel = ((p - g).abs() / g).mean().item()
    rmse = ((p - g) ** 2).mean().sqrt().item()

    ratio = torch.max(p / g, g / p)
    delta = (ratio < 1.25).float().mean().item()

    # Scale consistency: median scaling
    scale = torch.median(g / p)
    sc_err = ((scale * p - g).abs() / g).mean().item()

    return {"abs_rel": abs_rel, "rmse": rmse, "delta_125": delta, "scale_err": sc_err}


# ─────────────────────────────────────────────────────────────────────────────
def build_depth_net(cfg: dict) -> nn.Module:
    backbone = cfg["model"]["depth_backbone"]
    pretrain = cfg["model"]["pretrained"]
    H = cfg["model"].get("image_height", 480)
    W = cfg["model"].get("image_width", 640)
    if backbone == "MiDaS":
        net = MiDaSWrapper(pretrained=pretrain)
        net.target_h, net.target_w = H, W
        return net
    elif backbone in ("DepthAnything", "ZoeDepth"):
        return DepthAnythingWrapper(pretrained=pretrain, target_h=H, target_w=W)
    else:
        # Fallback lightweight CNN
        return DepthAnythingWrapper(pretrained=False, target_h=H, target_w=W)


def train(cfg_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_picmdr] Device: {device}")

    # Dataset
    data_root = cfg["training"]["data_root"]
    bs = cfg["training"]["batch_size"]
    nw = cfg["training"]["num_workers"]

    dataset = DepthPairDataset(
        root=data_root,
        img_h=cfg["model"].get("image_height", 480),
        img_w=cfg["model"].get("image_width", 640),
    )
    n_val = max(1, int(0.1 * len(dataset)))
    n_train = len(dataset) - n_val
    train_ds, val_ds = torch.utils.data.random_split(dataset, [n_train, n_val])
    train_loader = DataLoader(
        train_ds, bs, shuffle=True, num_workers=nw, pin_memory=True
    )
    val_loader = DataLoader(val_ds, bs, shuffle=False, num_workers=nw, pin_memory=True)

    # Build PI-CMDR
    depth_net = build_depth_net(cfg).to(device)
    m = cfg["model"]
    picmdr = PICMDR(
        depth_net=depth_net,
        fx=m.get("focal_length", 320.0),
        fy=m.get("focal_length", 320.0),
        cx=m.get("cx", 320.0),
        cy=m.get("cy", 240.0),
        width=m.get("image_width", 640),
        height=m.get("image_height", 480),
        refinement_step=m.get("refinement_step", 0.01),
        confidence_beta=m.get("confidence_beta", 5.0),
        confidence_threshold=m.get("confidence_threshold", 0.5),
        refinement_iterations=m.get("refinement_iterations", 3),
        depth_output_dim=64,
    ).to(device)

    # Optimizer
    lr = cfg["training"]["learning_rate"]
    wd = cfg["training"]["weight_decay"]
    opt = optim.AdamW(picmdr.parameters(), lr=lr, weight_decay=wd)
    sched = optim.lr_scheduler.StepLR(
        opt,
        step_size=cfg["training"].get("lr_step_size", 10),
        gamma=cfg["training"].get("lr_gamma", 0.5),
    )

    w_repr = cfg["training"].get("loss_reproj_weight", 1.0)
    w_smth = cfg["training"].get("loss_smoothness_weight", 0.1)
    w_desc = cfg["training"].get("loss_descriptor_weight", 0.1)

    logger = TrainLogger(cfg["logging"]["log_dir"], tag="PI-CMDR")
    save_dir = cfg["checkpoint"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    best_abs_rel = 999.0

    for epoch in range(1, cfg["training"]["num_epochs"] + 1):
        picmdr.train()
        ep_loss = []

        with tqdm(
            train_loader, desc=f"Epoch {epoch}/{cfg['training']['num_epochs']}"
        ) as pbar:
            for img_t, img_t1, action, depth_gt in pbar:
                img_t = img_t.to(device)
                img_t1 = img_t1.to(device)
                action = action.to(device)
                depth_gt = depth_gt.to(device)

                opt.zero_grad()
                D_refined, C_t, C_bar, amb_ratio, d_t, L_reproj = picmdr(
                    img_t, img_t1, action
                )

                # Smoothness loss: penalize depth discontinuities
                dx = (D_refined[:, :, :, 1:] - D_refined[:, :, :, :-1]).abs().mean()
                dy = (D_refined[:, :, 1:, :] - D_refined[:, :, :-1, :]).abs().mean()
                L_smooth = dx + dy

                # Supervised depth loss (if GT available)
                mask = depth_gt > 0.1
                L_gt = (
                    nn.functional.l1_loss(D_refined[mask], depth_gt[mask])
                    if mask.sum() > 0
                    else torch.tensor(0.0, device=device)
                )

                # Descriptor scale loss: train the confidence-weighted depth
                # descriptor head to predict mean scene depth from d_t. Supports
                # scale consistency and keeps the descriptor head from staying
                # untrained.
                denom = mask.float().sum(dim=[1, 2, 3]).clamp(min=1.0)
                gt_mean = (depth_gt * mask).sum(dim=[1, 2, 3]) / denom
                pred_scale = picmdr.aux_scale_head(d_t).squeeze(-1)
                L_desc = nn.functional.mse_loss(pred_scale, gt_mean)

                # L_reproj follows Eq. (30) of the paper: an unnormalised sum of
                # squared residuals over V_t. That is the objective the inner
                # refinement of Eq. (31) descends, and it must stay unnormalised
                # there. For this outer multi-term loss it is divided by the
                # pixel count, so that w_repr remains comparable with the other
                # weights and independent of input resolution; without this the
                # summed term is orders of magnitude larger than L_gt, L_smooth
                # and L_desc and would be the only term actually optimised.
                n_pix = float(img_t.shape[-1] * img_t.shape[-2])
                loss = (
                    w_repr * (L_reproj / n_pix)
                    + w_smth * L_smooth
                    + L_gt
                    + w_desc * L_desc
                )
                loss.backward()
                nn.utils.clip_grad_norm_(picmdr.parameters(), 1.0)
                opt.step()

                ep_loss.append(loss.item())
                logger.record("train/loss", loss.item())
                logger.record("train/L_reproj", L_reproj.item())
                logger.record("train/L_desc", L_desc.item())
                logger.record("train/C_bar", C_bar.mean().item())
                logger.record("train/amb_ratio", amb_ratio.mean().item())
                pbar.set_postfix(loss=f"{loss.item():.4f}")

        sched.step()

        # Validation metrics
        picmdr.eval()
        all_m = {"abs_rel": [], "rmse": [], "delta_125": [], "scale_err": []}
        with torch.no_grad():
            for img_t, img_t1, action, depth_gt in val_loader:
                img_t = img_t.to(device)
                depth_gt = depth_gt.to(device)
                D_ref, *_ = picmdr(img_t)
                m = depth_metrics(D_ref, depth_gt)
                for k, v in m.items():
                    all_m[k].append(v)

        means = {k: float(np.mean(v)) for k, v in all_m.items()}
        print(
            f"  Val → Abs Rel={means['abs_rel']:.4f} | RMSE={means['rmse']:.4f} | "
            f"δ<1.25={means['delta_125']:.4f} | Scale Err={means['scale_err']:.4f}"
        )
        for k, v in means.items():
            logger.record(f"val/{k}", v)
        logger.record("train/loss_epoch", float(np.mean(ep_loss)))
        logger.dump(step=epoch)

        # Checkpoint
        if epoch % cfg["checkpoint"]["save_every"] == 0:
            torch.save(
                {"epoch": epoch, "model": picmdr.state_dict(), "metrics": means},
                os.path.join(save_dir, f"picmdr_ep{epoch}.pth"),
            )

        if means["abs_rel"] < best_abs_rel:
            best_abs_rel = means["abs_rel"]
            torch.save(
                {"epoch": epoch, "model": picmdr.state_dict(), "metrics": means},
                os.path.join(save_dir, "best_picmdr.pth"),
            )
            print(f"  ✓ Best PI-CMDR saved (Abs Rel={best_abs_rel:.4f})")

    logger.close()
    print(f"[train_picmdr] Done. Best Abs Rel = {best_abs_rel:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_picmdr.yaml")
    args = parser.parse_args()
    train(args.config)
