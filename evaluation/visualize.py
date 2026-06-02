"""
Visualization tools: attention maps, trajectory plots, depth comparisons.
"""

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from torchvision import transforms


# ─────────────────────────────────────────────────────────────────────────────
def visualize_attention(model_system, img_path: str,
                        save_path: str = None, device: str = "cpu"):
    """
    Overlay HAA-UQ attention on input image (heatmap style, like Figs 10-12 in paper).
    """
    device = torch.device(device)
    model_system.eval()

    # Load image
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        print(f"[visualize] Cannot read {img_path}")
        return
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    H0, W0  = img_rgb.shape[:2]

    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize([224, 224]),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    x = transform(img_rgb).unsqueeze(0).to(device)

    with torch.no_grad():
        features        = model_system.cnn(x)
        Z_t, sigma_t, _ = model_system.haauq(features)

    # Extract attention from first scale transformer, last block
    transformer = model_system.haauq.scale_transformers[0]
    attn_maps   = []
    hook_handles = []

    def hook_fn(module, inp, out):
        # out is (Z, U) tuple from TransformerBlock
        pass

    # Re-run to capture aliasing intensity at last block
    with torch.no_grad():
        feat0 = features[0]
        B, D, Hf, Wf = feat0.shape
        from einops import rearrange
        x_tok = rearrange(feat0, 'b d h w -> b (h w) d')
        from perception.haauq import AliasingAwareAttention
        # Get U from last attention block
        from torch.nn.functional import normalize
        x_norm = normalize(x_tok, dim=-1)
        S = torch.bmm(x_norm, x_norm.transpose(1, 2))
        tau = 0.85
        U = (S > tau).float().sum(dim=-1) / (x_tok.size(1) - 1)
        U_map = U[0].view(Hf, Wf).cpu().numpy()

    # Upsample to original size
    heat = cv2.resize(U_map, (W0, H0))
    heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
    heatmap = (cm.jet(heat)[:, :, :3] * 255).astype(np.uint8)
    overlay = cv2.addWeighted(img_rgb, 0.5, heatmap, 0.5, 0)

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(img_rgb);     axes[0].set_title("Input Image");      axes[0].axis("off")
    axes[1].imshow(heatmap);     axes[1].set_title("Aliasing Heatmap"); axes[1].axis("off")
    axes[2].imshow(overlay);     axes[2].set_title("HAA-UQ Overlay");   axes[2].axis("off")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualize] Attention map saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
def visualize_trajectory(traj_xy: np.ndarray,
                         gt_xy:   np.ndarray = None,
                         goal:    np.ndarray = None,
                         obstacles: list    = None,
                         title:   str       = "Navigation Trajectory",
                         save_path: str     = None):
    """
    Plot 2D navigation trajectory.
    Args:
        traj_xy:   (T, 2) predicted trajectory [x, y]
        gt_xy:     (T, 2) ground truth (optional)
        goal:      (2,)   goal position
        obstacles: list of (x, y, radius) tuples
    """
    fig, ax = plt.subplots(figsize=(8, 8))

    # Obstacles
    if obstacles:
        for (ox, oy, r) in obstacles:
            circle = plt.Circle((ox, oy), r, color="gray", alpha=0.4)
            ax.add_patch(circle)

    # Ground truth
    if gt_xy is not None:
        ax.plot(gt_xy[:, 0], gt_xy[:, 1], "g--", linewidth=2.0,
                label="Ground Truth", alpha=0.8)

    # Predicted
    ax.plot(traj_xy[:, 0], traj_xy[:, 1], "b-",  linewidth=2.5,
            label="PEARL-Nav", alpha=0.9)
    ax.scatter(traj_xy[0, 0],  traj_xy[0, 1],  c="green",  s=120,
               marker="^", zorder=5, label="Start")
    ax.scatter(traj_xy[-1, 0], traj_xy[-1, 1], c="red",    s=120,
               marker="s", zorder=5, label="End")

    if goal is not None:
        ax.scatter(goal[0], goal[1], c="gold", s=200, marker="*",
                   zorder=5, label="Goal")

    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_title(title);    ax.legend();  ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualize] Trajectory saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
def visualize_depth(img: np.ndarray,
                    depth_raw: np.ndarray,
                    depth_refined: np.ndarray,
                    confidence: np.ndarray = None,
                    save_path: str = None):
    """
    Compare raw vs PI-CMDR refined depth maps.
    """
    ncols = 4 if confidence is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5))

    def to_cm(d):
        d = d.squeeze()
        d = (d - d.min()) / (d.max() - d.min() + 1e-8)
        return cm.inferno(d)[:, :, :3]

    axes[0].imshow(img);                  axes[0].set_title("RGB");         axes[0].axis("off")
    axes[1].imshow(to_cm(depth_raw));     axes[1].set_title("Depth Raw");   axes[1].axis("off")
    axes[2].imshow(to_cm(depth_refined)); axes[2].set_title("Depth + PI-CMDR"); axes[2].axis("off")
    if confidence is not None and ncols == 4:
        c = confidence.squeeze()
        c = (c - c.min()) / (c.max() - c.min() + 1e-8)
        axes[3].imshow(cm.viridis(c)[:, :, :3])
        axes[3].set_title("Confidence C_t"); axes[3].axis("off")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[visualize] Depth comparison saved: {save_path}")
    else:
        plt.show()
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
def visualize_training_curves(log_dir: str, save_path: str = None):
    """Load TensorBoard scalars and plot training curves."""
    try:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    except ImportError:
        print("[visualize] tensorboard not installed.")
        return

    ea = EventAccumulator(log_dir)
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    if not tags:
        print(f"[visualize] No scalar data in {log_dir}")
        return

    fig, axes = plt.subplots(1, min(len(tags), 4), figsize=(16, 4))
    if len(tags) == 1:
        axes = [axes]
    for ax, tag in zip(axes, tags[:4]):
        events = ea.Scalars(tag)
        steps  = [e.step for e in events]
        vals   = [e.value for e in events]
        ax.plot(steps, vals)
        ax.set_title(tag.split("/")[-1])
        ax.set_xlabel("Step"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    else:
        plt.show()
    plt.close()
