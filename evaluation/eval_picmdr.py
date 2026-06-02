"""
Evaluate PI-CMDR depth refinement metrics.
Run:
    python evaluation/eval_picmdr.py --config configs/config_picmdr.yaml \
                                     --checkpoint checkpoints/picmdr/best_picmdr.pth
"""

import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from training.train_picmdr import DepthPairDataset, depth_metrics, build_depth_net
from perception.picmdr import PICMDR


def evaluate(cfg_path: str, ckpt_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m = cfg["model"]

    depth_net = build_depth_net(cfg).to(device)
    picmdr = PICMDR(
        depth_net            = depth_net,
        fx                   = m.get("focal_length", 320.0),
        fy                   = m.get("focal_length", 320.0),
        cx                   = m.get("cx", 320.0),
        cy                   = m.get("cy", 240.0),
        width                = m.get("image_width",  640),
        height               = m.get("image_height", 480),
        refinement_step      = m.get("refinement_step",        0.01),
        confidence_beta      = m.get("confidence_beta",         5.0),
        confidence_threshold = m.get("confidence_threshold",    0.5),
        refinement_iterations= m.get("refinement_iterations",     3),
    ).to(device)

    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device)
        picmdr.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[eval_picmdr] Loaded: {ckpt_path}")

    dataset = DepthPairDataset(
        root  = cfg["training"]["data_root"],
        img_h = m.get("image_height", 480),
        img_w = m.get("image_width",  640),
    )
    loader = DataLoader(dataset, batch_size=8, shuffle=False, num_workers=2)

    picmdr.eval()
    base_metrics = {"abs_rel": [], "rmse": [], "delta_125": [], "scale_err": []}
    ref_metrics  = {"abs_rel": [], "rmse": [], "delta_125": [], "scale_err": []}
    c_bar_list, amb_list = [], []

    with torch.no_grad():
        for img_t, img_t1, action, depth_gt in tqdm(loader, desc="Evaluating"):
            img_t    = img_t.to(device)
            img_t1   = img_t1.to(device)
            action   = action.to(device)
            depth_gt = depth_gt.to(device)

            # Baseline (no refinement)
            D_base = picmdr.depth_net(img_t)
            if D_base.dim() == 3:
                D_base = D_base.unsqueeze(1)
            bm = depth_metrics(D_base, depth_gt)
            for k, v in bm.items():
                base_metrics[k].append(v)

            # With PI-CMDR refinement
            D_ref, C_t, C_bar, amb_ratio, d_t, _ = picmdr(img_t, img_t1, action)
            rm = depth_metrics(D_ref, depth_gt)
            for k, v in rm.items():
                ref_metrics[k].append(v)

            c_bar_list.append(C_bar.mean().item())
            amb_list.append(amb_ratio.mean().item())

    print(f"\n{'='*65}")
    print(f"PI-CMDR Evaluation | {ckpt_path}")
    print(f"{'='*65}")
    print(f"{'Metric':<20} {'Baseline':>12} {'+ PI-CMDR':>12} {'Improvement':>14}")
    print(f"{'-'*65}")
    for k in ["abs_rel", "rmse", "delta_125", "scale_err"]:
        base = float(np.mean(base_metrics[k]))
        ref  = float(np.mean(ref_metrics[k]))
        if k in ("delta_125",):
            imp = f"+{(ref - base)*100:.1f}%"
        else:
            imp = f"-{(base - ref)/base*100:.1f}%"
        print(f"  {k:<18} {base:>12.4f} {ref:>12.4f} {imp:>14}")
    print(f"\n  Global C-bar avg  : {np.mean(c_bar_list):.4f}")
    print(f"  Ambiguous ratio   : {np.mean(amb_list):.4f}")
    print(f"{'='*65}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     default="configs/config_picmdr.yaml")
    parser.add_argument("--checkpoint", default="checkpoints/picmdr/best_picmdr.pth")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint)
