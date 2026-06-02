"""
Evaluate HAA-UQ perception performance.
Run:
    python evaluation/eval_haauq.py --config configs/config_haauq.yaml \
                                    --checkpoint checkpoints/haauq/best_haauq.pth
"""

from training.train_haauq import HAA_UQSystem, OilPalmDataset, build_transforms
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import (cohen_kappa_score, confusion_matrix, f1_score,
                             recall_score, roc_auc_score)
import yaml
import torch
import numpy as np
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def evaluate(cfg_path: str, ckpt_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HAA_UQSystem(cfg).to(device)

    ck = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ck.get("model", ck), strict=False)
    model.eval()

    transform = build_transforms(cfg, train=False)
    data_root = cfg["training"]["data_root"]
    num_classes = cfg["model"]["num_classes"]

    print(f"\n{'='*60}")
    print(f"HAA-UQ Evaluation | checkpoint: {ckpt_path}")
    print(f"{'='*60}")

    for ds_name in cfg["training"]["datasets"]:
        root = os.path.join(data_root, ds_name)
        dataset = OilPalmDataset(root, split="test", transform=transform)
        if len(dataset) == 0:
            dataset = OilPalmDataset(root, split="val", transform=transform)
        if len(dataset) == 0:
            print(f"  [{ds_name}] No test/val data found — skipping.")
            continue

        loader = DataLoader(dataset, batch_size=32,
                            shuffle=False, num_workers=2)
        preds, labels, probs = [], [], []

        with torch.no_grad():
            for imgs, lbl in tqdm(loader, desc=f"  [{ds_name}]"):
                imgs = imgs.to(device)
                logits, sigma_t = model(imgs)
                p = torch.softmax(logits, -1)
                preds.extend(logits.argmax(-1).cpu().numpy())
                labels.extend(lbl.numpy())
                probs.extend(p.cpu().numpy())

        preds = np.array(preds)
        labels = np.array(labels)
        probs = np.array(probs)

        acc = (preds == labels).mean() * 100
        f1 = f1_score(labels, preds, average="weighted", zero_division=0) * 100
        recall = recall_score(
            labels, preds, average="weighted", zero_division=0) * 100
        kappa = cohen_kappa_score(labels, preds) * \
            100 if len(set(labels)) > 1 else 0.0
        try:
            auc = roc_auc_score(labels, probs, multi_class="ovr") * 100
        except Exception:
            auc = 0.0

        print(f"\n  Dataset : {ds_name}")
        print(f"  Samples : {len(dataset)}")
        print(f"  ACC     : {acc:.2f}%")
        print(f"  F1      : {f1:.2f}%")
        print(f"  AUC     : {auc:.2f}%")
        print(f"  Recall  : {recall:.2f}%")
        print(f"  Kappa   : {kappa:.2f}%")
        print(f"  Conf Mat:\n{confusion_matrix(labels, preds)}")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_haauq.yaml")
    parser.add_argument(
        "--checkpoint", default="checkpoints/haauq/best_haauq.pth")
    args = parser.parse_args()
    evaluate(args.config, args.checkpoint)
