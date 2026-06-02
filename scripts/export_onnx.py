"""
Export PEARL-Nav modules to ONNX for faster CPU inference during deployment.

Run:
    python scripts/export_onnx.py \
        --ppo_checkpoint   checkpoints/ppo/best_policy.pth \
        --haauq_checkpoint checkpoints/haauq/best_haauq.pth \
        --output_dir       checkpoints/onnx/
"""

from policy.ppo_agent import PEARLNavAgent
from perception.picmdr import PICMDR
from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
import yaml
import torch
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def export(ppo_ckpt: str, haauq_ckpt: str, output_dir: str):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")  # ONNX export always on CPU

    # Load configs
    with open("configs/config_ppo.yaml") as f:
        cfg = yaml.safe_load(f)
    cfg["configs"] = {}

    print("[export_onnx] Building agent...")
    agent = PEARLNavAgent(cfg).to(device)
    depth_net = DepthAnythingWrapper(pretrained=False)
    picmdr = PICMDR(depth_net=depth_net)
    agent.set_depth_net(picmdr)

    if os.path.exists(ppo_ckpt):
        ck = torch.load(ppo_ckpt, map_location=device)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"  Loaded PPO: {ppo_ckpt}")

    agent.eval()

    latent_dim = cfg["policy"].get("latent_dim", 256)
    embed_dim = cfg["policy"].get("lstm_hidden_dim", 256)

    # ── Export 1: CNN + HAA-UQ (image → Z_t, sigma_t) ───────────────────

    class CNNHAAUQWrapper(torch.nn.Module):
        def __init__(self, cnn, haauq):
            super().__init__()
            self.cnn = cnn
            self.haauq = haauq

        def forward(self, x):
            feats = self.cnn(x)
            Z_t, sigma_t, _ = self.haauq(feats)
            return Z_t, sigma_t

    cnn_haauq = CNNHAAUQWrapper(agent.cnn, agent.haauq)
    dummy_img = torch.zeros(1, 3, 224, 224)
    onnx_path = os.path.join(output_dir, "cnn_haauq.onnx")
    try:
        torch.onnx.export(
            cnn_haauq,
            dummy_img,
            onnx_path,
            input_names=["image"],
            output_names=["Z_t", "sigma_t"],
            dynamic_axes={"image": {0: "batch"}},
            opset_version=14,
        )
        print(f"  ✓ CNN+HAA-UQ exported: {onnx_path}")
    except Exception as e:
        print(f"  ✗ CNN+HAA-UQ export failed: {e}")

    # ── Export 2: Actor (s_t → action mean) ─────────────────────────────

    dummy_state = torch.zeros(1, latent_dim)
    onnx_path = os.path.join(output_dir, "actor.onnx")
    try:
        torch.onnx.export(
            agent.actor,
            dummy_state,
            onnx_path,
            input_names=["latent_state"],
            output_names=["action_mean", "action_log_std"],
            dynamic_axes={"latent_state": {0: "batch"}},
            opset_version=14,
        )
        print(f"  ✓ Actor exported: {onnx_path}")
    except Exception as e:
        print(f"  ✗ Actor export failed: {e}")

    # ── Export 3: Critic (s_t → value) ──────────────────────────────────

    onnx_path = os.path.join(output_dir, "critic.onnx")
    try:
        torch.onnx.export(
            agent.critic,
            dummy_state,
            onnx_path,
            input_names=["latent_state"],
            output_names=["value"],
            dynamic_axes={"latent_state": {0: "batch"}},
            opset_version=14,
        )
        print(f"  ✓ Critic exported: {onnx_path}")
    except Exception as e:
        print(f"  ✗ Critic export failed: {e}")

    # ── Validate ONNX files ──────────────────────────────────────────────
    try:
        import onnx

        for fn in ["cnn_haauq.onnx", "actor.onnx", "critic.onnx"]:
            fp = os.path.join(output_dir, fn)
            if os.path.exists(fp):
                model = onnx.load(fp)
                onnx.checker.check_model(model)
                print(f"  ✓ ONNX check passed: {fn}")
    except ImportError:
        print("  [onnx] package not installed — skipping validation.")

    print(f"\n[export_onnx] Done. Files in {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ppo_checkpoint",
                        default="checkpoints/ppo/best_policy.pth")
    parser.add_argument(
        "--haauq_checkpoint", default="checkpoints/haauq/best_haauq.pth"
    )
    parser.add_argument("--output_dir", default="checkpoints/onnx/")
    args = parser.parse_args()
    export(args.ppo_checkpoint, args.haauq_checkpoint, args.output_dir)
