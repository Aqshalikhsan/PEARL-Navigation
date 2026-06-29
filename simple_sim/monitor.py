"""
CLI monitor / evaluator for the SimpleNavEnv sandbox.

Runs the real PEARL-Nav inference pipeline (PEARLNavAgent + PI-CMDR) on
SimpleNavEnv and surfaces the framework's characteristic signals — aliasing
uncertainty (sigma_t), depth confidence (C_bar), composite ambiguity A_t,
belief drift (delta_h), the PGET truncation counter and the LPC difficulty
kappa — so you can watch *why* the policy behaves as it does, not just where the
drone goes.

The same structure maps to real deployment: swap SimpleNavEnv for the live
MAVLink telemetry + video stream (deployment/) and the displayed signals stay
identical, since the perception/policy modules are unchanged.

Modes
-----
  Live  (default)        : stream one episode, one row per step.
  Eval  (--episodes N)   : run N episodes, print an aggregate table, and write
                           simple_sim/results/eval_<mission>.{json,csv}.

Examples
--------
  python simple_sim/monitor.py                          # live, free_navigation
  python simple_sim/monitor.py --mission complex
  python simple_sim/monitor.py --episodes 10            # eval + export
  python simple_sim/monitor.py --checkpoint simple_sim/results/ppo/best_policy.pth
"""

import argparse
import csv
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
from perception.picmdr import PICMDR
from policy.ppo_agent import PEARLNavAgent
from simple_sim.env import SimpleNavEnv
from training.curriculum import LPCScheduler
from training.pget import PGETMonitor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "simple_sim", "results")

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def _preprocess(obs, device):
    t = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
    return ((t - _MEAN) / _STD).unsqueeze(0).to(device)


def _build(args, device):
    w, h = args.width, args.height
    cfg = {
        "configs": {
            "camera": {
                "width": w,
                "height": h,
                "fov_degrees": 90,
                "focal_length": w / 2.0,
                "cx": w / 2.0,
                "cy": h / 2.0,
            },
            "environment": {"mission_type": args.mission},
        },
        "policy": {
            "cnn_backbone": args.backbone,
            "cnn_pretrained": False,
            "lstm_hidden_dim": 256,
            "latent_dim": 256,
            "action_dim": 2,
            "action_scale": [2.5, 2.094],
        },
        "ppo": {"max_steps_per_episode": args.steps},
        "lpc": {"enabled": True},
        "pget": {"enabled": True},
    }
    env = SimpleNavEnv(cfg)
    env.set_difficulty(args.kappa)

    agent = PEARLNavAgent(cfg).to(device)
    depth_net = DepthAnythingWrapper(pretrained=False, target_h=h, target_w=w).to(device)
    picmdr = PICMDR(
        depth_net=depth_net, fx=w / 2.0, fy=w / 2.0, cx=w / 2.0, cy=h / 2.0,
        width=w, height=h,
    ).to(device)
    agent.set_depth_net(picmdr)

    if args.checkpoint and os.path.exists(args.checkpoint):
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[monitor] loaded checkpoint: {args.checkpoint}")
    elif args.checkpoint:
        print(f"[monitor] checkpoint not found ({args.checkpoint}); using random init")

    agent.eval()
    return env, agent, cfg


def _step_signals(agent, env, obs, prev_obs, prev_act, hidden, lpc, device):
    """One inference step → (action, signals dict, hidden)."""
    obs_t = _preprocess(obs, device)
    # Online temporal pairing: previous frame as img_t1 so PI-CMDR confidence is
    # non-trivial (mirrors what the deployment engine does with consecutive frames).
    obs_next = _preprocess(prev_obs, device) if prev_obs is not None else None
    with torch.no_grad():
        action, _, value, hidden, extras = agent.act(
            obs_t, obs_next=obs_next, action_prev=prev_act, hidden=hidden,
            deterministic=True,
        )
    sigma = extras["sigma_t"].abs().mean().item()
    c_bar = extras["C_bar"].mean().item()
    amb = extras["amb_ratio"].mean().item()
    dh = extras["delta_h"].mean().item()
    a_t = lpc.compute_ambiguity(sigma, c_bar)
    return action, value.item(), {"sigma": sigma, "c_bar": c_bar, "amb": amb,
                                  "dh": dh, "a_t": a_t}, hidden


def run_live(args, env, agent, cfg, device):
    lpc = LPCScheduler(cfg)
    pget = PGETMonitor(cfg)
    pget.reset()
    obs, _ = env.reset(seed=args.seed)
    prev_obs, prev_act, hidden = None, torch.zeros(1, 2, device=device), None

    hdr = ("step  d_goal   v     w     sigma  C_bar  A_t   dh     "
           "PGET   kappa   V      fps")
    print(f"\nLive monitor — mission={args.mission}, backbone={args.backbone}")
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))

    done = False
    while not done:
        t0 = time.time()
        action, value, sig, hidden = _step_signals(
            agent, env, obs, prev_obs, prev_act, hidden, lpc, device
        )
        a = action.squeeze(0).cpu().numpy()
        trunc_pget = pget.step(sig["a_t"], sig["dh"])
        kappa = lpc.get_kappa()
        prev_obs = obs
        prev_act = action.detach()
        obs, reward, done, truncated, info = env.step(a)
        fps = 1.0 / max(time.time() - t0, 1e-6)

        flag = "CUT!" if trunc_pget else f"{pget.get_counter()}/{pget.K}"
        print(
            f"{info['step']:4d}  {info['d_goal']:6.2f}  {a[0]:+4.2f} {a[1]:+5.2f}  "
            f"{sig['sigma']:5.3f}  {sig['c_bar']:5.3f}  {sig['a_t']:5.3f} "
            f"{sig['dh']:5.3f}  {flag:>5}  {kappa:5.2f}  {value:+5.2f}  {fps:4.1f}"
        )
        if trunc_pget:
            print("  >> PGET truncation: perception unreliable for K steps")
            break

    outcome = ("SUCCESS" if info.get("success") else
               "COLLISION" if info.get("collision") else "TIMEOUT/END")
    print("-" * len(hdr))
    print(f"Episode end: {outcome}  | steps={info['step']}  d_goal={info['d_goal']:.2f}m")


def run_eval(args, env, agent, cfg, device):
    rows = []
    print(f"\nEvaluating {args.episodes} episodes — mission={args.mission} ...")
    for ep in range(args.episodes):
        lpc = LPCScheduler(cfg)
        pget = PGETMonitor(cfg)
        pget.reset()
        obs, _ = env.reset(seed=args.seed + ep)
        prev_obs, prev_act, hidden = None, torch.zeros(1, 2, device=device), None
        sig_acc = {"sigma": [], "c_bar": [], "a_t": [], "dh": []}
        done = False
        truncated_by_pget = False
        while not done:
            action, value, sig, hidden = _step_signals(
                agent, env, obs, prev_obs, prev_act, hidden, lpc, device
            )
            for k in sig_acc:
                sig_acc[k].append(sig[k])
            if pget.step(sig["a_t"], sig["dh"]):
                truncated_by_pget = True
            prev_obs, prev_act = obs, action.detach()
            obs, reward, done, truncated, info = env.step(action.squeeze(0).cpu().numpy())
        rows.append({
            "episode": ep,
            "success": int(bool(info.get("success"))),
            "collision": int(bool(info.get("collision"))),
            "pget_truncated": int(truncated_by_pget),
            "steps": int(info["step"]),
            "d_goal": round(float(info["d_goal"]), 3),
            "sigma_mean": round(float(np.mean(sig_acc["sigma"])), 4),
            "c_bar_mean": round(float(np.mean(sig_acc["c_bar"])), 4),
            "a_t_mean": round(float(np.mean(sig_acc["a_t"])), 4),
            "dh_mean": round(float(np.mean(sig_acc["dh"])), 4),
        })

    n = len(rows)
    agg = {
        "mission": args.mission,
        "episodes": n,
        "success_rate_pct": round(100 * np.mean([r["success"] for r in rows]), 1),
        "collision_rate_pct": round(100 * np.mean([r["collision"] for r in rows]), 1),
        "pget_truncation_pct": round(100 * np.mean([r["pget_truncated"] for r in rows]), 1),
        "avg_steps": round(float(np.mean([r["steps"] for r in rows])), 1),
        "sigma_mean": round(float(np.mean([r["sigma_mean"] for r in rows])), 4),
        "c_bar_mean": round(float(np.mean([r["c_bar_mean"] for r in rows])), 4),
        "a_t_mean": round(float(np.mean([r["a_t_mean"] for r in rows])), 4),
        "_note": "Sandbox metrics on SimpleNavEnv (NOT paper results).",
    }

    print("\n=== Evaluation summary ===")
    for k, v in agg.items():
        if not k.startswith("_"):
            print(f"  {k:22s}: {v}")

    os.makedirs(RESULTS, exist_ok=True)
    base = os.path.join(RESULTS, f"eval_{args.mission}")
    with open(base + ".json", "w") as f:
        json.dump({"summary": agg, "episodes": rows}, f, indent=2)
    with open(base + ".csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\nSaved: {base}.json  and  {base}.csv")


def main():
    p = argparse.ArgumentParser(description="SimpleNavEnv monitor / evaluator")
    p.add_argument("--mission", default="free_navigation",
                   choices=["free_navigation", "basic_pollination", "complex"])
    p.add_argument("--episodes", type=int, default=0, help="0 = live; >0 = eval N")
    p.add_argument("--steps", type=int, default=150, help="max steps per episode")
    p.add_argument("--backbone", default="resnet18", help="resnet18/resnet50/resnet101")
    p.add_argument("--kappa", type=float, default=0.3, help="difficulty [0,1]")
    p.add_argument("--checkpoint", default="", help="policy .pth to load (optional)")
    p.add_argument("--width", type=int, default=64)
    p.add_argument("--height", type=int, default=48)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env, agent, cfg = _build(args, device)
    if args.episodes > 0:
        run_eval(args, env, agent, cfg, device)
    else:
        run_live(args, env, agent, cfg, device)
    env.close()


if __name__ == "__main__":
    main()
