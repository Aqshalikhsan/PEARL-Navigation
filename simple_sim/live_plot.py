"""
Lightweight live training viewer.

Periodically parses a training log and redraws a single PNG with the SR and
reward curves vs episode. Pure text-parse + a small Agg plot → negligible CPU
(does not slow training). Open the PNG in any image viewer (most auto-refresh).

Run:
    python simple_sim/live_plot.py --log <path> --out simple_sim/results/training_live.png
    python simple_sim/live_plot.py --log <path> --once     # single snapshot
"""

import argparse
import os
import re
import time

import matplotlib

matplotlib.use("Agg")  # no GUI window → light, headless
import matplotlib.pyplot as plt

_RE = re.compile(r"Ep\s+(\d+)\s+\|\s+Rew=\s*(-?[\d.]+)\s+\|\s+SR=\s*([\d.]+)%")


def parse(log):
    try:
        raw = open(log, "rb").read()
    except OSError:
        return [], [], []
    txt = raw.replace(b"\x00", b"").decode("utf-8", "ignore")
    eps, rews, srs = [], [], []
    for m in _RE.finditer(txt):
        eps.append(int(m.group(1)))
        rews.append(float(m.group(2)))
        srs.append(float(m.group(3)))
    return eps, srs, rews


def draw(eps, srs, rews, out, title):
    fig, ax1 = plt.subplots(figsize=(8, 4))
    if eps:
        ax1.plot(eps, srs, "g-", linewidth=2, label="SR (%)")
        bsr = max(srs)
        ax1.axhline(bsr, color="g", ls=":", alpha=0.5)
    ax1.set_xlabel("episode")
    ax1.set_ylabel("Success Rate (%)", color="g")
    ax1.set_ylim(-2, 100)
    ax1.tick_params(axis="y", labelcolor="g")

    ax2 = ax1.twinx()
    if eps:
        ax2.plot(eps, rews, "b-", alpha=0.55, label="reward")
    ax2.set_ylabel("episode reward", color="b")
    ax2.tick_params(axis="y", labelcolor="b")

    if eps:
        head = (f"ep {eps[-1]} | SR {srs[-1]:.0f}% (best {max(srs):.0f}%) | "
                f"reward {rews[-1]:.1f}")
    else:
        head = "waiting for data…"
    ax1.set_title(f"{title}\n{head}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=80)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True)
    p.add_argument("--out", default="simple_sim/results/training_live.png")
    p.add_argument("--interval", type=float, default=10.0)
    p.add_argument("--once", action="store_true")
    p.add_argument("--title", default="PEARL-Nav training (live)")
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    while True:
        eps, srs, rews = parse(args.log)
        draw(eps, srs, rews, args.out, args.title)
        if args.once:
            print(f"[live_plot] wrote {args.out} ({len(eps)} episodes)")
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
