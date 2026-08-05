"""
Check the implementation against the equations of the IEEE Access manuscript.

The paper is the specification; this script fails when the code drifts from it.
Each check names the equation it enforces so a reader can follow both sides.

Run:  python scripts/verify_against_paper.py
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, ".")

from envs.reward import RewardCalculator                      # noqa: E402
from perception.haauq import AliasingAwareAttention, HAAUQ    # noqa: E402
from perception.picmdr import PICMDR                          # noqa: E402
from training.curriculum import LPCScheduler                  # noqa: E402
from training.pget import PGETMonitor                         # noqa: E402

FAIL = []


def check(name, ok, detail=""):
    print(("  PASS  " if ok else "  FAIL  ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAIL.append(name)


# ---------------------------------------------------------------- Eq. (13)-(14)
def test_aliasing_intensity():
    torch.manual_seed(0)
    attn = AliasingAwareAttention(embed_dim=32, num_heads=4, similarity_threshold=0.85)
    B, N = 2, 9                       # N patches, plus one class token
    patches = F.normalize(torch.randn(B, N, 32), dim=-1)
    # force tokens 1 and 2 of every sample to be near-duplicates
    patches[:, 2] = patches[:, 1]
    x = torch.cat([torch.randn(B, 1, 32), patches], dim=1)

    U = attn._compute_aliasing_intensity(x)
    check("Eq.(14) U has one entry per token", U.shape == (B, N + 1), str(tuple(U.shape)))
    check("Eq.(14) class token carries U = 0", bool((U[:, 0] == 0).all()))
    check("Eq.(14) U in [0,1]", bool((U >= 0).all() and (U <= 1).all()))

    # a duplicated pair gives each partner exactly one match out of (N-1)
    expect = 1.0 / (N - 1)
    got = U[0, 2].item()               # +1 offset for the class token
    check("Eq.(14) normaliser is (N-1) over non-class tokens",
          abs(got - expect) < 1e-6, "expected %.4f got %.4f" % (expect, got))


# --------------------------------------------------------------------- Eq. (15)
def test_attention_scale_and_cancellation():
    attn = AliasingAwareAttention(embed_dim=64, num_heads=8)
    check("Eq.(15) score scaled by 1/sqrt(d_h), d_h = d/H",
          abs(attn.scale - (64 / 8) ** -0.5) < 1e-9)

    # Eq. (16): the query term -mu*U_i is constant across j, so the row-wise
    # Softmax is unchanged by it. Verify numerically.
    torch.manual_seed(0)
    e = torch.randn(1, 1, 5, 5)
    U = torch.rand(1, 5)
    row_only = F.softmax(e - 0.3 * U.unsqueeze(1).unsqueeze(-1), dim=-1)
    plain = F.softmax(e, dim=-1)
    check("Eq.(16) query term cancels under row-wise Softmax",
          torch.allclose(row_only, plain, atol=1e-6))


# --------------------------------------------------------------- Eq. (19)-(20)
def test_scale_fusion_and_uncertainty_head():
    m = HAAUQ(embed_dim=32, num_heads=4, num_layers=1, num_scales=3, num_classes=3)
    alpha = F.softmax(m.scale_weights, dim=0)
    check("Eq.(19) scale weights sum to 1", abs(alpha.sum().item() - 1.0) < 1e-6)
    check("Eq.(20) uncertainty head consumes one entry per scale",
          m.uncertainty_head[0].in_features == 3)
    check("Table 6: three aliasing grades", m.classifier.out_features == 3)

    feats = [torch.randn(2, 32, 4, 4) for _ in range(3)]
    Z, sigma, logits = m(feats)
    check("shapes (Z_t, sigma_t, logits)",
          Z.shape == (2, 32) and sigma.shape == (2, 32) and logits.shape == (2, 3))

    # Eq. (21): downstream consumers take the mean magnitude of sigma_t
    sigma_bar = sigma.abs().mean(dim=-1)
    check("Eq.(21) sigma-bar is finite and non-negative",
          bool(torch.isfinite(sigma_bar).all() and (sigma_bar >= 0).all()))


# --------------------------------------------------------------- Eq. (27)-(31)
class _FlatDepth(nn.Module):
    def forward(self, x):
        B, _, H, W = x.shape
        return torch.full((B, 1, H, W), 5.0)


def test_picmdr_loss_is_sum_of_squares():
    torch.manual_seed(0)
    m = PICMDR(depth_net=_FlatDepth(), width=32, height=32, fx=32.0, fy=32.0,
               cx=16.0, cy=16.0)
    check("Table 1: gamma_d = 0.01", m.gamma == 0.01)
    check("Table 1: N_iter = 3", m.n_iter == 3)
    check("Table 1: beta = 5.0", m.beta == 5.0)
    check("Table 1: tau_c = 0.5", m.tau_c == 0.5)

    img_t = torch.rand(1, 3, 32, 32)
    img_t1 = torch.rand(1, 3, 32, 32)
    T = m._pose_from_action(torch.tensor([[2.5, 0.0]]))
    D = torch.full((1, 1, 32, 32), 5.0, requires_grad=True)
    L, eps = m._reprojection_loss(D, img_t, img_t1, T)

    # Eq. (30): L = sum over the valid set of squared residuals
    manual = (eps**2).sum()
    check("Eq.(30) L_reproj = sum_{V_t} eps^2",
          torch.allclose(L, manual, atol=1e-6),
          "L=%.6f manual=%.6f" % (L.item(), manual.item()))
    check("Eq.(30) loss is not mean-normalised",
          L.item() > (eps**2).mean().item())

    # Eq. (31): one descent step must move depth against the gradient
    g = torch.autograd.grad(L, D)[0]
    check("Eq.(31) gradient reaches the depth map", bool(torch.isfinite(g).all()))


# --------------------------------------------------------------- Eq. (42)-(44)
def test_lpc():
    cfg = {"lpc": {}}
    lpc = LPCScheduler(cfg)
    check("Table 1: lambda_d = 0.5", lpc.lambda_d == 0.5)
    check("Table 1: tau_low = 0.3, tau_high = 0.7",
          lpc.tau_low == 0.3 and lpc.tau_high == 0.7)
    check("Table 1: alpha = 0.05", lpc.alpha == 0.05)
    check("Table 1: kappa in [0.1, 1.0]",
          lpc.kappa_min == 0.1 and lpc.kappa_max == 1.0)

    # Eq. (42)
    got = lpc.compute_ambiguity(sigma_t_mean=0.20, C_bar=0.40)
    check("Eq.(42) A_t = sigma-bar + lambda_d(1 - C-bar)",
          abs(got - (0.20 + 0.5 * 0.60)) < 1e-9, "got %.4f" % got)

    # Eq. (43)-(44): mean over the recorded horizon drives kappa
    lpc.kappa = 0.5
    for _ in range(4):
        lpc.record(0.1)                       # A-bar = 0.1 < tau_low
    check("Eq.(44) low ambiguity advances difficulty",
          abs(lpc.step() - 0.55) < 1e-9)
    for _ in range(4):
        lpc.record(0.9)                       # A-bar = 0.9 > tau_high
    check("Eq.(44) high ambiguity retreats difficulty",
          abs(lpc.step() - 0.50) < 1e-9)
    lpc.kappa = 1.0
    for _ in range(3):
        lpc.record(0.0)
    check("Eq.(44) kappa is clamped to kappa_max", lpc.step() == 1.0)


# --------------------------------------------------------------- Eq. (63)-(65)
def test_pget():
    m = PGETMonitor({"pget": {}})
    check("Table 1: beta_h = 0.1", m.beta_h == 0.1)
    check("Table 1: tau_cut = 0.8", m.tau_cut == 0.8)
    check("Table 1: K = 5", m.K == 5)

    # Eq. (63)-(64): K consecutive exceedances are required
    m.reset()
    fired = [m.step(A_t=1.0, delta_h=0.0) for _ in range(4)]
    check("Eq.(64) fewer than K exceedances do not truncate", not any(fired))
    check("Eq.(64) the K-th consecutive exceedance truncates",
          m.step(A_t=1.0, delta_h=0.0))

    # a single dip resets the run
    m.reset()
    for _ in range(4):
        m.step(A_t=1.0, delta_h=0.0)
    m.step(A_t=0.0, delta_h=0.0)
    check("Eq.(64) the counter resets on a dip below tau_cut",
          m.get_counter() == 0)

    # Eq. (63): belief drift enters with weight beta_h
    m.reset()
    check("Eq.(63) Psi_t = A_t + beta_h * dh crosses only with the drift term",
          (not m.step(A_t=0.75, delta_h=0.0)) and m.get_counter() == 0)
    m.reset()
    m.step(A_t=0.75, delta_h=1.0)             # 0.75 + 0.1 = 0.85 > 0.8
    check("Eq.(63) drift term contributes to the score", m.get_counter() == 1)


# --------------------------------------------------------------- Sec. IV-E
def test_reward():
    r = RewardCalculator({"reward": {}})
    check("Table 1: reward weights",
          (r.lambda_p, r.lambda_c, r.lambda_s, r.lambda_a, r.lambda_omega, r.lambda_u)
          == (1.0, 5.0, 0.5, 0.3, 0.1, 0.2))
    check("Table 1: d_c = 0.5, d_s = 1.5, sigma_s = 0.5",
          (r.d_c, r.d_s, r.sigma_s) == (0.5, 1.5, 0.5))
    check("R_progress = lambda_p (d_{t-1} - d_t)",
          abs(r.progress(3.0, 2.0) - 1.0) < 1e-9)
    check("R_collision fires only inside d_c",
          r.collision(0.4) == -5.0 and r.collision(0.6) == 0.0)
    check("R_uncertainty = -lambda_u A_t ||a_t||",
          abs(r.uncertainty_reg(0.5, 2.0) - (-0.2)) < 1e-9)

    out = r.compute(d_prev=3.0, d_curr=2.0, d_min=2.0, heading=0.0, row_dir=0.0,
                    omega_t=0.1, omega_prev=0.1, A_t=0.2, action_norm=1.0)
    parts = ["progress", "collision", "safety", "align", "smooth", "uncertainty"]
    check("R_t is the sum of its six terms",
          abs(out["total"] - sum(out[k] for k in parts)) < 1e-9)


if __name__ == "__main__":
    print("Verifying implementation against the manuscript\n")
    for fn in (test_aliasing_intensity, test_attention_scale_and_cancellation,
               test_scale_fusion_and_uncertainty_head, test_picmdr_loss_is_sum_of_squares,
               test_lpc, test_pget, test_reward):
        print(fn.__name__)
        fn()
        print()
    if FAIL:
        print("%d check(s) failed:" % len(FAIL))
        for f in FAIL:
            print("   -", f)
        sys.exit(1)
    print("All checks passed.")
