"""
Stage 3: PPO + LPC + PGET Reinforcement Learning Training.

Trains the full PEARL-Nav policy in AirSim/UE4.27.
Run:
    python training/train_ppo.py --config configs/config_ppo.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from tqdm import tqdm

from envs.airsim_env import AirSimEnv
from perception.depth_nets.depthanything_wrapper import DepthAnythingWrapper
from perception.picmdr import PICMDR
from policy.ppo_agent import PEARLNavAgent
from training.curriculum import LPCScheduler
from training.logger import TrainLogger
from training.pget import PGETMonitor


# ─────────────────────────────────────────────────────────────────────────────
class RolloutBuffer:
    """Stores one rollout of (s, a, r, log_pi, V, done) for PPO update."""

    def __init__(
        self, rollout_len: int, latent_dim: int, action_dim: int, device: torch.device
    ):
        self.L = rollout_len
        self.d = device
        self.reset()

    def reset(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.log_probs = []
        self.values = []
        self.terminals = []  # true terminal (goal/collision) → no value bootstrap
        self.dones = []  # episode boundary (terminal OR truncation) → stop GAE
        self.ptr = 0

    def add(self, state, action, reward, log_prob, value, terminal, done):
        self.states.append(state.detach().cpu())
        self.actions.append(action.detach().cpu())
        self.rewards.append(float(reward))
        self.log_probs.append(log_prob.detach().cpu())
        self.values.append(value.detach().cpu())
        self.terminals.append(float(terminal))
        self.dones.append(float(done))
        self.ptr += 1

    def is_full(self):
        return self.ptr >= self.L

    def compute_returns(self, last_value: float, gamma: float, gae_lambda: float):
        """Compute GAE advantages and returns."""
        T = len(self.rewards)
        advantages = np.zeros(T, dtype=np.float32)
        gae = 0.0
        vals_np = np.array([v.item() for v in self.values] + [last_value])

        for t in reversed(range(T)):
            # Bootstrap the next value only when the step was NOT a true
            # terminal. Time-limit / PGET truncations still bootstrap V(s_{t+1}).
            delta = (
                self.rewards[t]
                + gamma * vals_np[t + 1] * (1 - self.terminals[t])
                - vals_np[t]
            )
            # Stop advantage accumulation at any episode boundary (terminal
            # or truncation) so it does not bleed across episodes.
            gae = delta + gamma * gae_lambda * (1 - self.dones[t]) * gae
            advantages[t] = gae

        returns = advantages + vals_np[:T]
        self.advantages = torch.from_numpy(advantages)
        self.returns = torch.from_numpy(returns)

    def get_batches(self, batch_size: int):
        """Yield mini-batches for PPO update."""
        T = self.ptr
        idxs = np.random.permutation(T)
        states = torch.stack(self.states)
        actions = torch.stack(self.actions)
        log_probs = torch.stack(self.log_probs)

        for start in range(0, T, batch_size):
            b = idxs[start : start + batch_size]
            yield (
                states[b].to(self.d),
                actions[b].to(self.d),
                log_probs[b].to(self.d),
                self.advantages[b].to(self.d),
                self.returns[b].to(self.d),
            )


# ─────────────────────────────────────────────────────────────────────────────
def load_perception_weights(agent: PEARLNavAgent, cfg: dict, device):
    """Load pretrained HAA-UQ and PI-CMDR weights if available."""
    pw = cfg.get("perception_weights", {})

    haauq_ckpt = pw.get("haauq_checkpoint", "")
    if haauq_ckpt and os.path.exists(haauq_ckpt):
        # weights_only=False: checkpoints embed a metrics dict with numpy scalars,
        # which PyTorch >=2.6 rejects under the new weights_only=True default.
        ck = torch.load(haauq_ckpt, map_location=device, weights_only=False)
        # Load only haauq sub-keys
        state = ck.get("model", ck)
        haauq_state = {
            k.replace("haauq.", ""): v for k, v in state.items() if "haauq" in k
        }
        cnn_state = {
            k.replace("cnn.", ""): v for k, v in state.items() if k.startswith("cnn.")
        }
        if haauq_state:
            agent.haauq.load_state_dict(haauq_state, strict=False)
        if cnn_state:
            agent.cnn.load_state_dict(cnn_state, strict=False)
        print(f"[train_ppo] Loaded HAA-UQ from {haauq_ckpt}")

    picmdr_ckpt = pw.get("picmdr_checkpoint", "")
    if picmdr_ckpt and os.path.exists(picmdr_ckpt) and agent.picmdr is not None:
        ck = torch.load(picmdr_ckpt, map_location=device, weights_only=False)
        agent.picmdr.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[train_ppo] Loaded PI-CMDR from {picmdr_ckpt}")

    freeze = pw.get("freeze_perception", False)
    if freeze:
        for p in list(agent.cnn.parameters()) + list(agent.haauq.parameters()):
            p.requires_grad_(False)
        print("[train_ppo] Perception backbone frozen.")


# ─────────────────────────────────────────────────────────────────────────────
def preprocess_obs(obs: np.ndarray, device) -> torch.Tensor:
    """Convert H×W×3 uint8 ndarray to (1,3,H,W) float32 normalized tensor."""
    t = torch.from_numpy(obs).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return ((t - mean) / std).unsqueeze(0).to(device)


def train(cfg_path: str):
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    # Load airsim config
    airsim_cfg_path = cfg.get("airsim_config", "configs/config_airsim.yaml")
    if os.path.exists(airsim_cfg_path):
        with open(airsim_cfg_path) as f:
            cfg["configs"] = yaml.safe_load(f)
    else:
        cfg["configs"] = {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train_ppo] Device: {device}")

    # ── Environment ──────────────────────────────────────────────────────
    # Default is the high-fidelity AirSim env; the lightweight SimpleNavEnv can
    # be selected via config (env.type: "simple") so this exact training loop
    # runs without AirSim. Only the environment differs.
    env_type = cfg.get("env", {}).get("type", "airsim")
    if env_type == "simple":
        from simple_sim.env import SimpleNavEnv

        env = SimpleNavEnv(cfg)
    else:
        env = AirSimEnv(cfg)

    # ── Agent ────────────────────────────────────────────────────────────
    agent = PEARLNavAgent(cfg).to(device)

    # Attach PI-CMDR (depth output + projector sized to the camera config).
    m_cfg = cfg.get("configs", {}).get("camera", {})
    cam_w = m_cfg.get("width", 640)
    cam_h = m_cfg.get("height", 480)
    depth_net = DepthAnythingWrapper(
        pretrained=cfg.get("depth", {}).get("pretrained", True),
        target_h=cam_h,
        target_w=cam_w,
    ).to(device)
    picmdr = PICMDR(
        depth_net=depth_net,
        fx=m_cfg.get("focal_length", 320.0),
        fy=m_cfg.get("focal_length", 320.0),
        cx=m_cfg.get("cx", 320.0),
        cy=m_cfg.get("cy", 240.0),
        width=cam_w,
        height=cam_h,
        refinement_iterations=cfg.get("picmdr", {}).get("refinement_iterations", 3),
    ).to(device)
    agent.set_depth_net(picmdr)

    load_perception_weights(agent, cfg, device)

    # Optionally resume the FULL agent (perception + actor + critic) from a prior
    # checkpoint, to continue training instead of starting from a random actor.
    resume = cfg.get("resume_checkpoint", "")
    if resume and os.path.exists(resume):
        ck = torch.load(resume, map_location=device, weights_only=False)
        agent.load_state_dict(ck.get("model", ck), strict=False)
        print(f"[train_ppo] Resumed full agent from {resume} (SR={ck.get('sr', '?')})")

    # ── Optimizers ───────────────────────────────────────────────────────
    ppo_cfg = cfg["ppo"]
    # NOTE: the rollout buffer stores *detached* latent states s_t, so no
    # gradient can flow back into the perception backbone (CNN / HAA-UQ /
    # LSTM) during the PPO update. Those modules are trained in Stages 1-2
    # and used frozen here, so the policy optimizer only owns the actor head.
    # (To train perception end-to-end you must re-encode raw observations
    # inside the update loop instead of caching s_t.)
    actor_opt = optim.Adam(agent.actor.parameters(), lr=ppo_cfg["actor_lr"])
    critic_opt = optim.Adam(agent.critic.parameters(), lr=ppo_cfg["critic_lr"])

    # ── LPC + PGET ───────────────────────────────────────────────────────
    lpc = LPCScheduler(cfg)
    pget = PGETMonitor(cfg)

    # ── Curriculum (optional, success-driven) ─────────────────────────────
    # Grows corridor length + obstacle count once the policy succeeds reliably,
    # so it first learns on an easy course (frequent success → reward signal)
    # then scales up. Requires an env that exposes set_corridor_level().
    cur_cfg = cfg.get("curriculum", {})
    cur_on = cur_cfg.get("enabled", False) and hasattr(env, "set_corridor_level")
    cur_level = cur_cfg.get("init_level", 0.0)
    cur_step = cur_cfg.get("step", 0.1)
    cur_adv_sr = cur_cfg.get("advance_sr", 70.0)  # % over recent window to level up
    cur_window = deque(maxlen=cur_cfg.get("window", 20))
    if cur_on:
        env.set_corridor_level(cur_level)
        print(f"[curriculum] start level={cur_level:.2f}")

    # ── Rollout buffer ───────────────────────────────────────────────────
    rollout_len = ppo_cfg.get("rollout_length", 2048)
    buffer = RolloutBuffer(
        rollout_len, cfg["policy"]["latent_dim"], cfg["policy"]["action_dim"], device
    )

    # ── Logging / checkpoints ────────────────────────────────────────────
    logger = TrainLogger(cfg["logging"]["log_dir"], tag="PPO")
    save_dir = cfg["checkpoint"]["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    # ── Training state ───────────────────────────────────────────────────
    max_eps = ppo_cfg.get("max_episodes", 2000)
    gamma = ppo_cfg.get("gamma", 0.99)
    gae_lambda = ppo_cfg.get("gae_lambda", 0.95)
    clip_ratio = ppo_cfg.get("clip_ratio", 0.2)
    ent_coef = ppo_cfg.get("entropy_coef", 0.01)
    val_coef = ppo_cfg.get("value_loss_coef", 0.5)
    max_grad = ppo_cfg.get("max_grad_norm", 0.5)
    upd_epochs = ppo_cfg.get("update_epochs", 10)
    mini_bs = ppo_cfg.get("mini_batch_size", 64)

    ep_rewards = deque(maxlen=100)
    ep_successes = deque(maxlen=100)
    best_sr = 0.0
    global_step = 0

    # ── Main loop ────────────────────────────────────────────────────────
    for episode in range(1, max_eps + 1):
        obs, _ = env.reset()
        hidden = None
        obs_tensor = preprocess_obs(obs, device)
        prev_action = torch.zeros(1, 2, device=device)
        ep_reward = 0.0
        done = False
        pget.reset()
        ep_obs_next = None

        while not done:
            with torch.no_grad():
                action, log_prob, value, hidden, extras = agent.act(
                    obs_tensor,
                    obs_next=ep_obs_next,
                    action_prev=prev_action,
                    hidden=hidden,
                )
            # Same latent state that produced action/log_prob/value above.
            s_t = extras["s_t"]

            # Compute ambiguity A_t for LPC/PGET
            sigma_mean = extras["sigma_t"].abs().mean().item()
            C_bar = extras["C_bar"].mean().item()
            A_t = lpc.compute_ambiguity(sigma_mean, C_bar)
            delta_h = extras["delta_h"].mean().item()
            lpc.record(A_t)

            # Step environment
            action_np = action.squeeze(0).cpu().numpy()
            obs_next_np, reward, env_done, truncated, info = env.step(action_np)

            # Add uncertainty reward component to reward
            action_norm = float(np.linalg.norm(action_np))
            r_unc = -cfg.get("reward", {}).get("lambda_u", 0.2) * A_t * action_norm
            reward += r_unc

            ep_reward += reward
            global_step += 1

            # PGET: perceptual truncation (a time-limit-style truncation,
            # NOT a true terminal — so the value is still bootstrapped).
            pget_trunc = pget.step(A_t, delta_h)

            # Distinguish a true terminal (goal reached / collision) from a
            # truncation (time limit or PGET): only terminals stop bootstrap.
            is_terminal = bool(env_done and not truncated)
            episode_done = bool(env_done or pget_trunc)

            # Store in rollout buffer (the *same* s_t computed above).
            buffer.add(
                s_t.squeeze(0),
                action.squeeze(0),
                reward,
                log_prob.squeeze(0),
                value.squeeze(0),
                terminal=is_terminal,
                done=episode_done,
            )

            done = episode_done

            obs_tensor = preprocess_obs(obs_next_np, device)
            ep_obs_next = obs_tensor.clone()
            prev_action = action.detach()

            if buffer.is_full():
                # Compute last value for GAE
                with torch.no_grad():
                    _, _, last_val, _, _ = agent.act(obs_tensor, hidden=hidden)
                buffer.compute_returns(last_val.item(), gamma, gae_lambda)

                # PPO update
                for _ in range(upd_epochs):
                    for st, at, old_lp, adv, ret in buffer.get_batches(mini_bs):
                        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                        mean_act, log_std = agent.actor(st)
                        std = log_std.exp()
                        dist = torch.distributions.Normal(mean_act, std)
                        new_lp = dist.log_prob(at).sum(-1)
                        entropy = dist.entropy().sum(-1).mean()
                        ratio = (new_lp - old_lp).exp()

                        # Clipped PPO objective (Eq. 44)
                        surr1 = ratio * adv
                        surr2 = ratio.clamp(1 - clip_ratio, 1 + clip_ratio) * adv
                        actor_loss = (
                            -torch.min(surr1, surr2).mean() - ent_coef * entropy
                        )

                        actor_opt.zero_grad()
                        actor_loss.backward()
                        nn.utils.clip_grad_norm_(agent.parameters(), max_grad)
                        actor_opt.step()

                        val_pred = agent.critic(st)
                        val_loss = val_coef * ((val_pred - ret) ** 2).mean()
                        critic_opt.zero_grad()
                        val_loss.backward()
                        nn.utils.clip_grad_norm_(agent.critic.parameters(), max_grad)
                        critic_opt.step()

                        logger.record("ppo/actor_loss", actor_loss.item())
                        logger.record("ppo/critic_loss", val_loss.item())
                        logger.record("ppo/entropy", entropy.item())

                buffer.reset()

        # ── Episode end ───────────────────────────────────────────────────
        ep_rewards.append(ep_reward)
        ep_successes.append(float(info.get("success", False)))

        # LPC: update kappa
        new_kappa = lpc.step()
        env.set_difficulty(new_kappa)

        # Curriculum: advance the course (length + obstacles) once the policy
        # succeeds reliably at the current level.
        if cur_on:
            cur_window.append(float(info.get("success", False)))
            if (len(cur_window) == cur_window.maxlen
                    and 100.0 * float(np.mean(cur_window)) >= cur_adv_sr
                    and cur_level < 1.0):
                cur_level = min(1.0, cur_level + cur_step)
                env.set_corridor_level(cur_level)
                cur_window.clear()
                print(f"[curriculum] level up -> {cur_level:.2f}")

        sr_100 = float(np.mean(ep_successes)) * 100
        avg_rew = float(np.mean(ep_rewards))

        logger.record("episode/reward", ep_reward)
        logger.record("episode/success_rate", sr_100)
        logger.record("lpc/kappa", new_kappa)
        logger.record("pget/truncated", float(pget.was_truncated()))

        if episode % cfg["logging"].get("log_every", 10) == 0:
            logger.dump(step=episode)
            print(
                f"  Ep {episode:5d} | Rew={avg_rew:8.1f} | SR={sr_100:.1f}% | kappa={new_kappa:.2f}"
            )

        # Checkpoint
        save_every = cfg["checkpoint"].get("save_every", 100)
        if episode % save_every == 0:
            ckpt = {
                "episode": episode,
                "model": agent.state_dict(),
                "actor_opt": actor_opt.state_dict(),
                "critic_opt": critic_opt.state_dict(),
                "lpc": lpc.state_dict(),
                "sr": sr_100,
            }
            torch.save(ckpt, os.path.join(save_dir, f"policy_ep{episode}.pth"))

        if sr_100 > best_sr:
            best_sr = sr_100
            torch.save(
                {"episode": episode, "model": agent.state_dict(), "sr": sr_100},
                os.path.join(save_dir, "best_policy.pth"),
            )
            print(f"  ✓ Best policy saved (SR={best_sr:.1f}%)")

    env.close()
    logger.close()
    print(f"[train_ppo] Done. Best SR = {best_sr:.1f}%")
    return {
        "best_success_rate": float(best_sr),
        "avg_reward": float(np.mean(ep_rewards)) if ep_rewards else 0.0,
        "episodes": int(episode),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config_ppo.yaml")
    parser.add_argument("--airsim_config", default="configs/config_airsim.yaml")
    args = parser.parse_args()
    # Inject airsim config path
    with open(args.config) as f:
        cfg_check = yaml.safe_load(f)
    cfg_check["airsim_config"] = args.airsim_config
    import json
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(cfg_check, tmp)
        tmp_path = tmp.name
    train(tmp_path)
    os.unlink(tmp_path)
