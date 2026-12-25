from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import torch
import tyro
import wandb
from mjlab.envs import ManagerBasedRlEnv

from ppo.algorithm import compute_gae, ppo_update
from ppo.networks import Actor, Critic, ObsNormalizer
from tasks.velocity.env_cfg import make_env_cfg


@dataclass
class TrainCfg:
    # rollout
    num_envs: int | None = None  # None -> 1024 su GPU, 8 su CPU
    num_steps: int = 24          # T: step per env in ogni rollout
    iterations: int = 40
    seed: int = 0
    # PPO
    epochs: int = 5
    num_mini_batches: int = 4
    clip: float = 0.2
    lr: float = 3e-4
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    max_grad_norm: float = 1.0
    desired_kl: float = 0.01  # lr adattivo: tiene la KL per minibatch intorno a questo valore
    # logging / checkpoint
    log_dir: str = "logs"
    save_interval: int = 100
    wandb_project: str = "eug-rl"
    wandb_entity: str | None = "eugeniobugli"  # utente o team wandb; None -> env var WANDB_ENTITY
    wandb_mode: str = "online"  # online | offline | disabled


def save_checkpoint(path, i, act, critic, normalizer, optim, lr, cfg, obs_dim, act_dim):
    # il normalizer va salvato: senza le sue statistiche la policy vede input
    # su una scala diversa da quella su cui è stata allenata
    torch.save(
        {
            "iteration": i,
            "actor": act.state_dict(),
            "critic": critic.state_dict(),
            "normalizer": normalizer.state_dict(),
            "optimizer": optim.state_dict(),
            "lr": lr,
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "cfg": asdict(cfg),
        },
        path,
    )


def main(cfg: TrainCfg):
    torch.manual_seed(cfg.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    T = cfg.num_steps
    N = cfg.num_envs or (1024 if device == "cuda:0" else 8)

    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(cfg.log_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    wandb.init(
        project=cfg.wandb_project,
        entity=cfg.wandb_entity,
        name=run_name,
        config={**asdict(cfg), "num_envs": N, "device": device},
        dir=run_dir,
        mode=cfg.wandb_mode,
    )

    env = ManagerBasedRlEnv(make_env_cfg(num_envs=N), device=device)

    obs = env.reset()[0]["actor"]
    obs_dim = obs.shape[-1]
    act_dim = env.action_manager.total_action_dim

    normalizer = ObsNormalizer(obs_dim).to(device)
    act = Actor(obs_dim, act_dim).to(device)
    critic = Critic(obs_dim).to(device)
    params = list(act.parameters()) + list(critic.parameters())
    optim = torch.optim.Adam(params, lr=cfg.lr)
    lr = cfg.lr

    # PPO
    # do tot steps in N envs with the actual policy (no grad)
    # compute advantages and returns on your data
    # update step

    episode_return = torch.zeros(N, device=device)
    episode_length = torch.zeros(N, device=device)
    finished_return, finished_length = [], []

    for i in range(cfg.iterations):

        current_obs, current_action, current_log_prob, current_value = [], [], [], []
        current_reward, current_terminated, current_truncated = [], [], []
        # termini di reward/terminazione degli episodi finiti (mjlab li mette in extras["log"])
        episode_log = defaultdict(list)
        for t in range(T):

            # do T steps in N envs with the actual policy (no grad)

            with torch.no_grad():
                # aggiorno le statistiche e salvo le obs già normalizzate:
                # nell'update la policy vede esattamente lo stesso input del rollout
                normalizer.update(obs)
                obs = normalizer(obs)
                dist = act.distribution(obs)
                action = dist.sample() # you're exploring -> gaussian noise : you're not taking the means like you should duraing evaluation/deploy
                log_prob = dist.log_prob(action)
                value = critic(obs)

                current_obs.append(obs)
                current_action.append(action)
                current_log_prob.append(log_prob)
                current_value.append(value)

            next_obs_dict, reward, terminated, truncated, extras = env.step(action)

            # clone: mjlab restituisce sempre lo stesso buffer e lo sovrascrive a ogni step
            current_reward.append(reward.clone())
            # terminated when the robot falls, truncated when you run out of time
            current_terminated.append(terminated.float())
            current_truncated.append(truncated.float())

            obs = next_obs_dict["actor"]

            episode_return += reward
            episode_length += 1
            episode_is_done = terminated | truncated

            finished_return.append(episode_return[episode_is_done])
            finished_length.append(episode_length[episode_is_done])

            episode_return[episode_is_done] = 0
            episode_length[episode_is_done] = 0

            for key, val in extras.get("log", {}).items():
                episode_log[key].append(float(val))

        with torch.no_grad():
            last_value = critic(normalizer(obs))

        current_obs_stack = torch.stack(current_obs)
        current_action_stack = torch.stack(current_action)
        current_log_prob_stack = torch.stack(current_log_prob)
        current_value_stack = torch.stack(current_value)
        current_reward_stack = torch.stack(current_reward)
        current_terminated_stack = torch.stack(current_terminated)
        current_truncated_stack = torch.stack(current_truncated)

        advantages, returns = compute_gae(current_reward_stack, current_value_stack, current_terminated_stack, current_truncated_stack, last_value)

        b_obs = current_obs_stack.reshape(-1, obs_dim)       # (T, N, obs_dim) → (T*N, obs_dim)
        b_action = current_action_stack.reshape(-1, act_dim)  # (T, N, act_dim) → (T*N, act_dim)
        b_old_log_prob = current_log_prob_stack.reshape(-1)  # (T, N) → (T*N,)
        b_adv = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        stats, lr = ppo_update(
            act, critic, optim, b_obs, b_action, b_old_log_prob, b_adv, b_returns, lr,
            epochs=cfg.epochs, num_mini_batches=cfg.num_mini_batches, clip=cfg.clip,
            value_coefficient=cfg.value_coefficient, entropy_coefficient=cfg.entropy_coefficient,
            max_grad_norm=cfg.max_grad_norm, desired_kl=cfg.desired_kl,
        )

        # ---- logging ----
        rew_per_step = current_reward_stack.mean().item()
        action_std = act.log_std.exp().mean().item()
        log = {
            "train/rew_per_step": rew_per_step,
            "loss/policy": stats["policy_loss"],
            "loss/value": stats["value_loss"],
            "policy/entropy": stats["entropy"],
            "policy/approx_kl": stats["approx_kl"],
            "policy/clip_frac": stats["clip_frac"],
            "policy/action_std": action_std,
            "policy/lr": lr,
            "train/env_steps": (i + 1) * T * N,
        }
        # media dei termini per episodio (Episode_Reward/*, Episode_Termination/*, ...)
        for key, vals in episode_log.items():
            log[key] = sum(vals) / len(vals)

        done_returns = torch.cat(finished_return)
        done_lengths = torch.cat(finished_length)
        if done_returns.numel() > 0:
            log["train/episode_return"] = done_returns.mean().item()
            log["train/episode_length"] = done_lengths.mean().item()
            ep_info = f"ep_return {log['train/episode_return']:7.3f} | ep_len {log['train/episode_length']:6.1f} ({done_returns.numel()} ep)"
        else:
            ep_info = "ep_return    n/a  | ep_len    n/a"
        wandb.log(log, step=i)
        print(
            f"iter {i:4d} | rew/step {rew_per_step:.4f} | {ep_info} | "
            f"pi_loss {stats['policy_loss']:+.4f} | v_loss {stats['value_loss']:.4f} | "
            f"entropy {stats['entropy']:.3f} | kl {stats['approx_kl']:.4f} | "
            f"clip {stats['clip_frac']:.3f} | lr {lr:.1e} | std {action_std:.3f}"
        )
        finished_return.clear()
        finished_length.clear()

        # ---- checkpoint ----
        if (i + 1) % cfg.save_interval == 0 or i + 1 == cfg.iterations:
            path = run_dir / f"model_{i + 1}.pt"
            save_checkpoint(path, i + 1, act, critic, normalizer, optim, lr, cfg, obs_dim, act_dim)
            print(f"saved {path}")

    env.close()
    wandb.finish()


if __name__ == "__main__":
    main(tyro.cli(TrainCfg))
