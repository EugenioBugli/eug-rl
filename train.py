import torch
from mjlab.envs import ManagerBasedRlEnv

from ppo.algorithm import compute_gae, ppo_update
from ppo.networks import Actor, Critic, ObsNormalizer
from tasks.velocity.env_cfg import make_env_cfg

if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    T = 24
    N = 1024 if device=="cuda:0" else 8
    TRAINING = 40
    EPOCHS = 5
    NUM_MINI_BATCHES = 4
    CLIP = 0.2
    LR = 3e-4
    VALUE_COEFFICIENT = 0.5
    ENTROPY_COEFFICIENT = 0.0
    MAX_GRAD_NORM = 1.0
    DESIRED_KL = 0.01  # lr adattivo: tiene la KL per minibatch intorno a questo valore
    env = ManagerBasedRlEnv(make_env_cfg(num_envs=N), device=device)

    obs = env.reset()[0]["actor"]
    obs_dim = obs.shape[-1]
    act_dim = env.action_manager.total_action_dim

    normalizer = ObsNormalizer(obs_dim).to(device)
    act = Actor(obs_dim, act_dim).to(device)
    critic = Critic(obs_dim).to(device)
    params = list(act.parameters()) + list(critic.parameters())
    optim = torch.optim.Adam(params, lr=LR)
    lr = LR

    # PPO
    # do tot steps in N envs with the actual policy (no grad)
    # compute advantages and returns on your data
    # update step

    episode_return = torch.zeros(N, device=device)
    episode_length = torch.zeros(N, device=device)
    finished_return, finished_length = [], []

    for i in range(TRAINING):

        current_obs, current_action, current_log_prob, current_value = [], [], [], []
        current_reward, current_terminated, current_truncated = [], [], []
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

            current_reward.append(reward)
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

        b_obs = current_obs_stack.reshape(-1, obs_dim) # (T, N, obs_dim) to (T*N, obs_dim)
        b_action = current_action_stack.reshape(-1, act_dim) # (T, N, act_dim) to (T*N, act_dim)
        b_old_log_prob = current_log_prob_stack.reshape(-1) # (T, N) to (T*N,)
        b_adv = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        stats, lr = ppo_update(
            act, critic, optim, b_obs, b_action, b_old_log_prob, b_adv, b_returns, lr,
            epochs=EPOCHS, num_mini_batches=NUM_MINI_BATCHES, clip=CLIP,
            value_coefficient=VALUE_COEFFICIENT, entropy_coefficient=ENTROPY_COEFFICIENT,
            max_grad_norm=MAX_GRAD_NORM, desired_kl=DESIRED_KL,
        )

        done_returns = torch.cat(finished_return)
        done_lengths = torch.cat(finished_length)
        if done_returns.numel() > 0:
            ep_info = f"ep_return {done_returns.mean().item():7.3f} | ep_len {done_lengths.mean().item():6.1f} ({done_returns.numel()} ep)"
        else:
            ep_info = "ep_return    n/a  | ep_len    n/a"
        print(
            f"iter {i:4d} | rew/step {current_reward_stack.mean().item():.4f} | {ep_info} | "
            f"pi_loss {stats['policy_loss']:+.4f} | v_loss {stats['value_loss']:.4f} | "
            f"entropy {stats['entropy']:.3f} | kl {stats['approx_kl']:.4f} | "
            f"clip {stats['clip_frac']:.3f} | lr {lr:.1e} | std {act.log_std.exp().mean().item():.3f}"
        )
        finished_return.clear()
        finished_length.clear()

    env.close()