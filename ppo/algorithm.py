import torch


def compute_gae(reward, value, terminated, truncated, last_value, gamma=0.99, lambd=0.95):
    reward = reward + gamma*value*truncated
    A = torch.zeros_like(reward)
    next_adv = torch.zeros_like(last_value)
    next_value = torch.zeros_like(last_value)
    done = torch.maximum(terminated, truncated)
    for t in reversed(range(reward.shape[0])):
        if t == reward.shape[0]-1:
           next_value = last_value
        else:
           next_value = value[t+1]

        # delta_t = reward_t + gamma * V(s_{t+1}) - V(s_t)
        delta = reward[t] + gamma*next_value*(1-done[t]) - value[t]
        # A_t = delta_t + gamma*lambda * A_{t+1}
        next_adv = delta + gamma*lambd*(1-done[t])*next_adv
        A[t] = next_adv

    # A : quanto è andata meglio del previsto aka il peso dell'actor
    # A + value : quanto vale davvero lo stato aka il target del critic
    return A, A + value


def ppo_update(act, critic, optim, b_obs, b_action, b_old_log_prob, b_adv, b_returns, lr,
               epochs, num_mini_batches, clip, value_coefficient, entropy_coefficient,
               max_grad_norm, desired_kl):
    """Fa `epochs` passate di PPO sul batch del rollout.

    Ritorna le statistiche medie sugli update e il nuovo lr (adattato con la KL).
    """
    params = [p for group in optim.param_groups for p in group["params"]]

    # normalizzo gli adv sull'intero batch
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

    batch_size = b_obs.shape[0]
    minibatch_size = batch_size // num_mini_batches

    stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}
    num_updates = 0

    for epoch in range(epochs):
        perm = torch.randperm(batch_size, device=b_obs.device)
        for start in range(0, batch_size, minibatch_size):
            idx = perm[start : start + minibatch_size]

            dist = act.distribution(b_obs[idx])
            new_log_prob = dist.log_prob(b_action[idx])
            entropy = dist.entropy().mean()
            log_ratio = new_log_prob - b_old_log_prob[idx]
            ratio = torch.exp(log_ratio)

            # clipped surrogate: L = -E[min(r*A, clip(r, 1-eps, 1+eps)*A)]
            adv = b_adv[idx]
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
            policy_loss = -torch.min(surr1, surr2).mean()

            # critic regredisce verso i returns della GAE
            value_loss = (critic(b_obs[idx]) - b_returns[idx]).pow(2).mean()

            loss = policy_loss + value_coefficient * value_loss - entropy_coefficient * entropy

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            optim.step()

            with torch.no_grad():
                # stimatore k3 di KL(old || new), sempre >= 0
                approx_kl = ((ratio - 1) - log_ratio).mean()
                clip_frac = ((ratio - 1).abs() > clip).float().mean()

            # KL troppo alta -> passi più piccoli, troppo bassa -> passi più grandi
            if approx_kl > 2.0 * desired_kl:
                lr = max(1e-5, lr / 1.5)
            elif approx_kl < desired_kl / 2.0:
                lr = min(1e-2, lr * 1.5)
            for group in optim.param_groups:
                group["lr"] = lr
            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy.item()
            stats["approx_kl"] += approx_kl.item()
            stats["clip_frac"] += clip_frac.item()
            num_updates += 1

    stats = {k: v / num_updates for k, v in stats.items()}
    return stats, lr
