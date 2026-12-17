import torch
from torch.distributions import Independent, Normal
from mjlab.envs import ManagerBasedRlEnv
from env import make_env_cfg

class Actor(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer_1 = torch.nn.Linear(in_features=30, out_features=64)
        self.layer_2 = torch.nn.Linear(in_features=64, out_features=64)
        self.layer_3 = torch.nn.Linear(in_features=64, out_features=12)
        self.log_std = torch.nn.Parameter(torch.full((12,), -1.5))

    def forward(self, X):
        one = torch.tanh(self.layer_1(X))
        two = torch.tanh(self.layer_2(one))
        mean = self.layer_3(two)
        return mean # that's the mean of my gaussian distribution

    def distribution(self, obs):
        mean = self(obs)
        std = self.log_std.exp()
        return Independent(Normal(mean, std), 1)

class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = torch.nn.Linear(in_features=30, out_features=64)
        self.layer_2 = torch.nn.Linear(in_features=64, out_features=64)
        self.layer_3 = torch.nn.Linear(in_features=64, out_features=1)

    def forward(self, X):
        one = torch.tanh(self.layer_1(X))
        two = torch.tanh(self.layer_2(one))
        three = self.layer_3(two).squeeze(-1)
        return three     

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

if __name__ == "__main__":
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    T = 24
    N = 1024 if device=="cuda:0" else 8
    TRAINING = 40
    env = ManagerBasedRlEnv(make_env_cfg(num_envs=N), device=device)
    
    print("Shape test PPO")
    X = torch.zeros(4, 30)
    act = Actor().to(device)
    critic = Critic().to(device)
    y = act(X) # mean joint commands
    print(f"Input Actor: {X.shape}, Output Actor {y.shape}")
    
    # PPO
    # do tot steps in N envs with the actual policy (no grad)
    # compute advantages and returns on your data
    # update step

    episode_return = torch.zeros(N, device=device)
    episode_length = torch.zeros(N, device=device)
    finished_return, finished_length = [], []
    obs = env.reset()[0]["actor"]
    
    for i in range(TRAINING):
        
        current_obs, current_action, current_log_prob, current_value = [], [], [], []
        current_reward, current_terminated, current_truncated = [], [], []
        for t in range(T):
            
            # do T steps in N envs with the actual policy (no grad)
            
            with torch.no_grad():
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
            last_value = critic(obs)
        
        current_obs_stack = torch.stack(current_obs)
        current_action_stack = torch.stack(current_action)
        current_log_prob_stack = torch.stack(current_log_prob)
        current_value_stack = torch.stack(current_value)
        current_reward_stack = torch.stack(current_reward)
        current_terminated_stack = torch.stack(current_terminated)
        current_truncated_stack = torch.stack(current_truncated)
        if i==0:
            print(f"Iter: {i}: \n obs shape: {current_obs_stack.shape},\n action shape: {current_action_stack.shape},\n log_prob: {current_log_prob_stack.shape},\n value stack {current_value_stack.shape},\n reward stack {current_reward_stack.shape},\n terminated stack {current_terminated_stack.shape},\n truncated stack {current_truncated_stack.shape}")
        
        print(f"finished {torch.cat(finished_return)}, length {torch.cat(finished_length)}")
        finished_return.clear()
        finished_length.clear()