import torch
from torch.distributions import Independent, Normal
import numpy as np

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

if __name__ == "__main__":
    print("Shape test PPO")
    X = torch.zeros(4, 30)
    act = Actor()

    y = act(X) # mean joint commands
    print(f"Input Actor: {X.shape}, Output Actor {y.shape}")