import torch
from torch.distributions import Independent, Normal

class ObsNormalizer(torch.nn.Module):
    """Running mean/std delle osservazioni (algoritmo parallelo di Chan/Welford)."""
    def __init__(self, dim, eps=1e-8, clip=5.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.eps = eps
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        batch_mean = x.mean(0)
        batch_var = x.var(0, unbiased=False)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean += delta * batch_count / total
        m2 = self.var * self.count + batch_var * batch_count + delta.pow(2) * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)

class Actor(torch.nn.Module):
    def __init__(self, obs_dim, act_dim) -> None:
        super().__init__()
        self.layer_1 = torch.nn.Linear(in_features=obs_dim, out_features=64)
        self.layer_2 = torch.nn.Linear(in_features=64, out_features=64)
        self.layer_3 = torch.nn.Linear(in_features=64, out_features=act_dim)
        self.log_std = torch.nn.Parameter(torch.zeros(act_dim))  # std iniziale = 1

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
    def __init__(self, obs_dim):
        super().__init__()
        self.layer_1 = torch.nn.Linear(in_features=obs_dim, out_features=64)
        self.layer_2 = torch.nn.Linear(in_features=64, out_features=64)
        self.layer_3 = torch.nn.Linear(in_features=64, out_features=1)

    def forward(self, X):
        one = torch.tanh(self.layer_1(X))
        two = torch.tanh(self.layer_2(one))
        three = self.layer_3(two).squeeze(-1)
        return three
