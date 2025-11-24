# src/connect4_ppo/models.py
import torch
import torch.nn as nn

class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten()
        )
        with torch.no_grad():
            dummy = torch.zeros(1,2,6,7)
            conv_out = self.conv(dummy).shape[1]
        self.actor = nn.Sequential(nn.Linear(conv_out, 128), nn.Tanh(), nn.Linear(128, 7))
        self.critic = nn.Sequential(nn.Linear(conv_out, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, x):
        if x.dim() == 3: x = x.unsqueeze(0)
        f = self.conv(x.float())
        return self.actor(f), self.critic(f).squeeze(-1)

class RewardNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1), nn.ReLU(), nn.Flatten())
        with torch.no_grad():
            dummy = torch.zeros(1,2,6,7)
            sz = self.conv(dummy).shape[1]
        self.head = nn.Sequential(nn.Linear(sz + 7, 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(self, obs, aoh):
        if obs.dim() == 3: obs = obs.unsqueeze(0)
        f = self.conv(obs.float())
        return self.head(torch.cat([f, aoh], dim=-1)).squeeze(-1)
