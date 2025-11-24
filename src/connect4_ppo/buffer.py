# src/connect4_ppo/buffer.py
from collections import namedtuple
import numpy as np
import torch

Trans = namedtuple("Trans", "obs act logp rew done val")
class RolloutBuffer:
    def __init__(self): self.data = []
    def add(self, *x): self.data.append(Trans(*x))
    def clear(self): self.data = []
    def gae(self, last_val, gamma=0.99, lam=0.95):
        if not self.data:
            return (torch.empty(0,2,6,7),)*5
        obs = np.array([t.obs for t in self.data], dtype=np.float32)
        act = np.array([t.act for t in self.data], dtype=np.int64)
        rew = np.array([t.rew for t in self.data], dtype=np.float32)
        val = np.array([t.val for t in self.data], dtype=np.float32)
        done = np.array([t.done for t in self.data], dtype=np.float32)
        adv = np.zeros_like(rew); gae = 0.0
        for i in reversed(range(len(rew))):
            mask = 1.0 - done[i]
            nv = last_val if i == len(rew)-1 else val[i+1]
            delta = rew[i] + gamma * nv * mask - val[i]
            gae = delta + gamma * lam * mask * gae
            adv[i] = gae
        ret = adv + val
        return (torch.tensor(obs).float(),
                torch.tensor(act).long(),
                torch.tensor([t.logp for t in self.data]).float(),
                torch.tensor(ret).float(),
                torch.tensor(adv).float())
