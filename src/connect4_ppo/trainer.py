# src/connect4_ppo/trainer.py
import numpy as np
import torch
import torch.optim as optim
from tqdm import trange
from .buffer import RolloutBuffer
from .utils import log_step

class PPOTrainer:
    def __init__(self, env, actorcrit, rewardnet, device=None, print_every=0):
        device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.env = env
        self.model = actorcrit.to(device)
        self.rm = rewardnet.to(device)
        self.device = device
        self.print_every = print_every
        self.opt = optim.Adam(self.model.parameters(), lr=3e-4)
        self.rm_opt = optim.Adam(self.rm.parameters(), lr=1e-3)
        self.buf = RolloutBuffer()

    def act(self, obs):
        o = torch.tensor(obs).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits, v = self.model(o)
            probs = torch.softmax(logits, -1)
            dist = torch.distributions.Categorical(probs)
            a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).cpu().item()), float(v.cpu().item())

    def collect(self, n=2048):
        obs = self.env.reset()
        for step in range(n):
            a, lp, v = self.act(obs)
            no, r, d, info = self.env.step(a)

            # PRINT EVERY N STEPS (from CLI)
            if self.print_every > 0 and step % self.print_every == 0:
                log_step("Step:", step, self.env.board, a, r, d, info)

            self.buf.add(obs, a, lp, r, float(d), v)
            obs = no
            if d: 
                obs = self.env.reset()

    
    # -------------------------------
    def train_rm(self, epochs=3):
        if not self.buf.data:
            return
        obs = torch.tensor(np.array([t.obs for t in self.buf.data])).float().to(self.device)
        acts = torch.tensor(np.array([t.act for t in self.buf.data])).long().to(self.device)
        rews = torch.tensor(np.array([t.rew for t in self.buf.data])).float().to(self.device)
        aoh = torch.zeros((len(acts), 7), device=self.device)
        aoh[torch.arange(len(acts)), acts] = 1.0
        ds = torch.utils.data.TensorDataset(obs, aoh, rews)
        dl = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True)
        for _ in range(epochs):
            for o, a, r in dl:
                pred = self.rm(o, a)
                loss = ((pred - r) ** 2).mean()
                self.rm_opt.zero_grad()
                loss.backward()
                self.rm_opt.step()

    def update(self, gamma=0.99, lam=0.95, clip=0.2):
        last_obs = self.env._get_obs()
        last_board = torch.tensor(last_obs).float().unsqueeze(0).to(self.device)
        with torch.no_grad():
            _, lv = self.model(last_board)
            lv = lv.item()

        obs, act, oldlogp, ret, adv = self.buf.gae(lv, gamma, lam)

        if len(obs) == 0:
            self.buf.clear()
            return

        self.train_rm()

        obs = obs.to(self.device)
        act = act.to(self.device)
        oldlogp = oldlogp.to(self.device)
        ret = ret.to(self.device)
        adv = ((adv - adv.mean()) / (adv.std() + 1e-8)).to(self.device)

        idx = np.arange(len(obs))
        for _ in range(4):
            np.random.shuffle(idx)
            for i in range(0, len(obs), 128):
                b = idx[i:i+128]
                o = obs[b].squeeze(1)
                a = act[b]
                ol = oldlogp[b]
                r = ret[b]
                ad = adv[b]

                logits, v = self.model(o)
                probs = torch.softmax(logits, -1)
                dist = torch.distributions.Categorical(probs)
                nl = dist.log_prob(a)
                ratio = torch.exp(nl - ol)
                s1 = ratio * ad
                s2 = torch.clamp(ratio, 1-clip, 1+clip) * ad
                a_loss = -torch.min(s1, s2).mean()
                c_loss = (v - r).pow(2).mean()
                ent = dist.entropy().mean()

                loss = a_loss + 0.5 * c_loss - 0.01 * ent

                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.opt.step()

        self.buf.clear()

    def train(self, total_steps=200000, rollout=2048):
        for _ in trange(0, total_steps, rollout):
            self.collect(rollout)
            self.update()
        return self.rm

    def save(self, path="models/agent_final.pt"):
        torch.save(self.model.state_dict(), path)
        try:
            torch.save(self.rm.state_dict(), path.replace("agent", "rewardnet"))
        except:
            pass
