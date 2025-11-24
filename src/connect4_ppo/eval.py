# src/connect4_ppo/eval.py
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import imageio
import random
import torch
from .models import ActorCritic
from .env import text_size
from .utils import log_step  # pretty logging helper

try:
    FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    FONT_LARGE = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
except Exception:
    FONT = ImageFont.load_default(); FONT_LARGE = ImageFont.load_default()

def draw_overlay(frame, header, footer=None):
    img = Image.fromarray(frame); d = ImageDraw.Draw(img, "RGBA"); W,H = img.size
    if header:
        rect_h = 22*len(header)+6; d.rectangle([(0,0),(W,rect_h)], fill=(20,20,20,200))
        y=4
        for line in header:
            d.text((8,y), line, fill="white", font=FONT); y+=22
    if footer:
        w,h = text_size(FONT_LARGE, footer)
        d.rectangle([(0,H-40),(W,H)], fill=(0,0,0,160))
        d.text(((W-w)/2, H-34), footer, fill="white", font=FONT_LARGE)
    return np.array(img)

def evaluate_and_record(model_path, episodes=8, out="connect4_demo.mp4", eps=0.15, render_cell=56, print_every=0):
    """
    Evaluate a saved actor model and record a video.
    - model_path: path to saved agent state_dict
    - episodes: number of episodes to run
    - out: output video path
    - eps: random action epsilon during eval
    - render_cell: frame cell size
    - print_every: if >0, print formatted board/info every N steps
    """
    from .env import Connect4Env
    env = Connect4Env(opponent="mixed", reward_shaping=True, render_cell=render_cell)
    actor = ActorCritic().to(torch.device('cpu'))
    actor.load_state_dict(torch.load(model_path, map_location='cpu'))
    actor.eval()
    frames=[]
    res={'wins':0,'losses':0,'draws':0,'illegal':0}
    for ep in range(1, episodes+1):
        obs = env.reset(); done=False; step=0; last_r=0; info={}
        while not done:
            step+=1
            t = torch.tensor(obs).float().unsqueeze(0)
            with torch.no_grad():
                logits, _ = actor(t)
                probs = torch.softmax(logits, -1).cpu().numpy()[0]
            if random.random() < eps:
                legal = env.legal_actions(); a = random.choice(legal) if legal else 0; actor_txt=f"Agent (eps) -> {a}"
            else:
                a = int(np.argmax(probs)); actor_txt=f"Agent -> {a}"
            frames.append(draw_overlay(env.render_frame(), [f"Ep {ep}/{episodes}", f"Step {step}"], actor_txt))
            obs, r, done, info = env.step(a)
            last_r=r

            # PRINT every N steps if requested
            if print_every > 0 and step % print_every == 0:
                try:
                    log_step("Step:", step, env.board, a, r, done, info)
                except Exception:
                    pass

            if done:
                if info.get("invalid",False): step_txt="Illegal -> terminal"
                elif r>0: step_txt="WINNER: Agent"
                elif r<0: step_txt="WINNER: Opponent"
                else: step_txt="DRAW"
            else:
                if env.last_move and env.last_move[2]==-1:
                    step_txt=f"Opponent -> col {env.last_move[1]}"
                else: step_txt="Move executed"
            frames.append(draw_overlay(env.render_frame(), [f"Ep {ep}/{episodes}", f"Step {step}"], step_txt))
        if last_r>0: res['wins']+=1
        elif last_r<0:
            if info.get("invalid",False): res['illegal']+=1
            res['losses']+=1
        else: res['draws']+=1
    imageio.mimsave(out, frames, fps=3)
    return out, res
