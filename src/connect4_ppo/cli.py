# src/connect4_ppo/cli.py
import argparse
from .env import Connect4Env
from .models import ActorCritic, RewardNet
from .trainer import PPOTrainer
from .eval import evaluate_and_record
from pathlib import Path
import torch

def ensure_dirs():
    Path("models").mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(parents=True, exist_ok=True)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train", action="store_true")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--rollout", type=int, default=2048)

    p.add_argument("--eval", action="store_true")
    p.add_argument("--model", type=str, default=None)
    p.add_argument("--episodes", type=int, default=8)
    p.add_argument("--out", type=str, default="connect4_demo.mp4")

    # NEW ARGUMENT
    p.add_argument("--print-every", type=int, default=0,
                   help="Print board every N steps (0 = no printing)")

    return p.parse_args()

def main():
    args = parse_args()
    ensure_dirs()

    if args.train:
        env = Connect4Env(opponent="mixed", reward_shaping=True, render_cell=56)
        actor = ActorCritic()
        rewardnet = RewardNet()
        trainer = PPOTrainer(env, actor, rewardnet, device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
                             print_every=args.print_every)

        print("Starting training...")
        trainer.train(total_steps=args.steps, rollout=args.rollout)
        trainer.save("models/agent_final.pt")
        print("Saved models to models/agent_final.pt")

    if args.eval:
        if not args.model:
            print("Provide --model path")
            return

        vid, res = evaluate_and_record(model_path=args.model,
                                       episodes=args.episodes,
                                       out=args.out,
                                       print_every=args.print_every)

        print("Eval results:", res)
        print("Video saved:", vid)

if __name__ == "__main__":
    main()
