#!/usr/bin/env bash
python src/connect4_ppo/cli.py --eval --model models/agent_final.pt --episodes 8 --out demo.mp4
