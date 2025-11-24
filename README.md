# Connect4 PPO Agent 🎮🤖  
**Deep Reinforcement Learning Agent using PPO + Reward Model for Connect4**  
A fully modular Connect4 RL system with PPO, reward shaping, GPU acceleration, evaluation video recording, and detailed environment explanation.

---

# 🚀 Features
- ✔️ PPO (Proximal Policy Optimization) implemented from scratch  
- ✔️ Custom Connect4 environment  
- ✔️ Opponents: Random / Heuristic / Mixed  
- ✔️ Reward shaping + Reward Model (RM)  
- ✔️ CUDA support (GTX 1650 supported)  
- ✔️ Evaluation with MP4 video export  
- ✔️ Modular package structure for VS Code  
- ✔️ CLI commands for easy training/evaluation  
- ✔️ Step logging with `--print-every N`

---

# 📁 Project Structure

connect4-ppo/  
│  
├── src/connect4_ppo/  
│   ├── env.py  
│   ├── models.py  
│   ├── trainer.py  
│   ├── buffer.py  
│   ├── eval.py  
│   ├── utils.py  
│   ├── __init__.py  
│   └── cli.py  
│  
├── models/ ← saved model files  
├── checkpoints/ ← optional temporary checkpoints  
│  
├── demo.mp4  
├── requirements.txt  
└── README.md  

---

# 🔧 Installation

### 1. Create Virtual Environment  
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies  
GPU (GTX 1650 works):  
```powershell
pip install torch==2.5.1+cu118 torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Install remaining requirements:  
```powershell
pip install -r requirements.txt
```

For MP4 output:  
```powershell
pip install "imageio[ffmpeg]"
```

---

# 🏋️ Training

### Basic training (5k steps):
```powershell
python -m src.connect4_ppo.cli --train --steps 5000 --rollout 1024
```

### Train with GPU:
```powershell
python -m src.connect4_ppo.cli --train --steps 100000 --rollout 2048
```

### Train long (800k steps):
```powershell
python -m src.connect4_ppo.cli --train --steps 800000 --rollout 2048 --print-every 1000
```

---

# 📊 Step Logging Options

Print every 1000 steps:
```powershell
--print-every 1000
```

Disable:
```powershell
--print-every 0
```

---

# 🎥 Evaluation & Video Recording

Run evaluation:
```powershell
python -m src.connect4_ppo.cli --eval --model models/agent_final.pt --episodes 8 --out demo.mp4 --print-every 1000
```

Outputs:
- `demo.mp4`  
- Logging per step  
- Summary:
```
Eval results: {'wins': 4, 'losses': 3, 'draws': 1, 'illegal': 0}
```

---

# 🧩 Example Training Log (Formatted)
```
Step: 2000
State:
 0  0  0 -1  0  0  0
 0 -1  0 -1 -1  0  0
 ...
Action Taken: 6
Reward: 1.810
Done: False
-----------------------------------------------------
```

---

# 🧠 Model Architecture

### CNN Feature Extractor
```
Conv2D(2 → 32)
Conv2D(32 → 64)
Flatten
```

### Actor Head
- Linear → Tanh → Linear  
- Output: **7 logits** (one per column)

### Critic Head
- Linear → Tanh → Linear  
- Output: **Value estimate**

### Reward Model (RM)
Learns shaped reward value:
- Input: obs + one-hot(action)  
- Loss: MSE  
- Helps training stabilize and speed up.

---

# 🔷 Environment: Complete Explanation

## ✔ Board Setup  
- Dimensions: **6 rows × 7 columns**  
- Agent pieces → `+1`  
- Opponent pieces → `-1`  
- Empty → `0`  

Board stored as:
```
env.board  # shape: (6, 7)
```

Opponent can be:
- Random
- Heuristic
- Mixed (random + heuristic)

---

# 🔷 State (Observation)

State is represented as **2 channels**:

### Channel 0 → agent pieces (1 → 1, else 0)  
### Channel 1 → opponent pieces (-1 → 1, else 0)

Created in `_get_obs()`:
```python
ch_agent = (self.board == 1).astype(np.float32)
ch_opp   = (self.board == -1).astype(np.float32)
obs = np.stack([ch_agent, ch_opp], axis=0)
```

### Final Shape:
```
(2, 6, 7)
```

Why 2 channels?
- CNN easily learns patterns of runs, threats, and shapes.

---

# 🔷 Action Space

Actions are:
```
0 1 2 3 4 5 6
```
Each number = drop piece in that column.

PPO samples action:
```python
dist = Categorical(probs)
a = dist.sample()
```

### Illegal action (column full)?
- `done = True`
- `reward = -0.5`
- `info["invalid"] = True`

---

# 🔷 Reward System

## 1️⃣ Terminal Rewards
| Situation | Reward |
|----------|--------|
| Agent wins | +1.0 |
| Opponent wins | -1.0 |
| Draw | 0 |
| Illegal | -0.5 |

---

## 2️⃣ Reward Shaping (Dense Rewards)

Formula:
```python
shaped = 0.06*a2 + 0.30*a3 - 0.22*o3
```

Where:
- `a2` = agent 2-in-a-row
- `a3` = agent 3-in-a-row  
- `o3` = opponent 3-in-a-row

Meaning:
- Reward forming good patterns  
- Penalize opponent threats  
- Helps learn much faster than sparse win/loss rewards

---

## 3️⃣ Reward Model (RewardNet)

Learns to approximate reward:
```
predicted_reward ≈ true_reward
```

Uses obs + one-hot(action) → MLP.  
Boosts sample efficiency and smoothens updates.

---

# 🔷 Episode Flow (Step-by-Step)
1. Agent chooses an action  
2. Piece placed  
3. Check win → +1  
4. Check draw → 0  
5. Apply shaped reward  
6. Opponent moves  
7. Check opponent win → -1  
8. Continue or finish  

---

# 🔷 Quick Explanation for Teachers (Copy/Paste)
```
State is a (2×6×7) tensor with channel 0 storing the agent’s moves and channel 1 the opponent’s moves. Actions are integers 0–6 representing which column to drop a Connect4 piece in. Rewards include terminal outcomes (+1 win, -1 loss, 0 draw), illegal move penalty (-0.5), and shaped non-terminal rewards based on pattern counts (0.06*a2 + 0.30*a3 - 0.22*o3). The environment alternates between the agent and a random/heuristic/mixed opponent until terminal conditions. The PPO agent uses a CNN Actor–Critic network and GAE, with an auxiliary RewardNet trained via MSE.
```

---

# ✨ Future Improvements
- GUI for human play  
- Self-play training  
- Curriculum learning  
- SB3 compatibility  
- Monte-Carlo tree search opponent  

---


