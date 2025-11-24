# src/connect4_ppo/env.py
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    FONT = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    FONT_LARGE = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
except Exception:
    FONT = ImageFont.load_default(); FONT_LARGE = ImageFont.load_default()

def text_size(font, text):
    if hasattr(font, "getbbox"):
        bbox = font.getbbox(text)
        return bbox[2]-bbox[0], bbox[3]-bbox[1]
    return font.getsize(text)

class Connect4Env:
    ROWS = 6; COLS = 7
    def __init__(self, opponent="mixed", reward_shaping=True, render_cell=56):
        self.opponent = opponent
        self.reward_shaping = reward_shaping
        self.render_cell = render_cell
        self.reset()

    def reset(self):
        self.board = np.zeros((self.ROWS, self.COLS), dtype=np.int8)
        self.done = False
        self.last_move = None
        self.winning_line = None
        return self._get_obs()

    def _get_obs(self):
        ch_agent = (self.board == 1).astype(np.float32)
        ch_opp = (self.board == -1).astype(np.float32)
        return np.stack([ch_agent, ch_opp], axis=0)

    def legal_actions(self):
        return [c for c in range(self.COLS) if self.board[0,c] == 0]

    def _drop(self, col, player):
        for r in range(self.ROWS-1, -1, -1):
            if self.board[r,col] == 0:
                self.board[r,col] = player
                return r
        return None

    def _is_draw(self):
        return (self.board[0] != 0).all()

    def _check_winner_and_line(self, board=None):
        B = self.board if board is None else board
        R,C = self.ROWS, self.COLS
        # horizontal
        for r in range(R):
            for c in range(C-3):
                s = B[r, c:c+4].sum()
                if s == 4: return 1, [(r, c+i) for i in range(4)]
                if s == -4: return -1, [(r, c+i) for i in range(4)]
        # vertical
        for c in range(C):
            for r in range(R-3):
                s = B[r:r+4, c].sum()
                if s == 4: return 1, [(r+i, c) for i in range(4)]
                if s == -4: return -1, [(r+i, c) for i in range(4)]
        # diag down-right
        for r in range(R-3):
            for c in range(C-3):
                vals = [B[r+i,c+i] for i in range(4)]
                if sum(vals) == 4: return 1, [(r+i,c+i) for i in range(4)]
                if sum(vals) == -4: return -1, [(r+i,c+i) for i in range(4)]
        # diag up-right
        for r in range(3, R):
            for c in range(C-3):
                vals = [B[r-i,c+i] for i in range(4)]
                if sum(vals) == 4: return 1, [(r-i,c+i) for i in range(4)]
                if sum(vals) == -4: return -1, [(r-i,c+i) for i in range(4)]
        return 0, None

    def _simulate(self, B, c, p):
        for r in range(self.ROWS-1, -1, -1):
            if B[r,c] == 0:
                B[r,c] = p; return

    def _heuristic(self, legal):
        # win
        for c in legal:
            tmp = self.board.copy(); self._simulate(tmp, c, -1)
            w,_ = self._check_winner_and_line(tmp)
            if w == -1: return c
        # block
        for c in legal:
            tmp = self.board.copy(); self._simulate(tmp, c, 1)
            w,_ = self._check_winner_and_line(tmp)
            if w == 1: return c
        if 3 in legal: return 3
        return random.choice(legal)

    def _opp_action(self):
        legal = self.legal_actions()
        if not legal: return None
        if isinstance(self.opponent, str):
            if self.opponent == "random":
                return random.choice(legal)
            if self.opponent == "mixed":
                if random.random() < 0.45:
                    return random.choice(legal)
                return self._heuristic(legal)
            if self.opponent == "heuristic":
                return self._heuristic(legal)
        # model opponent (not used by default)
        if hasattr(self.opponent, 'predict'):
            flat = self._get_obs().ravel()
            a, _ = self.opponent.predict(flat, deterministic=True)
            a = int(a)
            if a in legal: return a
            return random.choice(legal)
        return random.choice(legal)

    def _count_runs(self, B, player):
        two = three = 0
        for r in range(self.ROWS):
            for c in range(self.COLS-1):
                if np.sum(B[r, c:c+2] == player) == 2: two += 1
            for c in range(self.COLS-2):
                if np.sum(B[r, c:c+3] == player) == 3: three += 1
        return two, three

    def _shape(self):
        a2,a3 = self._count_runs(self.board, 1); o2,o3 = self._count_runs(self.board, -1)
        return 0.06*a2 + 0.30*a3 - 0.22*o3

    def step(self, action):
        info = {}
        if self.done:
            return self._get_obs(), 0.0, True, info

        if action < 0 or action >= self.COLS or self.board[0, action] != 0:
            self.done = True
            info['invalid'] = True
            return self._get_obs(), -0.5, True, info

        r = self._drop(action, 1)
        self.last_move = (r, action, 1)
        w, line = self._check_winner_and_line()
        if w == 1:
            self.done = True; self.winning_line = line; info['winner'] = 1
            return self._get_obs(), 1.0, True, info

        if self._is_draw():
            self.done = True
            return self._get_obs(), 0.0, True, info

        shaped = self._shape() if self.reward_shaping else 0.0

        opp = self._opp_action()
        if opp is not None:
            r2 = self._drop(opp, -1)
            self.last_move = (r2, opp, -1)
            w2, line2 = self._check_winner_and_line()
            if w2 == -1:
                self.done = True; self.winning_line = line2; info['winner'] = -1
                return self._get_obs(), -1.0, True, info

        if self._is_draw():
            self.done = True
            return self._get_obs(), 0.0, True, info

        return self._get_obs(), float(shaped), False, info

    def render_frame(self):
        cell = self.render_cell
        H = self.ROWS * cell; W = self.COLS * cell
        canvas = np.ones((H, W, 3), dtype=np.uint8) * 245
        for r in range(self.ROWS):
            for c in range(self.COLS):
                y0 = r*cell; x0 = c*cell
                canvas[y0:y0+cell, x0:x0+cell] = 230
                v = self.board[r,c]
                if v != 0:
                    color = np.array([210, 70, 70]) if v==1 else np.array([70, 120, 210])
                    cy, cx = y0+cell//2, x0+cell//2
                    rr, cc = np.ogrid[y0:y0+cell, x0:x0+cell]
                    mask = (rr-cy)**2 + (cc-cx)**2 <= (cell//2-6)**2
                    region = canvas[y0:y0+cell, x0:x0+cell]
                    region[mask] = color
                    canvas[y0:y0+cell, x0:x0+cell] = region
        board_img = Image.fromarray(canvas)
        lines = [" ".join(f"{int(x):2d}" for x in row) for row in self.board]
        cell_h = 18; w2 = 300; h2 = max(board_img.height, cell_h*len(lines)+12)
        matrix = Image.new("RGB", (w2, h2), (250,250,250)); d = ImageDraw.Draw(matrix)
        y = 6
        for line in lines:
            d.text((6,y), line, fill=(10,10,10), font=FONT); y+=cell_h
        Wtot = board_img.width + matrix.width; Htot = max(board_img.height, matrix.height)
        combined = Image.new("RGB", (Wtot, Htot), (255,255,255))
        combined.paste(board_img, (0,0)); combined.paste(matrix, (board_img.width, 0))
        return np.array(combined)
