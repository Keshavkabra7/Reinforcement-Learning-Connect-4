# src/connect4_ppo/utils.py

def format_board_from_boardmat(board):
    """
    board: numpy array shape (6,7) with values -1,0,1
    returns formatted string like:
     0  0  0 -1  0  0  0
     ...
    """
    lines = []
    for r in range(board.shape[0]):
        row = " ".join(f"{int(x):2d}" for x in board[r])
        lines.append(row)
    return "\n".join(lines)


def log_step(prefix, step, board, action, reward, done, info):
    """
    Prints a nicely formatted step block.
    prefix: string shown before 'Step' (e.g. "Step:")
    step: int
    board: 2D numpy array (6,7) containing -1/0/1
    action: int
    reward: float
    done: bool
    info: dict
    """
    print(f"{prefix} {step}")
    print("State:")
    print(format_board_from_boardmat(board))
    print()
    print(f"Action Taken: {action}")
    print(f"Reward: {reward:.3f}")
    print(f"Done: {done}")
    print(f"Info: {info}")
    print("-" * 53)
