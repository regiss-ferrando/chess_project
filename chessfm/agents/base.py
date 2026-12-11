
from __future__ import annotations
import chess

class Agent:
    """Select a legal move without changing the board; terminal calls raise ValueError.

    The project treats claimable draws as terminal. RNG state may advance.
    """
    name = 'agent'
    def select_move(self, board: chess.Board) -> chess.Move:
        raise NotImplementedError


def require_playable(board: chess.Board) -> None:
    if board.is_game_over(claim_draw=True):
        raise ValueError('Cannot select a move from a finished game.')
