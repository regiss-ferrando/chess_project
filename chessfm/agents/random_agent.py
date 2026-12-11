
from __future__ import annotations
import random
import chess
from .base import Agent, require_playable

class RandomAgent(Agent):
    name = 'random'
    def select_move(self, board: chess.Board) -> chess.Move:
        require_playable(board)
        return random.choice(list(board.legal_moves))
