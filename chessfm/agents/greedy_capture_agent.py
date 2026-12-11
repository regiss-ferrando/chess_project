
from __future__ import annotations
import random
import chess
from .base import Agent, require_playable

VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}

class GreedyCaptureAgent(Agent):
    """Choose an immediately valuable capture, breaking ties randomly."""
    name = 'greedy_capture'
    def select_move(self, board: chess.Board) -> chess.Move:
        require_playable(board)
        best, best_score = [], -10**9
        for move in board.legal_moves:
            score = 0
            if board.is_capture(move):
                victim = board.piece_at(move.to_square)
                if board.is_en_passant(move):
                    score += VALUES[chess.PAWN]
                if victim:
                    score += VALUES[victim.piece_type]
            if score > best_score:
                best, best_score = [move], score
            elif score == best_score:
                best.append(move)
        return random.choice(best)
