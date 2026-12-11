from __future__ import annotations

import chess
import numpy as np


def legal_move_mask(board, move_vocab):
    """Return a vocabulary-aligned mask of legal moves on the rules board."""
    from chessfm.tokenization.validation import validate_move_vocab
    validate_move_vocab(move_vocab)
    mask = np.zeros(len(move_vocab), dtype=np.int64)

    for move in board.legal_moves:
        uci = move.uci()
        if uci in move_vocab:
            mask[move_vocab[uci]] = 1

    return mask

