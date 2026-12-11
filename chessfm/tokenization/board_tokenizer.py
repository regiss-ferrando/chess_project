from __future__ import annotations

import chess


PIECE_TO_TOKEN = {
    None: 0,
    "P": 1,
    "N": 2,
    "B": 3,
    "R": 4,
    "Q": 5,
    "K": 6,
    "p": 7,
    "n": 8,
    "b": 9,
    "r": 10,
    "q": 11,
    "k": 12,
}

TOKEN_TO_PIECE = {v: k for k, v in PIECE_TO_TOKEN.items()}

WHITE_TO_MOVE_TOKEN = 13
BLACK_TO_MOVE_TOKEN = 14
NUM_BOARD_TOKENS = 15
BOARD_SEQUENCE_LENGTH = 65


def encode_board(board):
    """Encode a rules board as 64 occupant IDs followed by side to move."""
    tokens = []

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        symbol = piece.symbol() if piece is not None else None
        tokens.append(PIECE_TO_TOKEN[symbol])

    tokens.append(WHITE_TO_MOVE_TOKEN if board.turn == chess.WHITE else BLACK_TO_MOVE_TOKEN)
    return tokens

