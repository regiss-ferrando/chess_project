from __future__ import annotations

from chessfm.tokenization.board_tokenizer import NUM_BOARD_TOKENS
from chessfm.tokenization.validation import nonnegative_int


PAD_TOKEN_ID = NUM_BOARD_TOKENS
BOS_TOKEN_ID = NUM_BOARD_TOKENS + 1
EOS_TOKEN_ID = NUM_BOARD_TOKENS + 2

MOVE_TOKEN_OFFSET = NUM_BOARD_TOKENS + 3


def move_id_to_input_token_id(move_id: int, move_vocab_size: int | None = None) -> int:
    """Map a move-vocabulary id to the unified sequence-token id space."""
    move_id = nonnegative_int(move_id, 'move_id')
    if move_vocab_size is not None and move_id >= move_vocab_size:
        raise ValueError('Move ID is outside the vocabulary.')
    return MOVE_TOKEN_OFFSET + move_id


def input_token_id_to_move_id(token_id: int, move_vocab_size: int | None = None) -> int:
    """Map a unified sequence-token id back to a move-vocabulary id."""
    move_id = nonnegative_int(token_id, 'token_id') - MOVE_TOKEN_OFFSET
    if move_id < 0:
        raise ValueError(f"Token id {token_id} is not a move token.")
    if move_vocab_size is not None and move_id >= move_vocab_size:
        raise ValueError('Move token is outside the vocabulary.')
    return move_id


def continuation_token_vocab_size(move_vocab_size: int) -> int:
    """Return the unified input-token vocabulary size for board + special + move tokens."""
    return MOVE_TOKEN_OFFSET + int(move_vocab_size)


def is_move_token_id(token_id: int, move_vocab_size: int | None = None) -> bool:
    try:
        input_token_id_to_move_id(token_id, move_vocab_size)
    except ValueError:
        return False
    return True
