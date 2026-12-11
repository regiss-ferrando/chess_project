
"""Tokenization utilities for board states, moves, and legal action masks."""

from chessfm.tokenization.board_tokenizer import (
    BLACK_TO_MOVE_TOKEN,
    BOARD_SEQUENCE_LENGTH,
    NUM_BOARD_TOKENS,
    PIECE_TO_TOKEN,
    TOKEN_TO_PIECE,
    WHITE_TO_MOVE_TOKEN,
    encode_board,
)
from chessfm.tokenization.legal_mask import legal_move_mask
from chessfm.tokenization.sequence import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    MOVE_TOKEN_OFFSET,
    PAD_TOKEN_ID,
    continuation_token_vocab_size,
    is_move_token_id,
    move_id_to_input_token_id,
    input_token_id_to_move_id,
)
from chessfm.tokenization.move_vocab import (
    build_move_vocab,
    id_to_move,
    invert_move_vocab,
    move_to_id,
    summarize_move_vocab,
)

__all__ = [
    "move_id_to_input_token_id", "input_token_id_to_move_id",
    "is_move_token_id",
    "continuation_token_vocab_size",
    "PAD_TOKEN_ID",
    "MOVE_TOKEN_OFFSET",
    "EOS_TOKEN_ID",
    "BOS_TOKEN_ID",
    "BLACK_TO_MOVE_TOKEN",
    "BOARD_SEQUENCE_LENGTH",
    "NUM_BOARD_TOKENS",
    "PIECE_TO_TOKEN",
    "TOKEN_TO_PIECE",
    "WHITE_TO_MOVE_TOKEN",
    "build_move_vocab",
    "encode_board",
    "id_to_move",
    "invert_move_vocab",
    "legal_move_mask",
    "move_to_id",
    "summarize_move_vocab",
]
