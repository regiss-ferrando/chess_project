"""Validation shared by vocabulary, data and inference boundaries."""

from collections.abc import Mapping
from numbers import Integral

import chess


def nonnegative_int(value, name, *, positive=False):
    minimum = 1 if positive else 0
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}.')
    return int(value)


def validate_move_vocab(move_vocab: Mapping[str, int]) -> None:
    """Require unique, dense output IDs. Partial move vocabularies are allowed."""
    if not move_vocab:
        raise ValueError('Move vocabulary must not be empty.')
    ids = list(move_vocab.values())
    if any(isinstance(i, bool) or not isinstance(i, Integral) for i in ids):
        raise ValueError('Move IDs must be integers.')
    if set(ids) != set(range(len(ids))):
        raise ValueError('Move IDs must be unique and contiguous from zero.')
    for uci in move_vocab:
        chess.Move.from_uci(uci)
