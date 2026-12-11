"""Dictionary contracts; FEN is storage, not the model's token representation."""

from typing import TypedDict

import torch


class _GameRecord(TypedDict):
    game_id: str
    moves_uci: list[str]


class GameRecord(_GameRecord, total=False):
    result: str
    site: str | None
    white_elo: int | None
    black_elo: int | None
    time_control: str | None
    eco: str | None
    termination: str | None
    source: str
    date: str | None
    event: str | None


class _Window(TypedDict):
    fen: str
    continuation_uci: list[str]


class ContinuationWindow(_Window, total=False):
    game_id: str
    start_ply: int
    horizon: int
    puzzle_id: str
    rating: int
    themes: list[str]
    game_url: str


class _Example(_Window):
    input_ids: list[int]
    target_ids: list[int]
    legal_masks: list[list[int]]
    loss_mask: list[bool]


class ContinuationExample(_Example, total=False):
    game_id: str


class ContinuationBatch(TypedDict):
    """Long IDs [B,T]; bool masks [B,T] and legal_masks [B,T,V]."""
    input_ids: torch.Tensor
    target_ids: torch.Tensor
    attention_mask: torch.Tensor
    loss_mask: torch.Tensor
    legal_masks: torch.Tensor
    fen: list[str]
    continuation_uci: list[list[str]]
    game_id: list[str]
