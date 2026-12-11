from __future__ import annotations

from dataclasses import dataclass
import math

import chess
import torch

from chessfm.tokenization import encode_board, legal_move_mask
from chessfm.tokenization.sequence import BOS_TOKEN_ID, move_id_to_input_token_id
from chessfm.tokenization.validation import nonnegative_int, validate_move_vocab
from chessfm.models.distributions import mask_legal_logits
from chessfm.models.runtime import evaluating_model


@dataclass
class Continuation:
    moves: list[chess.Move]
    moves_uci: list[str]
    move_ids: list[int]
    sampling_logprob_sum: float
    final_board: chess.Board
    rerank_score: float | None = None

def _filtered_log_probs(
    logits,
    legal_mask,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
):
    logits = mask_legal_logits(logits, legal_mask)

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive.")

    logits = logits / temperature
    if top_k is not None:
        nonnegative_int(top_k, 'top_k', positive=True)
    if top_p is not None and (not math.isfinite(top_p) or not 0 < top_p <= 1):
        raise ValueError('top_p must be in (0, 1].')

    if top_k is not None:
        k = min(int(top_k), logits.numel())
        threshold = torch.topk(logits, k=k).values[-1]
        logits = logits.masked_fill(logits < threshold, -float('inf'))

    log_probs = torch.log_softmax(logits, dim=-1)

    if top_p is not None and 0 < top_p < 1:
        probs = torch.exp(log_probs)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep_sorted = cumulative - sorted_probs < top_p

        keep = torch.zeros_like(keep_sorted)
        keep[sorted_idx] = keep_sorted
        log_probs = log_probs.masked_fill(~keep, -float('inf'))
        log_probs = log_probs - torch.logsumexp(log_probs, dim=-1)

    return log_probs


def sample_move_id(
    logits,
    legal_mask,
    *,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator=None,
) -> tuple[int, float]:
    """Sample one move id from filtered legal logits."""
    log_probs = _filtered_log_probs(
        logits,
        legal_mask,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )
    probs = torch.exp(log_probs)
    move_id = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
    return move_id, float(log_probs[move_id].item())


@evaluating_model
def generate_legal_continuation(
    model,
    board: chess.Board,
    move_vocab: dict[str, int],
    id_to_uci: dict[int, str],
    *,
    horizon: int = 8,
    device=None,
    temperature: float = 1.0,
    top_k: int | None = 8,
    top_p: float | None = None,
    generator=None,
) -> Continuation:
    """Generate one legal continuation from a fixed root board."""
    nonnegative_int(horizon, 'horizon')
    validate_move_vocab(move_vocab)
    if id_to_uci != {idx: uci for uci, idx in move_vocab.items()}:
        raise ValueError('Forward and reverse move vocabularies disagree.')
    if device is None:
        device = next(model.parameters()).device

    root_board = board.copy()
    rollout_board = board.copy()

    move_ids: list[int] = []
    moves: list[chess.Move] = []
    moves_uci: list[str] = []
    total_logprob = 0.0

    base_input_ids = encode_board(root_board) + [BOS_TOKEN_ID]
    max_sequence_length = getattr(model, "max_sequence_length", None)

    for _ in range(horizon):
        if rollout_board.is_game_over(claim_draw=True):
            break

        if (
            max_sequence_length is not None
            and len(base_input_ids) + len(move_ids) > max_sequence_length
        ):
            break

        input_ids = base_input_ids + [
            move_id_to_input_token_id(move_id) for move_id in move_ids
        ]

        input_tensor = torch.as_tensor([input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_tensor, dtype=torch.bool)

        logits = model(input_tensor, attention_mask=attention_mask)[0, -1]
        legal_np = legal_move_mask(rollout_board, move_vocab)
        legal = torch.as_tensor(legal_np, dtype=torch.bool, device=device)

        move_id, logprob = sample_move_id(
            logits,
            legal,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        move_uci = id_to_uci[move_id]
        move = chess.Move.from_uci(move_uci)

        if move not in rollout_board.legal_moves:
            raise RuntimeError(f"Sampled illegal move despite legal mask: {move_uci}")

        rollout_board.push(move)
        move_ids.append(move_id)
        moves.append(move)
        moves_uci.append(move_uci)
        total_logprob += logprob

    return Continuation(
        moves=moves,
        moves_uci=moves_uci,
        move_ids=move_ids,
        sampling_logprob_sum=total_logprob,
        final_board=rollout_board,
    )


@torch.no_grad()
def sample_continuations(
    model,
    board: chess.Board,
    move_vocab: dict[str, int],
    id_to_uci: dict[int, str],
    *,
    num_continuations: int = 16,
    horizon: int = 8,
    device=None,
    temperature: float = 1.0,
    top_k: int | None = 8,
    top_p: float | None = None,
    generator=None,
) -> list[Continuation]:
    """Generate K independent legal rollout continuations."""
    nonnegative_int(num_continuations, 'num_continuations')
    return [
        generate_legal_continuation(
            model,
            board,
            move_vocab,
            id_to_uci,
            horizon=horizon,
            device=device,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generator=generator,
        )
        for _ in range(num_continuations)
    ]
