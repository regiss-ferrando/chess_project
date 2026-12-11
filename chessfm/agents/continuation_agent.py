from __future__ import annotations

import chess
import torch
import math

from chessfm.agents.base import Agent, require_playable
from chessfm.tokenization.validation import nonnegative_int
from chessfm.evaluation.heuristics import simple_board_score
from chessfm.inference.continuation import sample_continuations
from chessfm.models.checkpointing import load_model_checkpoint
from chessfm.tokenization import build_move_vocab, invert_move_vocab


class ContinuationSamplingAgent(Agent):
    """Sample and rerank continuations. Takes ownership of model device/eval mode.

    seed/generator controls a stateful stream. Sampling log-probability weights
    refer to the filtered sampling distribution, not unfiltered confidence.
    """

    name = "continuation"

    def __init__(
        self,
        checkpoint_path=None,
        *,
        model=None,
        device: str = "auto",
        num_continuations: int = 16,
        horizon: int = 8,
        temperature: float = 1.0,
        top_k: int | None = 8,
        top_p: float | None = None,
        sampling_logprob_weight: float = 0.0,
        material_weight: float = 1.0,
        mobility_weight: float = 1.0,
        seed: int | None = None,
        generator=None,
    ):
        if model is not None and checkpoint_path is not None:
            raise ValueError('Supply model or checkpoint_path, not both.')
        nonnegative_int(num_continuations, 'num_continuations', positive=True)
        nonnegative_int(horizon, 'horizon', positive=True)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive.')
        if top_k is not None:
            nonnegative_int(top_k, 'top_k', positive=True)
        if top_p is not None and (not math.isfinite(top_p) or not 0 < top_p <= 1):
            raise ValueError('top_p must be in (0, 1].')
        if any(not math.isfinite(weight) for weight in (sampling_logprob_weight, material_weight, mobility_weight)):
            raise ValueError('Score weights must be finite.')
        if generator is not None and seed is not None:
            raise ValueError('Supply seed or generator, not both.')
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = torch.device(device)
        self.move_vocab = build_move_vocab()
        self.id_to_uci = invert_move_vocab(self.move_vocab)

        if model is None:
            if checkpoint_path is None:
                raise ValueError("Provide either a model or checkpoint_path.")

            model = load_model_checkpoint(checkpoint_path, device=self.device)

        self.model = model.to(self.device)
        self.model.eval()
        if getattr(model, 'move_vocab_size', len(self.move_vocab)) != len(self.move_vocab):
            raise ValueError('Model output vocabulary is incompatible with the agent.')
        if getattr(model, 'max_sequence_length', 66) < 66:
            raise ValueError('Model context must fit 65 root tokens and BOS.')
        self.generator = generator
        if seed is not None:
            self.generator = torch.Generator(device=self.device).manual_seed(seed)

        self.num_continuations = num_continuations
        self.horizon = horizon
        self.temperature = temperature
        self.top_k = top_k
        self.top_p = top_p
        self.sampling_logprob_weight = sampling_logprob_weight
        self.material_weight = material_weight
        self.mobility_weight = mobility_weight

    @torch.no_grad()
    def select_move(self, board: chess.Board) -> chess.Move:
        require_playable(board)

        root_color = board.turn

        continuations = sample_continuations(
            self.model,
            board,
            self.move_vocab,
            self.id_to_uci,
            num_continuations=self.num_continuations,
            horizon=self.horizon,
            device=self.device,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
            generator=self.generator,
        )

        if not continuations or any(not line.moves for line in continuations):
            raise ValueError('The generation budget produced no playable continuation.')

        best = None
        best_score = float("-inf")

        for continuation in continuations:
            if not continuation.moves:
                continue

            board_score = simple_board_score(
                continuation.final_board,
                root_color,
                material_weight=self.material_weight,
                mobility_weight=self.mobility_weight,
            )
            score = board_score + self.sampling_logprob_weight * continuation.sampling_logprob_sum
            continuation.rerank_score = score

            if score > best_score:
                best = continuation
                best_score = score

        if best is None:
            raise ValueError('No candidate had a usable reranking score.')

        move = best.moves[0]
        if move not in board.legal_moves:
            raise ValueError('Selected continuation does not start with a legal move.')

        return move
