from __future__ import annotations

import random

import chess
import torch
from torch.utils.data import Dataset, get_worker_info

from chessfm.data.game_records import board_after_prefix
from chessfm.tokenization import encode_board, legal_move_mask
from chessfm.tokenization.validation import nonnegative_int, validate_move_vocab
from chessfm.data.schemas import ContinuationBatch, ContinuationExample
from chessfm.tokenization.sequence import (
    BOS_TOKEN_ID,
    PAD_TOKEN_ID,
    move_id_to_input_token_id,
)


IGNORE_INDEX = -100


def build_continuation_training_example(
    fen: str,
    continuation_uci: list[str],
    move_vocab: dict[str, int],
) -> ContinuationExample:
    """Build one board-conditioned continuation training example."""
    if not continuation_uci:
        raise ValueError("continuation_uci must contain at least one move.")
    validate_move_vocab(move_vocab)
    missing = set(continuation_uci) - move_vocab.keys()
    if missing:
        raise ValueError(f'Continuation moves absent from vocabulary: {sorted(missing)}')

    board = chess.Board(fen)
    board_tokens = encode_board(board)

    move_ids = [move_vocab[uci] for uci in continuation_uci]
    prefix_move_ids = move_ids[:-1]

    input_ids = (
        list(board_tokens)
        + [BOS_TOKEN_ID]
        + [move_id_to_input_token_id(move_id) for move_id in prefix_move_ids]
    )

    target_ids = [IGNORE_INDEX] * len(input_ids)
    legal_masks: list[list[int]] = [[0] * len(move_vocab) for _ in input_ids]

    first_target_position = len(board_tokens)

    rollout_board = chess.Board(fen)
    for offset, uci in enumerate(continuation_uci):
        position = first_target_position + offset
        move = chess.Move.from_uci(uci)

        if move not in rollout_board.legal_moves:
            raise ValueError(f"Illegal continuation move {uci!r} from {rollout_board.fen()}")

        target_ids[position] = move_vocab[uci]
        legal_masks[position] = legal_move_mask(rollout_board, move_vocab).astype("int64").tolist()
        rollout_board.push(move)

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "legal_masks": legal_masks,
        "loss_mask": [target != IGNORE_INDEX for target in target_ids],
        "fen": fen,
        "continuation_uci": list(continuation_uci),
    }


class BoardContinuationDataset(Dataset):
    """Runtime-random board-conditioned continuation windows from compact game records.

    Training rows are compact games. Each __getitem__ samples a start ply at runtime.
    Validation/test can pass fixed windows for deterministic metrics.
    """

    def __init__(
        self,
        game_records: list[dict],
        move_vocab: dict[str, int],
        *,
        horizon: int = 8,
        samples_per_epoch: int | None = None,
        fixed_windows: list[dict] | None = None,
        seed: int | None = None,
    ):
        self.game_records = [record for record in game_records if record.get("moves_uci")]
        validate_move_vocab(move_vocab)
        nonnegative_int(horizon, 'horizon', positive=True)
        if samples_per_epoch is not None:
            nonnegative_int(samples_per_epoch, 'samples_per_epoch', positive=True)
        self.move_vocab = move_vocab
        self.horizon = horizon
        self.samples_per_epoch = max(1, len(self.game_records)) if samples_per_epoch is None else samples_per_epoch
        self.fixed_windows = fixed_windows
        self.rng = random.Random(seed)
        self._worker_seed = None

        if fixed_windows is None and not self.game_records:
            raise ValueError("BoardContinuationDataset requires at least one non-empty game record.")

    def __len__(self):
        if self.fixed_windows is not None:
            return len(self.fixed_windows)
        return self.samples_per_epoch

    def _random_window(self) -> tuple[str, list[str], str]:
        worker = get_worker_info()
        if worker is not None and worker.seed != self._worker_seed:
            self.rng.seed(worker.seed)
            self._worker_seed = worker.seed
        record = self.rng.choice(self.game_records)
        moves = list(record["moves_uci"])
        start_ply = self.rng.randrange(0, len(moves))
        board = board_after_prefix(moves, start_ply)
        continuation = moves[start_ply:start_ply + self.horizon]
        return board.fen(), continuation, str(record.get("game_id", ""))

    def _fixed_window(self, idx: int) -> tuple[str, list[str], str]:
        window = self.fixed_windows[idx]
        return (
            str(window["fen"]),
            list(window["continuation_uci"]),
            str(window.get("game_id", "")),
        )

    def __getitem__(self, idx):
        if self.fixed_windows is None:
            fen, continuation, game_id = self._random_window()
        else:
            fen, continuation, game_id = self._fixed_window(idx)

        example = build_continuation_training_example(
            fen=fen,
            continuation_uci=continuation,
            move_vocab=self.move_vocab,
        )
        example["game_id"] = game_id
        return example


def collate_continuation_examples(examples: list[ContinuationExample]) -> ContinuationBatch:
    """Pad board-conditioned continuation examples into a batch."""
    if not examples:
        raise ValueError("Cannot collate an empty batch.")

    batch_size = len(examples)
    max_length = max(len(example["input_ids"]) for example in examples)
    if not examples[0]['legal_masks']:
        raise ValueError('Examples must include per-slot legal masks.')
    move_vocab_size = len(examples[0]["legal_masks"][0])
    for example in examples:
        length = len(example['input_ids'])
        if length < 66 or any(len(example[key]) != length for key in ('target_ids', 'legal_masks', 'loss_mask')):
            raise ValueError('Example fields must have matching lengths and include a root plus BOS.')
        if any(len(mask) != move_vocab_size for mask in example['legal_masks']):
            raise ValueError('Legal masks must share a vocabulary dimension.')
        if example['loss_mask'] != [target != IGNORE_INDEX for target in example['target_ids']]:
            raise ValueError('loss_mask must match the scored target positions.')

    input_ids = torch.full((batch_size, max_length), PAD_TOKEN_ID, dtype=torch.long)
    target_ids = torch.full((batch_size, max_length), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)
    legal_masks = torch.zeros((batch_size, max_length, move_vocab_size), dtype=torch.bool)
    loss_mask = torch.zeros((batch_size, max_length), dtype=torch.bool)

    for row, example in enumerate(examples):
        length = len(example["input_ids"])

        input_ids[row, :length] = torch.as_tensor(example["input_ids"], dtype=torch.long)
        target_ids[row, :length] = torch.as_tensor(example["target_ids"], dtype=torch.long)
        attention_mask[row, :length] = True
        legal_masks[row, :length] = torch.as_tensor(example["legal_masks"], dtype=torch.bool)
        loss_mask[row, :length] = torch.as_tensor(example["loss_mask"], dtype=torch.bool)

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "attention_mask": attention_mask,
        "legal_masks": legal_masks,
        "loss_mask": loss_mask,
        "fen": [example["fen"] for example in examples],
        "continuation_uci": [example["continuation_uci"] for example in examples],
        "game_id": [example.get("game_id", "") for example in examples],
    }
