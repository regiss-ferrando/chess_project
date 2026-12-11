"""CPU-sized experiments using board-conditioned move continuations."""

import csv
from pathlib import Path

import chess
import torch

from chessfm.data import BoardContinuationDataset, collate_continuation_examples
from chessfm.models.continuation import BoardContinuationTransformer
from chessfm.models.checkpointing import load_model_checkpoint, save_checkpoint
from chessfm.tokenization import build_move_vocab
from chessfm.training.continuation import continuation_training_step, evaluate_continuations

ASSETS = Path(__file__).parent
REFERENCE = ASSETS / 'reference.pt'


def windows(split, horizon=3):
    """Replay whole opening lines, then take fixed, non-overlapping windows."""
    if horizon < 1:
        raise ValueError('horizon must be positive')
    rows = []
    with (ASSETS / 'openings.tsv').open() as f:
        for line in csv.DictReader(f, delimiter='\t'):
            if line['split'] != split:
                continue
            board = chess.Board()
            moves = line['moves_san'].split()
            for start in range(0, len(moves), horizon):
                fen = board.fen()
                continuation = [board.push_san(m).uci() for m in moves[start:start+horizon]]
                rows.append(dict(game_id=line['line'], fen=fen, continuation_uci=continuation))
    if not rows:
        raise ValueError(f'No opening lines in split {split!r}')
    return rows


def dataset(split):
    return BoardContinuationDataset([], build_move_vocab(), fixed_windows=windows(split))


def fresh_model(seed=17):
    torch.manual_seed(seed)
    return BoardContinuationTransformer(d_model=16, num_heads=2, d_ff=32,
                                       num_layers=1, dropout=0., max_sequence_length=80)


def load_reference(path=REFERENCE):
    return load_model_checkpoint(path)


def train_reference(path, steps=48, seed=17):
    if steps < 1:
        raise ValueError('training requires at least one optimizer step')
    model = fresh_model(seed)
    data = dataset('train')
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        indices = torch.randperm(len(data), generator=rng)[:2].tolist()
        batch = collate_continuation_examples([data[i] for i in indices])
        continuation_training_step(model, batch, optimizer)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(model, path, metadata=dict(steps=steps, seed=seed))
    return model.eval()


def evaluate(model, split='validation'):
    """Mean loss and accuracy per target move, including short final windows."""
    data = dataset(split)
    return evaluate_continuations(model, (collate_continuation_examples([data[i]]) for i in range(len(data))))
