"""Direct next-move predictions from a continuation model's BOS output."""

import chess
import pandas as pd
import torch

from chessfm.agents.base import require_playable
from chessfm.models.distributions import mask_legal_logits
from chessfm.models.runtime import evaluating_model
from chessfm.tokenization import BOS_TOKEN_ID, build_move_vocab, encode_board, legal_move_mask
from chessfm.tokenization.validation import nonnegative_int, validate_move_vocab


@evaluating_model
def predict_topk(model, board, move_vocab=None, *, k=5, device=None):
    """Return move ID, UCI, legal probability and legality for up to k moves.

    Probabilities normalize over all represented legal moves, not the top-k
    subset. Equal scores use ascending move ID. Preserve board and model modes.
    """
    require_playable(board)
    nonnegative_int(k, 'k', positive=True)
    vocab = build_move_vocab() if move_vocab is None else move_vocab
    validate_move_vocab(vocab)
    if device is None:
        device = next(model.parameters()).device
    inputs = torch.tensor([encode_board(board) + [BOS_TOKEN_ID]], device=device)
    logits = model(inputs, attention_mask=torch.ones_like(inputs, dtype=torch.bool))[0, -1]
    legal = torch.as_tensor(legal_move_mask(board, vocab), dtype=torch.bool, device=device)
    masked = mask_legal_logits(logits, legal)
    probabilities = masked.softmax(-1)
    ids = torch.argsort(masked, descending=True, stable=True)[:min(k, int(legal.sum()))].tolist()
    names = {idx: uci for uci, idx in vocab.items()}
    return pd.DataFrame([dict(move_id=idx, move=names[idx], probability=float(probabilities[idx]), legal=True)
                         for idx in ids])


def predict_move(model, board, move_vocab=None, *, device=None) -> chess.Move:
    """Return the highest-probability legal next move; no rollout or sampling."""
    top = predict_topk(model, board, move_vocab, k=1, device=device)
    return chess.Move.from_uci(top.iloc[0]['move'])
