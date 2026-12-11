"""Portable model checkpoints with explicit representation compatibility."""

import hashlib
import json
from pathlib import Path

import torch

from chessfm.tokenization import build_move_vocab
from chessfm.tokenization.sequence import continuation_token_vocab_size
from chessfm.tokenization.validation import validate_move_vocab

CHECKPOINT_VERSION = 1
TOKENIZATION_VERSION = 'board65-bos-v1'


def vocabulary_fingerprint(move_vocab):
    validate_move_vocab(move_vocab)
    ordered = sorted(move_vocab, key=move_vocab.get)
    return hashlib.sha256(json.dumps(ordered, separators=(',', ':')).encode()).hexdigest()


def save_checkpoint(model, path, config=None, metrics=None, *, move_vocab=None, metadata=None):
    """Save architecture, weights and vocabulary identity; no optimizer state."""
    from chessfm.models.continuation import BoardContinuationTransformer
    if not isinstance(model, BoardContinuationTransformer):
        raise TypeError('Checkpoint support requires a BoardContinuationTransformer.')
    vocab = build_move_vocab() if move_vocab is None else move_vocab
    configuration = model.config_dict() if config is None else dict(config)
    output_size = configuration.get('move_vocab_size')
    if output_size != len(vocab):
        raise ValueError('Model output size must match the checkpoint move vocabulary.')
    payload = dict(format_version=CHECKPOINT_VERSION, model_kind='continuation',
                   tokenization_version=TOKENIZATION_VERSION,
                   move_vocab_sha256=vocabulary_fingerprint(vocab),
                   model_config=configuration, model_state_dict=model.state_dict(),
                   metrics=metrics or {}, metadata=metadata or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return path


def load_model_checkpoint(path, *, device='cpu', move_vocab=None):
    """Load a versioned continuation checkpoint in eval mode."""
    from chessfm.models.continuation import BoardContinuationTransformer

    payload = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(payload, dict) or not {'model_config', 'model_state_dict'} <= payload.keys():
        raise ValueError('Checkpoint must contain model_config and model_state_dict; bare weights are insufficient.')
    config = payload['model_config']
    vocab = build_move_vocab() if move_vocab is None else move_vocab
    fingerprint = vocabulary_fingerprint(vocab)
    if payload.get('format_version') != CHECKPOINT_VERSION or payload.get('tokenization_version') != TOKENIZATION_VERSION:
        raise ValueError('Checkpoint requires the current format and representation version.')
    if payload.get('move_vocab_sha256') != fingerprint:
        raise ValueError('Checkpoint move vocabulary does not match the supplied vocabulary.')
    if payload.get('model_kind') != 'continuation':
        raise ValueError('Checkpoint must contain a continuation model.')
    if config.get('move_vocab_size') != len(vocab) or config.get('input_vocab_size') != continuation_token_vocab_size(len(vocab)):
        raise ValueError('Checkpoint uses an incompatible token vocabulary.')
    model = BoardContinuationTransformer(**config).to(device)
    model.load_state_dict(payload['model_state_dict'])
    return model.eval()
