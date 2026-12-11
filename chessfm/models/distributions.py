"""Shared legality filtering; True means an allowed output candidate."""

import torch


def mask_legal_logits(logits, legal_mask):
    legal = torch.as_tensor(legal_mask, dtype=torch.bool, device=logits.device)
    if logits.shape != legal.shape:
        raise ValueError('Logits and legal mask must have identical shapes.')
    if not legal.any(dim=-1).all():
        raise ValueError('No represented legal moves: terminal board or unsupported vocabulary.')
    if not torch.isfinite(logits[legal]).all():
        raise ValueError('Legal candidate logits must be finite.')
    return logits.masked_fill(~legal, -float('inf'))
