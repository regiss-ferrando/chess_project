from __future__ import annotations

import torch
import torch.nn.functional as F
from chessfm.models.distributions import mask_legal_logits
from chessfm.models.runtime import evaluating_model


def legal_masked_sequence_loss(
    logits,
    target_ids,
    legal_masks,
    *,
    ignore_index: int = -100,
):
    """Cross-entropy over legal moves only, applied at continuation positions.

    logits: [batch, seq, move_vocab]
    target_ids: [batch, seq], with ignore_index outside prediction positions
    legal_masks: [batch, seq, move_vocab], true for legal moves at each target position
    """
    valid = target_ids != ignore_index

    if not torch.any(valid):
        raise ValueError("No valid target positions for legal_masked_sequence_loss.")

    masked_logits = mask_legal_logits(logits[valid], legal_masks[valid])
    targets = target_ids[valid]
    if (targets < 0).any() or (targets >= logits.shape[-1]).any() or not legal_masks[valid].gather(1, targets.unsqueeze(1)).bool().all():
        raise ValueError('Every scored target must be an in-vocabulary legal move.')

    return F.cross_entropy(
        masked_logits,
        targets,
    )


@torch.no_grad()
def legal_sequence_accuracy(
    logits,
    target_ids,
    legal_masks,
    *,
    top_k: int = 1,
    ignore_index: int = -100,
) -> float:
    """Top-k accuracy after legal masking."""
    valid = target_ids != ignore_index

    if not torch.any(valid):
        return 0.0

    if top_k < 1:
        raise ValueError('top_k must be positive.')
    masked_logits = mask_legal_logits(logits[valid], legal_masks[valid])
    top = torch.topk(masked_logits, k=min(top_k, logits.shape[-1]), dim=-1).indices
    targets = target_ids[valid].unsqueeze(-1)

    return torch.any(top == targets, dim=-1).float().mean().item()


def continuation_training_step(model, batch, optimizer=None, device=None):
    """Run one forward/loss step. If optimizer is provided, also updates model."""
    if device is None:
        device = next(model.parameters()).device

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    target_ids = batch["target_ids"].to(device)
    legal_masks = batch["legal_masks"].to(device)

    logits = model(input_ids, attention_mask=attention_mask)
    loss = legal_masked_sequence_loss(logits, target_ids, legal_masks)

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    top1 = legal_sequence_accuracy(logits, target_ids, legal_masks, top_k=1)
    top5 = legal_sequence_accuracy(logits, target_ids, legal_masks, top_k=5)
    return {
        "loss": loss,
        "legal_top1_accuracy": top1,
        "legal_top5_accuracy": top5,
    }


@evaluating_model
def evaluate_continuations(model, batches, device=None):
    """Target-weighted evaluation of collated batches; preserve model mode."""
    totals = dict(loss=0., legal_top1_accuracy=0., legal_top5_accuracy=0.)
    count = 0
    for batch in batches:
        n = int(batch['loss_mask'].sum())
        result = continuation_training_step(model, batch, device=device)
        for key in totals:
            totals[key] += n * float(result[key])
        count += n
    if not count:
        raise ValueError('Evaluation requires at least one scored target.')
    result = dict(targets=count, **{key: value / count for key, value in totals.items()})
    return result
