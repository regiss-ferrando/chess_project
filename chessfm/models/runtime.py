"""Inference mode that does not change a caller-owned model's training flags."""

from functools import wraps

import torch


def evaluating_model(function):
    @wraps(function)
    def wrapped(model, *args, **kwargs):
        modes = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            with torch.no_grad():
                return function(model, *args, **kwargs)
        finally:
            for module, training in modes:
                module.training = training
    return wrapped
