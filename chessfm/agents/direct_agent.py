"""Direct prediction as an arena/browser agent."""

import torch

from chessfm.agents.base import Agent
from chessfm.models.checkpointing import load_model_checkpoint
from chessfm.tokenization import build_move_vocab


class DirectPredictionAgent(Agent):
    """Choose the model's best legal next move. Owns model device/eval mode."""

    name = 'direct'

    def __init__(self, checkpoint_path=None, *, model=None, device='auto'):
        if (model is None) == (checkpoint_path is None):
            raise ValueError('Supply exactly one of model or checkpoint_path.')
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        if model is None:
            model = load_model_checkpoint(checkpoint_path, device=self.device)
        self.model = model.to(self.device).eval()
        self.move_vocab = build_move_vocab()
        if getattr(model, 'move_vocab_size', len(self.move_vocab)) != len(self.move_vocab):
            raise ValueError('Model output vocabulary is incompatible with the agent.')

    def select_move(self, board):
        # Local import keeps inference independent of agent package initialization.
        from chessfm.inference.prediction import predict_move
        return predict_move(self.model, board, self.move_vocab, device=self.device)
