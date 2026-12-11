from __future__ import annotations

import torch
from torch import nn

from chessfm.tokenization import BOARD_SEQUENCE_LENGTH, build_move_vocab
from chessfm.tokenization.sequence import continuation_token_vocab_size
from chessfm.tokenization.validation import nonnegative_int


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention for decoder-only sequence modeling."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x, attention_mask=None, return_attention: bool = False):
        sequence_length = x.shape[1]
        causal_mask = torch.triu(
            torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=x.device),
            diagonal=1,
        )

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()

        output, weights = self.attention(
            x,
            x,
            x,
            attn_mask=causal_mask,
            key_padding_mask=key_padding_mask,
            need_weights=return_attention,
            average_attn_weights=False,
        )

        if return_attention:
            return output, weights

        return output


class DecoderBlock(nn.Module):
    """Pre-norm decoder block."""

    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attention = CausalSelfAttention(d_model=d_model, num_heads=num_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x, attention_mask=None, return_attention: bool = False):
        if return_attention:
            attention_output, attention_weights = self.attention(
                self.ln1(x),
                attention_mask=attention_mask,
                return_attention=True,
            )
            x = x + attention_output
            x = x + self.feed_forward(self.ln2(x))
            return x, attention_weights

        x = x + self.attention(self.ln1(x), attention_mask=attention_mask)
        x = x + self.feed_forward(self.ln2(x))
        return x


class BoardContinuationTransformer(nn.Module):
    """Decoder-only transformer for board-conditioned move continuations.

    Input tokens are [board tokens][BOS][move-prefix tokens].
    The output head predicts UCI move ids at every position; training loss is
    applied only at continuation positions.
    """

    def __init__(
        self,
        move_vocab_size: int | None = None,
        input_vocab_size: int | None = None,
        max_sequence_length: int = BOARD_SEQUENCE_LENGTH + 1 + 32,
        d_model: int = 128,
        num_heads: int = 4,
        d_ff: int = 512,
        num_layers: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()

        if move_vocab_size is None:
            move_vocab_size = len(build_move_vocab())

        if input_vocab_size is None:
            input_vocab_size = continuation_token_vocab_size(move_vocab_size)

        for name, value in [('move_vocab_size', move_vocab_size), ('input_vocab_size', input_vocab_size),
                            ('max_sequence_length', max_sequence_length), ('num_layers', num_layers),
                            ('d_model', d_model), ('num_heads', num_heads), ('d_ff', d_ff)]:
            nonnegative_int(value, name, positive=True)
        if input_vocab_size != continuation_token_vocab_size(move_vocab_size):
            raise ValueError('Input vocabulary must include board, special and all move tokens.')
        if max_sequence_length < BOARD_SEQUENCE_LENGTH + 1:
            raise ValueError('Context must fit the board prefix and BOS.')

        self.move_vocab_size = int(move_vocab_size)
        self.input_vocab_size = int(input_vocab_size)
        self.max_sequence_length = int(max_sequence_length)
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.d_ff = int(d_ff)
        self.num_layers = int(num_layers)
        self.dropout_p = float(dropout)

        self.token_embedding = nn.Embedding(self.input_vocab_size, self.d_model)
        self.position_embedding = nn.Embedding(self.max_sequence_length, self.d_model)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [
                DecoderBlock(
                    d_model=self.d_model,
                    num_heads=self.num_heads,
                    d_ff=self.d_ff,
                    dropout=self.dropout_p,
                )
                for _ in range(self.num_layers)
            ]
        )

        self.final_ln = nn.LayerNorm(self.d_model)
        self.move_head = nn.Linear(self.d_model, self.move_vocab_size)

    def forward(self, input_ids, attention_mask=None, return_attention: bool = False):
        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.max_sequence_length:
            raise ValueError(
                f"Sequence length {sequence_length} exceeds max_sequence_length={self.max_sequence_length}."
            )

        positions = torch.arange(sequence_length, device=input_ids.device)
        positions = positions.unsqueeze(0).expand(batch_size, sequence_length)

        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        x = self.dropout(x)

        attentions = []
        for block in self.blocks:
            if return_attention:
                x, attention = block(x, attention_mask=attention_mask, return_attention=True)
                attentions.append(attention)
            else:
                x = block(x, attention_mask=attention_mask)

        x = self.final_ln(x)
        logits = self.move_head(x)

        if return_attention:
            return logits, torch.stack(attentions, dim=1)

        return logits

    def config_dict(self):
        return {
            "move_vocab_size": self.move_vocab_size,
            "input_vocab_size": self.input_vocab_size,
            "max_sequence_length": self.max_sequence_length,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "d_ff": self.d_ff,
            "num_layers": self.num_layers,
            "dropout": self.dropout_p,
        }
