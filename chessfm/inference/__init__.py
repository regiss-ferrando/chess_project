"""Legal continuation generation and sampling helpers."""

from chessfm.inference.prediction import predict_move, predict_topk

from chessfm.inference.continuation import (
    Continuation,
    generate_legal_continuation,
    sample_continuations,
    sample_move_id,
)


__all__ = [
    "predict_move", "predict_topk",
    "sample_move_id",
    "sample_continuations",
    "generate_legal_continuation",
    "Continuation",
]
