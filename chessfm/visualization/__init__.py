
"""Notebook visualization helpers for chess boards, tokens, moves, and attention."""

from chessfm.visualization.attention import (
    attention_to_square_dataframe,
    plot_attention_board,
    plot_attention_matrix,
    query_square_attention,
)
from chessfm.visualization.boards import (
    render_board,
    show_board,
    show_target_move,
)
from chessfm.visualization.moves import (
    legal_destination_counts,
    legal_origin_counts,
    plot_square_counts,
    show_legal_destinations,
    show_topk_moves,
)
from chessfm.visualization.tokens import (
    board_tokens_to_square_dataframe,
    plot_token_grid,
)

__all__ = [
    "render_board", "board_tokens_to_square_dataframe",
    "attention_to_square_dataframe",
    "legal_destination_counts",
    "legal_origin_counts",
    "plot_attention_board",
    "plot_attention_matrix",
    "plot_square_counts",
    "plot_token_grid",
    "query_square_attention",
    "show_board",
    "show_legal_destinations",
    "show_target_move",
    "show_topk_moves",
]
