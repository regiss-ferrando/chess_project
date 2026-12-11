
from __future__ import annotations

import chess
import chess.svg
import numpy as np
from IPython.display import display

from chessfm.visualization.boards import show_board
from chessfm.visualization.grids import plot_square_grid


def show_legal_destinations(board, from_square_name, size=420):
    """Highlight all legal destination squares for a given source square."""
    from_square = chess.parse_square(from_square_name)

    destinations = {
        move.to_square
        for move in board.legal_moves
        if move.from_square == from_square
    }

    arrows = [
        chess.svg.Arrow(from_square, to_square)
        for to_square in destinations
    ]

    show_board(
        board,
        size=size,
        arrows=arrows,
        squares=destinations | {from_square},
    )


def legal_origin_counts(board):
    """Count how many legal moves originate from each square."""
    counts = np.zeros(64, dtype=int)

    for move in board.legal_moves:
        counts[move.from_square] += 1

    return counts


def legal_destination_counts(board):
    """Count how many legal moves land on each square."""
    counts = np.zeros(64, dtype=int)

    for move in board.legal_moves:
        counts[move.to_square] += 1

    return counts


def plot_square_counts(counts, title, *, ax=None, show=True):
    """Plot an 8x8 heatmap from a 64-vector of square counts."""
    return plot_square_grid(counts, title, ax=ax, show=show, annotate_zeros=False)


def show_topk_moves(board, topk_df, size=420):
    """Display legal arrows and annotate legality, including malformed UCI rows."""
    if 'move' not in topk_df:
        raise ValueError('Prediction table requires a move column of UCI strings.')
    table = topk_df.copy()
    arrows = []
    legal = []
    for _, row in topk_df.iterrows():
        try:
            move = chess.Move.from_uci(row['move'])
            allowed = move in board.legal_moves
        except (ValueError, TypeError):
            allowed = False
        legal.append(allowed)
        if allowed:
            arrows.append(chess.svg.Arrow(move.from_square, move.to_square))
    table['legal'] = legal
    show_board(board, size=size, arrows=arrows)
    display(table)
