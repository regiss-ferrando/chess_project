
from __future__ import annotations

import chess
import chess.svg
from IPython.display import SVG, display


def render_board(board, size=420, lastmove=None, arrows=None, squares=None):
    """Return SVG text without displaying or changing the board."""
    return chess.svg.board(
        board=board,
        size=size,
        lastmove=lastmove,
        arrows=arrows or [],
        squares=squares,
    )

def show_board(board, size=420, lastmove=None, arrows=None, squares=None):
    """Notebook convenience: display the SVG returned by render_board."""
    display(SVG(render_board(board, size, lastmove, arrows, squares)))


def show_target_move(example, size=420):
    """Display a board and highlight the target move of a dataset example."""
    board = chess.Board(example["fen"])
    move = chess.Move.from_uci(example["move_uci"])
    arrow = chess.svg.Arrow(move.from_square, move.to_square)

    print("Target move:", example["move_uci"])
    show_board(board, size=size, lastmove=move, arrows=[arrow])
