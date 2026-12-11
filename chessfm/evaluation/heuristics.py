from __future__ import annotations

import chess


PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


def material_score(board: chess.Board, root_color: chess.Color) -> float:
    """Material balance from root_color's perspective."""
    score = 0.0

    for piece_type, value in PIECE_VALUES.items():
        own = len(board.pieces(piece_type, root_color))
        opp = len(board.pieces(piece_type, not root_color))
        score += value * (own - opp)

    return score


def terminal_score(board: chess.Board, root_color: chess.Color) -> float:
    """Large terminal score from root_color's perspective."""
    if not board.is_game_over(claim_draw=True):
        return 0.0

    outcome = board.outcome(claim_draw=True)
    if outcome is None or outcome.winner is None:
        return 0.0

    return 1000.0 if outcome.winner == root_color else -1000.0


def mobility_score(board: chess.Board, root_color: chess.Color) -> float:
    """Simple legal-move-count proxy from root_color's perspective."""
    if board.is_game_over(claim_draw=True):
        return 0.0

    probe = board.copy(stack=False)
    probe.turn = root_color
    own = probe.legal_moves.count()
    probe.turn = not root_color
    opp = probe.legal_moves.count()

    return 0.05 * (own - opp)


def simple_board_score(
    board: chess.Board,
    root_color: chess.Color,
    *,
    material_weight: float = 1.0,
    mobility_weight: float = 1.0,
) -> float:
    """Default final-board scorer for continuation reranking."""
    if board.is_game_over(claim_draw=True):
        return terminal_score(board, root_color)
    return (
        terminal_score(board, root_color)
        + material_weight * material_score(board, root_color)
        + mobility_weight * mobility_score(board, root_color)
    )
