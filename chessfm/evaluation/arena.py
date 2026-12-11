"""Small alternating-color matches with explicit termination accounting."""

from dataclasses import dataclass
import json
from pathlib import Path

import chess

from chessfm.evaluation.metrics import ArenaStats
from chessfm.tokenization.validation import nonnegative_int


@dataclass
class GameResult:
    result: str
    plies: int
    termination: str
    board: chess.Board
    illegal_moves: int = 0
    error: str | None = None

def play_game(white, black, max_plies=200):
    """Play until a rules outcome, forfeit or ply limit; auto-claim draws."""
    nonnegative_int(max_plies, 'max_plies')
    board = chess.Board()
    plies = 0
    while not board.is_game_over(claim_draw=True) and plies < max_plies:
        agent = white if board.turn else black
        forfeit = '0-1' if board.turn else '1-0'
        try:
            move = agent.select_move(board.copy())
        except Exception as exc:
            return GameResult(forfeit, plies, 'agent_error', board, error=f'{type(exc).__name__}: {exc}')
        if not isinstance(move, chess.Move) or move not in board.legal_moves:
            return GameResult(forfeit, plies, 'illegal_move', board, illegal_moves=1)
        board.push(move)
        plies += 1
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return GameResult('*', plies, 'ply_limit', board)
    return GameResult(outcome.result(), plies, outcome.termination.name.lower(), board)


def run_arena(agent_a, agent_b, games=10, *, max_plies=200, out=None):
    """Alternate colors between two competitors and aggregate outcomes."""
    nonnegative_int(games, 'games')
    stats = ArenaStats(games=games)
    lengths = []
    for i in range(games):
        a_is_white = i % 2 == 0
        w, b = (agent_a, agent_b) if a_is_white else (agent_b, agent_a)
        game = play_game(w, b, max_plies=max_plies)
        lengths.append(game.plies)
        stats.illegal_moves += game.illegal_moves
        stats.agent_errors += game.termination == 'agent_error'
        if game.result == '*':
            stats.truncated_games += 1
            continue
        stats.completed_games += 1
        if game.result == '1/2-1/2':
            stats.draws += 1
            continue
        white_won = game.result == '1-0'
        stats.white_wins += white_won
        stats.black_wins += not white_won
        if white_won == a_is_white:
            stats.agent_a_wins += 1
        else:
            stats.agent_b_wins += 1
    stats.mean_game_length_plies = sum(lengths) / max(1, len(lengths))
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(stats.to_dict(), indent=2), encoding='utf-8')
    return stats
