"""Arena metrics separate competitor identity, color and termination."""

from dataclasses import asdict, dataclass


@dataclass
class ArenaStats:
    games: int = 0
    completed_games: int = 0
    agent_a_wins: int = 0
    agent_b_wins: int = 0
    white_wins: int = 0
    black_wins: int = 0
    draws: int = 0
    truncated_games: int = 0
    illegal_moves: int = 0
    agent_errors: int = 0
    mean_game_length_plies: float = 0.0

    def to_dict(self):
        return asdict(self)
