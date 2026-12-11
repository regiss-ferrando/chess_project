from __future__ import annotations

import json
import random
import math
from pathlib import Path
from typing import Iterable

import chess
import chess.pgn
from chessfm.tokenization.validation import nonnegative_int


def game_record_from_pgn_game(game, game_id: str | int) -> dict | None:
    """Convert an error-free, standard-start PGN; unsupported games return None."""
    if game is None or game.errors:
        return None
    board = game.board()
    if type(board) is not chess.Board or board.chess960 or board.fen() != chess.STARTING_FEN:
        return None
    moves_uci: list[str] = []

    try:
        for move in game.mainline_moves():
            if move not in board.legal_moves:
                return None
            moves_uci.append(move.uci())
            board.push(move)
    except (ValueError, TypeError):
        return None

    if not moves_uci:
        return None

    headers = game.headers

    def optional_int(key: str):
        value = headers.get(key)
        if value in {None, "", "?"}:
            return None
        try:
            return int(value)
        except ValueError:
            return None

    return {
        "game_id": str(game_id),
        "site": headers.get("Site"),
        "moves_uci": moves_uci,
        "result": headers.get("Result", "*"),
        "white_elo": optional_int("WhiteElo"),
        "black_elo": optional_int("BlackElo"),
        "time_control": headers.get("TimeControl"),
        "eco": headers.get("ECO"),
        "termination": headers.get("Termination"),
        "source": "pgn",
    }


def game_records_from_pgn_file(
    path: str | Path,
    *,
    max_games: int | None = None,
    min_plies: int = 1,
    max_plies: int | None = None,
    min_elo: int | None = None,
) -> list[dict]:
    """Read compact records; max_games limits scanned games, before filtering."""
    path = Path(path)
    records: list[dict] = []
    for name, value in [('max_games', max_games), ('max_plies', max_plies), ('min_plies', min_plies)]:
        if value is not None:
            nonnegative_int(value, name)

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        game_index = 0

        while True:
            if max_games is not None and game_index >= max_games:
                break

            game = chess.pgn.read_game(handle)
            if game is None:
                break

            record = game_record_from_pgn_game(game, f'{path.name}:{game_index}')
            game_index += 1

            if record is None:
                continue

            if max_plies is not None:
                record["moves_uci"] = record["moves_uci"][:max_plies]

            if len(record["moves_uci"]) < min_plies:
                continue

            if min_elo is not None:
                elos = [
                    elo for elo in [record.get("white_elo"), record.get("black_elo")]
                    if elo is not None
                ]
                if not elos or min(elos) < min_elo:
                    continue

            records.append(record)

    return records


def write_jsonl(records: Iterable[dict], path: str | Path) -> None:
    """Write records as UTF-8 JSONL."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    """Read records from UTF-8 JSONL."""
    path = Path(path)
    records: list[dict] = []

    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f'Expected a JSON object in {path}, got {type(record).__name__}.')
                records.append(record)

    return records


def split_game_records(
    records: list[dict],
    *,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
    group_by_game_id: bool = True,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split games, keeping repeated game IDs together by default.

    Fractions apply to identity groups, so record counts may differ when a game
    occurs more than once. Callers must supply stable, unique game identities.
    """
    if any(not math.isfinite(f) or not 0 <= f <= 1 for f in (validation_fraction, test_fraction)) or validation_fraction + test_fraction > 1:
        raise ValueError('Split fractions must be finite, nonnegative and sum to at most one.')
    groups = {}
    for i, record in enumerate(records):
        key = str(record.get('game_id', i)) if group_by_game_id else i
        groups.setdefault(key, []).append(record)
    records = list(groups.values())
    rng = random.Random(seed)
    rng.shuffle(records)

    n = len(records)
    n_test = int(round(n * test_fraction))
    n_validation = int(round(n * validation_fraction))

    test = records[:n_test]
    validation = records[n_test:n_test + n_validation]
    train = records[n_test + n_validation:]

    return tuple([record for group in split for record in group] for split in (train, validation, test))


def board_after_prefix(moves_uci: list[str], start_ply: int) -> chess.Board:
    """Reconstruct the board after the first start_ply moves."""
    board = chess.Board()
    nonnegative_int(start_ply, 'start_ply')
    if start_ply > len(moves_uci):
        raise ValueError('start_ply exceeds the recorded game length.')

    for uci in moves_uci[:start_ply]:
        move = chess.Move.from_uci(uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal move {uci!r} while reconstructing game prefix.")
        board.push(move)

    return board


def make_fixed_windows(
    records: list[dict],
    *,
    num_windows: int,
    horizon: int,
    seed: int = 42,
) -> list[dict]:
    """Sample reproducible validation/test continuation windows."""
    nonnegative_int(num_windows, 'num_windows')
    nonnegative_int(horizon, 'horizon', positive=True)
    eligible = [record for record in records if len(record.get("moves_uci", [])) > 0]
    if not eligible:
        return []

    rng = random.Random(seed)
    windows: list[dict] = []

    for idx in range(num_windows):
        record = rng.choice(eligible)
        moves = list(record["moves_uci"])
        start_ply = rng.randrange(0, len(moves))
        continuation = moves[start_ply:start_ply + horizon]
        board = board_after_prefix(moves, start_ply)

        windows.append(
            {
                "window_id": f"window_{idx:06d}",
                "game_id": record.get("game_id", str(idx)),
                "fen": board.fen(),
                "start_ply": start_ply,
                "horizon": horizon,
                "continuation_uci": continuation,
                "result": record.get("result", "*"),
                "source": record.get("source", "pgn"),
            }
        )

    return windows
