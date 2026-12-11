"""Lichess sources adapted to the same board/continuation representation."""

from contextlib import contextmanager
import csv
import gzip
import hashlib
import io
from pathlib import Path
import re
from urllib.parse import urlparse
from urllib.request import urlopen

import chess
import chess.pgn

from chessfm.data.continuation_dataset import BoardContinuationDataset
from chessfm.data.game_records import game_record_from_pgn_game, make_fixed_windows, read_jsonl
from chessfm.tokenization import build_move_vocab
from chessfm.tokenization.validation import nonnegative_int

ASSETS = Path(__file__).parent / 'assets'


@contextmanager
def open_source(source):
    """Stream a local file or HTTPS URL: plain text, .gz or .zst.

    Zstandard uses Python 3.14's standard library or the optional zstandard
    package on older Python. Bounded readers close downloads early.
    """
    text = str(source)
    remote = text.startswith('https://')
    suffix = urlparse(text).path if remote else text
    with (urlopen(text, timeout=60) if remote else Path(source).open('rb')) as raw:
        if suffix.endswith('.gz'):
            binary = gzip.GzipFile(fileobj=raw)
        elif suffix.endswith('.zst'):
            try:
                from compression.zstd import ZstdFile
                binary = ZstdFile(raw)
            except ImportError:
                try:
                    import zstandard
                except ImportError as exc:
                    raise ImportError('Reading .zst on Python <3.14 requires pip install zstandard.') from exc
                binary = zstandard.ZstdDecompressor().stream_reader(raw)
        else:
            binary = raw
        with io.TextIOWrapper(binary, encoding='utf-8', errors='strict') as handle:
            yield handle


def lichess_game_id(site):
    """Stable identity shared by PGN Site and puzzle GameUrl (color/ply ignored)."""
    parsed = urlparse(site or '')
    if parsed.hostname not in {'lichess.org', 'www.lichess.org'}:
        return None
    match = re.fullmatch(r'/(?:game/)?([A-Za-z0-9]{8})(?:/(?:white|black))?/?', parsed.path)
    return f'lichess:{match[1]}' if match else None


def iter_lichess_games(source, *, max_games=None, min_plies=12):
    """Stream standard rated games; limit scanned games, retain source metadata."""
    if max_games is not None:
        nonnegative_int(max_games, 'max_games')
    nonnegative_int(min_plies, 'min_plies', positive=True)
    with open_source(source) as handle:
        index = 0
        while max_games is None or index < max_games:
            game = chess.pgn.read_game(handle)
            if game is None:
                break
            index += 1
            if not game.headers.get('Event', '').startswith('Rated '):
                continue
            record = game_record_from_pgn_game(game, 'pending')
            if record is None or len(record['moves_uci']) < min_plies:
                continue
            identity = lichess_game_id(record.get('site'))
            if identity is None:
                # Content identity is stable across file names and copies.
                identity = 'pgn:' + hashlib.sha256(' '.join(record['moves_uci']).encode()).hexdigest()
            record.update(game_id=identity, source='lichess', date=game.headers.get('UTCDate', game.headers.get('Date')),
                          event=game.headers.get('Event'))
            yield record


def puzzle_window_from_row(row):
    """Convert a Lichess puzzle CSV row; first source move sets up the puzzle.

    The returned continuation begins with the solver's move and includes both
    sides' recorded replies. Invalid rows raise ValueError, never silently shift.
    """
    try:
        puzzle_id = row['PuzzleId']
        identity = lichess_game_id(row['GameUrl'])
        moves = row['Moves'].split()
        if not puzzle_id or identity is None or len(moves) < 2:
            raise ValueError('Puzzle needs an ID, source game and a setup plus solution move.')
        board = chess.Board(row['FEN'])
        if not board.is_valid():
            raise ValueError('Invalid puzzle board.')
        board.push_uci(moves[0])
        root = board.fen()
        for uci in moves[1:]:
            board.push_uci(uci)
        return dict(puzzle_id=puzzle_id, game_id=identity, fen=root,
                    continuation_uci=moves[1:], setup_move_uci=moves[0],
                    rating=int(row['Rating']), themes=row.get('Themes', '').split(),
                    opening_tags=row.get('OpeningTags', '').split(),
                    game_url=row['GameUrl'], source='lichess-puzzles')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'Invalid puzzle row {row.get("PuzzleId", "?")}: {exc}') from exc


def iter_lichess_puzzles(source, *, max_puzzles=None, min_rating=None, max_rating=None, themes=None):
    """Stream validated windows; max_puzzles limits scanned CSV rows before filters."""
    if max_puzzles is not None:
        nonnegative_int(max_puzzles, 'max_puzzles')
    if min_rating is not None and max_rating is not None and min_rating > max_rating:
        raise ValueError('min_rating must not exceed max_rating.')
    wanted = set(themes or [])
    with open_source(source) as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            if max_puzzles is not None and index >= max_puzzles:
                break
            window = puzzle_window_from_row(row)
            if min_rating is not None and window['rating'] < min_rating:
                continue
            if max_rating is not None and window['rating'] > max_rating:
                continue
            if wanted and not wanted <= set(window['themes']):
                continue
            yield window


def project_split(game_id, *, seed=42):
    """Stable 80/10/10 assignment shared across game views and source-game puzzles."""
    bucket = int(hashlib.sha256(f'{seed}:{game_id}'.encode()).hexdigest()[:8], 16) % 100
    return 'test' if bucket < 10 else 'validation' if bucket < 20 else 'train'


def project_dataset(name, split='train', *, directory=ASSETS, move_vocab=None, horizon=8,
                    seed=42, samples_per_epoch=None, min_rating=None, max_rating=None,
                    time_control=None, themes=None):
    """Load broad/expert games or fixed puzzles as a BoardContinuationDataset.

    Defaults use the bundled, versioned CPU starter subsets. directory can point
    to larger files made by scripts/prepare_project_data.py. Metadata is retained
    in game_records/fixed_windows; filters never renumber token IDs.
    """
    if name not in {'broad', 'expert', 'puzzles'} or split not in {'train', 'validation', 'test'}:
        raise ValueError('Expected broad/expert/puzzles and train/validation/test.')
    nonnegative_int(horizon, 'horizon', positive=True)
    if min_rating is not None and max_rating is not None and min_rating > max_rating:
        raise ValueError('min_rating must not exceed max_rating.')
    rows = read_jsonl(Path(directory) / f'{name}.jsonl')
    selected = []
    for row in rows:
        if project_split(row['game_id'], seed=seed) != split:
            continue
        ratings = [row.get('rating')] if name == 'puzzles' else [row.get('white_elo'), row.get('black_elo')]
        if min_rating is not None and any(r is None or r < min_rating for r in ratings):
            continue
        if max_rating is not None and any(r is None or r > max_rating for r in ratings):
            continue
        if time_control is not None and row.get('time_control') != time_control:
            continue
        if themes and not set(themes) <= set(row.get('themes', [])):
            continue
        selected.append(row)
    if not selected:
        raise ValueError(f'No {name} rows match split={split!r} and the requested filters.')
    vocab = build_move_vocab() if move_vocab is None else move_vocab
    if name == 'puzzles':
        windows = [dict(row, continuation_uci=row['continuation_uci'][:horizon]) for row in selected]
    elif split != 'train':
        windows = [dict(row, **make_fixed_windows([row], num_windows=1, horizon=horizon, seed=seed + i)[0])
                   for i, row in enumerate(selected)]
    else:
        windows = None
    return BoardContinuationDataset(selected if windows is None else [], vocab, horizon=horizon,
                                    fixed_windows=windows, seed=seed, samples_per_epoch=samples_per_epoch)
