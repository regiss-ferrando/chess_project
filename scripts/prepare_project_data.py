"""Prepare disjoint broad/expert Lichess games and source-game-grouped puzzles."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chessfm.data.game_records import write_jsonl
from chessfm.data.project_datasets import iter_lichess_games, iter_lichess_puzzles, project_split

GAMES_URL = 'https://database.lichess.org/standard/lichess_db_standard_rated_2013-01.pgn.zst'
PUZZLES_URL = 'https://database.lichess.org/lichess_db_puzzle.csv.zst'


def prepare(games_source, puzzles_source, out, *, max_games=50000, max_puzzles=256,
            broad_limit=512, expert_limit=128, expert_elo=2000):
    if any(value < 1 for value in (max_games, max_puzzles, broad_limit, expert_limit, expert_elo)):
        raise ValueError('Counts and expert_elo must be positive.')
    broad, expert, seen = [], [], set()
    for row in iter_lichess_games(games_source, max_games=max_games):
        if row['game_id'] in seen:
            continue
        seen.add(row['game_id'])
        ratings = [row.get('white_elo'), row.get('black_elo')]
        is_expert = all(r is not None and r >= expert_elo for r in ratings)
        target, limit = (expert, expert_limit) if is_expert else (broad, broad_limit)
        if len(target) < limit:
            target.append(row)
        if len(broad) == broad_limit and len(expert) == expert_limit:
            break
    puzzles = list(iter_lichess_puzzles(puzzles_source, max_puzzles=max_puzzles))
    if not broad or not expert or not puzzles:
        raise ValueError('Sources/scan limits must yield nonempty broad, expert and puzzle subsets.')
    out = Path(out)
    manifest = dict(version=1, license='CC0-1.0', source_page='https://database.lichess.org/',
                    games_source=str(games_source), puzzles_source=str(puzzles_source),
                    selection='First eligible unique games in source order; broad excludes expert games.',
                    split='SHA256(seed:source-game-ID), 80/10/10; default seed 42',
                    settings=dict(max_games=max_games, max_puzzles=max_puzzles, broad_limit=broad_limit,
                                  expert_limit=expert_limit, expert_elo=expert_elo), files={})
    for name, rows in [('broad', broad), ('expert', expert), ('puzzles', puzzles)]:
        path = out / f'{name}.jsonl'
        write_jsonl(rows, path)
        counts = {split: sum(project_split(row['game_id']) == split for row in rows)
                  for split in ('train', 'validation', 'test')}
        manifest['files'][path.name] = dict(rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest(), splits=counts)
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games-source', default=GAMES_URL, help='Local PGN[.gz/.zst] or HTTPS URL.')
    parser.add_argument('--puzzles-source', default=PUZZLES_URL, help='Local CSV[.gz/.zst] or HTTPS URL.')
    parser.add_argument('--out', default='artifacts/project-data')
    parser.add_argument('--max-games', type=int, default=50000)
    parser.add_argument('--max-puzzles', type=int, default=256)
    parser.add_argument('--broad-limit', type=int, default=512)
    parser.add_argument('--expert-limit', type=int, default=128)
    parser.add_argument('--expert-elo', type=int, default=2000)
    args = parser.parse_args()
    manifest = prepare(args.games_source, args.puzzles_source, args.out,
                       max_games=args.max_games, max_puzzles=args.max_puzzles,
                       broad_limit=args.broad_limit, expert_limit=args.expert_limit,
                       expert_elo=args.expert_elo)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
