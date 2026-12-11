# Project datasets: one representation, varied sources

```python
from chessfm.data import project_dataset, collate_continuation_examples

train = project_dataset('broad', 'train', horizon=8, seed=42)
valid = project_dataset('broad', 'validation', horizon=8, seed=42)
batch = collate_continuation_examples([train[0], train[1]])
```

Every view returns `BoardContinuationDataset`: the same 65-token root, BOS,
continuation-prefix inputs, next-move targets and legal masks as the kickoff.
No additional model or trainer interface is needed. The starter subsets ship
inside the package and work offline.

| Name | Rows | Train / validation / test (seed 42) | Content |
|---|---:|---|---|
| `broad` | 512 games | 405 / 58 / 49 | Rated human games outside the expert criterion |
| `expert` | 128 games | 100 / 12 / 16 | Both Lichess player ratings >=2000 |
| `puzzles` | 256 windows | 205 / 27 / 24 | Tactical positions with solutions, difficulty and themes |

These are CPU pilots, not sufficient scale for a strong model or precise strength
claims. Games are from January 2013; Lichess ratings are not FIDE ratings or
titles. Selection is bounded source order, not a representative random sample.
`chessfm/data/assets/manifest.json` pins source URLs, selection settings, row
counts and SHA256 hashes. Lichess database exports are **CC0-1.0**; source format,
license and puzzle conventions: <https://database.lichess.org/>.

## Sampling, filtering and splits

- Training **games** sample a root and up to `horizon` subsequent plies on each
  access. `samples_per_epoch` controls dataset length. Seed and request order
  control draws; use PyTorch worker seeds when parallelizing.
- Validation/test games use one deterministic sampled window per source game.
  **Puzzles** use fixed windows in every split, capped at `horizon` plies.
- Filters: `min_rating`, `max_rating` (both players for games), `time_control`
  (exact PGN value, e.g. `'300+0'`), and `themes` (all requested puzzle tags).
  Metadata lives in `.game_records` or `.fixed_windows`.
- The broad selection excludes games meeting the expert criterion. All views
  use the same SHA256(seed:source-game-ID) 80/10/10 assignment. A puzzle and its
  parent game always share a split. Keep the **same split seed across views**.
  Filtering does not reassign splits. Check position/opening overlap separately.
- For a broad-pretraining → expert-transfer experiment, use broad training
  games for pretraining and expert training games for adaptation. Reserve each
  view's held-out games. The supplied reference only saw the ten-line opening
  fixture, not this broad corpus.

```python
expert = project_dataset('expert', 'train', min_rating=2100, horizon=3)
tactics = project_dataset('puzzles', 'test', themes=['short'], horizon=5)
```

## Puzzle root and evaluation

Lichess CSV `FEN` is **before the opponent's setup move**. The first entry in
`Moves` is that setup; the adapter applies it and uses the remaining moves as the
continuation, beginning with the solver's first move. It validates the full line
before truncation. Source game links are normalized across `/game/`, color and
ply suffixes so puzzles from one game stay together.

Evaluate the solver's decisions (alternating plies starting at zero) separately
from recorded opponent replies. Sequence imitation accuracy on both players is
not puzzle-solving accuracy. A recorded mating move may have equivalent mating
alternatives; count valid checkmates appropriately rather than requiring exact
string agreement in that case. If puzzles train or label preferences, reserve
independent source games for final tactical evaluation.

## Larger collections

The supplied preparation script streams PGN/CSV sources, including `.gz` and
`.zst`, closes downloads after the requested bounds, validates rows, deduplicates
source game IDs and retains metadata. On Python <3.14 install the optional reader:

```bash
python -m pip install '.[data]'
python scripts/prepare_project_data.py --out artifacts/project-data
```

The defaults reproduce the game selection and select the first 256 puzzle rows.
The upstream puzzle URL is mutable: **the committed subset plus its checksum**
is the pinned artifact. Download and retain an upstream snapshot if rebuilding
the exact selection later matters.

Increase limits or provide a different monthly archive/local snapshot:

```bash
python scripts/prepare_project_data.py --games-source /path/to/games.pgn.zst --puzzles-source /path/to/puzzles.csv.zst --max-games 100000 --broad-limit 5000 --expert-limit 1000 --max-puzzles 2000 --out artifacts/larger-data
```

Then pass `directory='artifacts/larger-data'` to `project_dataset`. Limits bound
scanned games/puzzle rows before filtering; output counts may be smaller than
requested limits. The script records actual counts and hashes. For custom
selection logic, `iter_lichess_games` yields compact game records and
`iter_lichess_puzzles` yields fixed windows; these feed the existing dataset.
Preparation streams source archives, while the selected compact JSONL subset is
loaded into memory. Choose bounds appropriate to your machine.
