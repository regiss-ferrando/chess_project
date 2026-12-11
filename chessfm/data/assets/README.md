# Lichess CPU starter subsets

These are real game/puzzle subsets from <https://database.lichess.org/>, released
by Lichess under **CC0-1.0**. `manifest.json` pins the bundled selections with
SHA256 hashes, source URLs, selection settings and split counts. The January
2013 game archive is historical and small; it is not representative of current
playing strength. "Expert" here means both Lichess ratings >=2000, not titled
players or a comparison with FIDE ratings.

Broad games exclude the expert selection by rating. A stable hash of the source
game ID assigns all views (including puzzles from that game) to the same split.
This does not make positions disjoint: inspect repeated openings separately.
The upstream puzzle URL is mutable: the committed subset and its checksum are
the pinned artifact. Rebuilding later may select different puzzle rows.

See `doc/DATASETS.md` for filtering, loading and larger-source preparation.
