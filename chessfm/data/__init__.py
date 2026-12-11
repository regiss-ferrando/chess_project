"""Game records, windows and board-conditioned continuation datasets."""

from chessfm.data.schemas import GameRecord, ContinuationWindow, ContinuationExample, ContinuationBatch
from chessfm.data.project_datasets import project_dataset, iter_lichess_games, iter_lichess_puzzles, puzzle_window_from_row

from chessfm.data.continuation_dataset import (
    BoardContinuationDataset,
    build_continuation_training_example,
    collate_continuation_examples,
)
from chessfm.data.game_records import (
    board_after_prefix,
    game_record_from_pgn_game,
    game_records_from_pgn_file,
    make_fixed_windows,
    read_jsonl,
    split_game_records,
    write_jsonl,
)

__all__ = [
    "project_dataset", "iter_lichess_games", "iter_lichess_puzzles", "puzzle_window_from_row",
    "GameRecord", "ContinuationWindow", "ContinuationExample", "ContinuationBatch",
    "BoardContinuationDataset",
    "board_after_prefix",
    "build_continuation_training_example",
    "collate_continuation_examples",
    "game_record_from_pgn_game",
    "game_records_from_pgn_file",
    "make_fixed_windows",
    "read_jsonl",
    "split_game_records",
    "write_jsonl",
]
