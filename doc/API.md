# chessfm API contracts

## Representations

- `encode_board(board)` returns **65 input IDs**: occupants in `a1..h8` order,
  then side to move. Castling, en-passant and history remain on the rules board.
- A continuation input is `[65 root IDs, BOS, continuation-prefix move IDs]`.
  The root stays fixed. Each scored slot predicts the next recorded/generated move.
- Output move IDs index the move vocabulary. `move_id_to_input_token_id` and
  `input_token_id_to_move_id` convert between the two spaces.
- `GameRecord`, `ContinuationWindow`, `ContinuationExample` and
  `ContinuationBatch` document dictionary fields in `chessfm.data.schemas`.
  Batches use long `[B,T]` IDs, bool `[B,T]` masks and bool `[B,T,V]` legal masks.

## Prediction, training and state

- `attention_mask=True` makes a non-padding token available as attention context;
  causal attention separately prevents reading future tokens.
- `loss_mask=True` identifies a scored next-move prediction. Targets elsewhere
  are `-100`. Legality masks at those unscored slots are placeholders.
- Legal masking rejects empty legal support and unusable logits. Masked top-k
  returns at most the number of represented legal moves.
- `chessfm.inference.predict_topk(model, board, move_vocab=None, k=5)` runs the
  continuation model on root+BOS and returns a DataFrame: `move_id`, `move` (UCI),
  `probability`, `legal`. Probabilities normalize over all represented legal
  moves, not the selected subset. Equal logits use ascending move ID.
- `predict_move(...)` returns the highest-probability legal `chess.Move`.
  `DirectPredictionAgent(model=...)` or `(checkpoint_path)` wraps it for the
  arena/browser (`direct`). It uses no sampled rollout or heuristic reranking.
- `continuation_training_step` updates weights only with an optimizer. Its
  returned loss/accuracy describe the pre-update forward pass.
- `evaluate_continuations(model, batches)` aggregates by target count. Prediction
  and evaluation helpers disable gradients and restore the caller's model modes.
- Continuation metrics are `legal_top1_accuracy` and `legal_top5_accuracy`, fractions of
  recorded targets found among leading legal moves.
- Agents implement `select_move(board) -> chess.Move`, preserve the board and
  reject terminal positions with `ValueError`. Claimable draws are terminal.
  Agents may advance RNG state. Model agents take ownership of an
  injected model's device/evaluation mode; use `seed` or `generator` for replay.

## Sampling and scoring

- A `Continuation` exposes `moves`, `moves_uci`, `move_ids`, `final_board`,
  `sampling_logprob_sum`, and optional `rerank_score`.
  Sampling log probabilities describe the **filtered** rule,
  not unfiltered model confidence. Compare them under matched settings/lengths.
- Filtering order is legality, temperature, top-k, then top-p. Nucleus sampling
  includes the item that crosses its probability threshold. `None` disables a
  filter; `top_k` otherwise requires a positive integer.
- Board scores use the fixed root player's perspective. Material is in pawn
  units; mobility is `0.05 * (own moves - opposing moves)`. Terminal outcomes
  override these heuristics: win/loss ±1000, draw 0.
- `GreedyCaptureAgent` ranks immediate capture values (including en passant),
  not tactical lookahead.
- Arena results distinguish rules outcomes, illegal-move/agent-error forfeits
  and ply-limit truncations. Statistics track competitors A/B separately from
  color. Limits/lengths use **plies** (`max_plies`, `mean_game_length_plies`).
  An unfinished game is not counted as a draw.

## Data and checkpoints

- Compact PGN ingestion rejects parse errors, variants and nonstandard starts.
  `game_id` comes from the caller/file record identity; PGN `Site` is metadata.
  `max_games` limits scanned games, before filtering.
- Split fractions apply to game-ID groups by default, keeping duplicate IDs in
  the same split. Supply stable identities; this is not position-disjoint splitting.
- Random datasets sample at each access; fixed windows make indices stable.
  Multi-worker datasets reseed their private streams from worker seeds.
  Reproducibility requires the same seeds, worker topology and request order.
- `project_dataset('broad'|'expert'|'puzzles', split, ...)` returns the same
  `BoardContinuationDataset` from pinned bundled subsets or a prepared directory.
  Source game IDs give consistent hash-based 80/10/10 splits across views; keep
  the same seed across them. Game training windows sample; game validation/test
  windows and puzzles are fixed. Ratings/time controls/themes remain in
  `.game_records` / `.fixed_windows`. See [DATASETS.md](DATASETS.md).
- `save_checkpoint` / `load_model_checkpoint` share a versioned format with
  architecture, weights, representation version and vocabulary fingerprint.
  These are weights checkpoints, not complete optimizer/RNG resume snapshots.
  Only versioned `BoardContinuationTransformer` checkpoints are supported.
  The supplied reference uses this format; unversioned payloads are rejected.
- Model configs use `input_vocab_size`. Configuration describes architecture,
  not learned weights.

## Visualization and browser ownership

- `render_board` returns SVG. `show_*` displays notebook output. `plot_*` returns
  `(figure, axes)` and accepts `ax` and `show=False` for composition/saving.
  Prediction tables require UCI strings in `move`; displayed legality is annotated.
- Square DataFrames show rank 8 at the top. Token plots inspect the first 64 IDs.
  Attention plots expect a selected query vector or an explicit `query_index`
  from a `[query,key]` matrix, after batch/layer/head selection. Dropping non-square
  keys preserves their omitted probability mass; renormalization is opt-in.
- `chessfm.app.display_notebook_gui(agent=..., human_color='white')` displays the
  original SVG board and browser-GUI layout with legal destinations, promotion,
  undo, new-game and flip controls. An `anywidget` transports complete, versioned
  SVG snapshots over the kernel connection, without an HTTP server or port proxy.
  Styles and SVG definitions are isolated in an in-memory frame; it loads no
  external application URL. Local Jupyter and JupyterHub need custom-widget
  support; Colab's custom-widget manager is enabled automatically.
  It also accepts `agent_name`, `checkpoint`, `device`, and `board_size`.
  The returned `NotebookGuiHandle` exposes `.game`, `.widget`, `.display()` for
  redisplay, `.refresh()` after programmatic game changes, and idempotent `.stop()`
  to disconnect callbacks and close widgets. Agent selection runs synchronously;
  controls are disabled during an action and failures appear in the status.
  Stale actions and snapshots cannot overwrite a newer position, and each view
  has independent request acknowledgements when a handle is redisplayed.
- Browser handles own one shared game/server. Use `with launch_browser_gui(...)`
  or `.stop()`; `display_browser_gui` returns the same kind of handle. Flip changes
  orientation only. Requests and state transitions are serialized.
  `display_browser_gui(..., proxy_url=None)` automatically uses Colab's iframe
  forwarding or the JupyterHub service prefix. A Hub requires its server-side
  `jupyter-server-proxy` extension. An explicit `proxy_url` template containing
  `{port}` overrides routing; the handle's `url` remains kernel-local.
  Provider port forwarding can be unavailable or blocked; the notebook-native
  widget GUI is the notebook default and avoids that dependency.

## Notebook exercises

The exercise functions are defined and used directly in Notebook 02. Complete the
function cells and run their checks; copy functions into a Python module manually
if needed for a project. The supplied package implementations are maintained
directly in their Python modules.

`continuation_log_probs(logits, targets, legal)` returns differentiable `[B]`
sums under legal teacher-forced distributions, with no sampling filters. Each
window must contain a scored target; unscored positions contribute nothing.
`fit_continuations` minimizes the negative sum divided by the target count.

`preference_loss(preferred_log_probs, rejected_log_probs)` is the final NB02
exercise: mean negative log-sigmoid of preferred-minus-rejected sequence scores.
Inputs are matching nonempty `[pairs]` tensors. Both sides remain differentiable;
this simple pairwise objective has no frozen-reference term. The supplied pilot
uses equal-length, one-ply alternatives labeled by immediate material gain and
updates a copy of the supervised learner. The original weights remain available.
Richer preference sources, reference-based objectives and held-out evaluation
are project work.
