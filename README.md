# Chess as a Laboratory for Frontier Models

## Objective

This project explores principles underlying contemporary foundation and frontier
models through a gamified chess environment. We provide a kickoff API,
`chessfm`, as a shared starting system; functional extensions of this system
serve as experimental settings for revisiting frontier-model concepts.

Chess provides explicit rules, accessible datasets, and verifiable outcomes.
Competitive playing strength is an optional application-level outcome. The
primary goals are conceptual understanding, sound experimental design, and
critical interpretation.

## Starting system: `chessfm`

The API provides a symbolic-board-conditioned model that predicts moves and
generates legal continuations. Its main components are:

- **Data and representation:** PGN replay, broad-game, expert-game, and puzzle
  datasets; board and move tokenization; training batches.
- **Model and learning:** a causal transformer, legal-masked supervised training,
  continuation scoring, and checkpoint handling.
- **Inference and interaction:** direct move prediction, continuation sampling,
  reference agents, board visualization, and an evaluation arena.

The model receives `[64 squares, side to move, BOS, continuation-prefix moves]`
and predicts move IDs. Castling rights, en passant, and game history are not
explicitly encoded in the root tokens; a separate rules board supplies legality.
Generated continuations model both players, rather than an adversarial search.

### Kickoff sequence

On **local Jupyter, JupyterHub, or Colab**, the optional setup cell at the start
of each notebook checks the installation and installs the supplied checkout into
the active kernel when needed, retaining the existing PyTorch build. On Colab,
supply the student-release Git URL or upload the repository; opening a notebook
alone does not copy the package. Notebook 02 includes an optional Drive storage
cell. Both notebooks can be used without running these cells in a prepared
environment.

Notebook 01's optional playable board uses the original SVG interface through an
`anywidget` kernel connection. It needs custom-widget support in the frontend,
but no HTTP server or JupyterHub/Colab port proxy. Colab's widget manager is
enabled automatically when the board is displayed.

For a **local installation**, run from the repository root using Python 3.11 or
3.12 for the pinned CPU profile:

```bash
python scripts/setup_env.py --profile cpu
source .venv/bin/activate
python -m chessfm.kickoff
python -m jupyter lab
```

Complete the notebooks in order, using Jupyter's default notebook-directory
working directory:

1. [01 · API tour](notebooks/01_api_tour.ipynb): inspect the supplied
   system, from a position and recorded moves to training and move selection.
2. [02 · Exercises](notebooks/02_exercises.ipynb): implement continuation
   scores, supervised training, and a simple preference objective.

Both notebooks initialize their own state and run on CPU without data downloads
or an engine after setup. Exercise functions run directly in Notebook 02 and may
be copied manually into a Python module for reuse. The supervised pilot checkpoint
is saved to `runs/exercises.pt` relative to the kernel's working directory; its
absolute path is printed after saving.

See [API contracts](doc/API.md) for precise interfaces and [datasets and scaling](doc/DATASETS.md)
for source preparation, filtering, and splitting. The bundled 512 broad games,
128 expert games, and 256 puzzle windows support small-scale pilots. The supplied
reference checkpoint was trained only on a small opening fixture and serves as a
pipeline demonstration.

## Frontier-model concepts

Each project selects a focused subset of the following concepts:

- **Pretraining and scaling:** dataset size, diversity, curation, and allocation
  of training compute.
- **Self-supervised learning:** masked reconstruction, contrastive learning,
  teacher–student distillation, and latent prediction.
- **Multimodal grounding:** image–text alignment, visual connectors,
  compositionality, and hallucination.
- **Conditioning and control:** control tokens, conditional generation,
  instruction tuning, and guidance.
- **Transfer and adaptation:** frozen representations, full fine-tuning,
  low-rank adaptation, and forgetting.
- **Alignment and feedback:** preference optimization, reference policies, and
  verifiable rewards.
- **Inference-time computation:** sampling, search, verification, and adaptive
  computational budgets.
- **Representation and architecture:** tokenization, spatial encodings,
  attention, context, memory, and information bottlenecks.

## Potential functional extensions

The extensions below prioritize pretraining, representation learning, and
multimodal grounding, followed by control, alignment, inference, and context.
A project selects one focused extension; the associated concepts are alternatives
rather than a checklist. Other extensions may be proposed with an explicit
course connection.

| Functional extension | Description | Relevant frontier-model concepts | Potential evaluation |
|---|---|---|---|
| **Large-scale pretraining** | Train on larger or more carefully selected game collections. | Data scaling, curation, compute allocation, transfer. | Data efficiency, held-out prediction, generalization, downstream adaptation. |
| **Visual input** | Predict moves from board images instead of symbolic board tokens. | Visual representations, self-supervised learning, transfer, visual connectors. | Perception and move-prediction accuracy; robustness to unfamiliar rendering styles. |
| **Language interaction** | Match boards with descriptions, answer questions, or generate factual statements about positions. | Contrastive alignment, instruction tuning, multimodal grounding, hallucination. | Retrieval quality, factual and spatial accuracy, dependence on the supplied board. |
| **Controllable generation** | Condition outputs on a requested playing level, style, task, or constraint. | Control tokens, conditional generation, instruction tuning, guidance. | Adherence to the condition, output quality, diversity, generalization to unfamiliar combinations. |
| **Learning from feedback** | Adapt the model using preferences, evaluator feedback, or verifiable outcomes. | Preference optimization, reference policies, verifiable rewards, parameter-efficient adaptation. | Generalization beyond the feedback source, behavioral change, retention of prior capabilities. |
| **Deliberative inference** | Generate, verify, and compare alternatives before selecting an output. | Test-time computation, sampling, search, verification. | Quality–computation tradeoffs, candidate coverage, verification accuracy. |
| **State and memory** | Incorporate additional game state, previous moves, or persistent memory. | Tokenization, spatial encoding, context, attention, memory. | Performance on state- or history-dependent tasks; sensitivity to missing information. |

## Experimental expectations

### Proposal and scope

Formulate a testable hypothesis specifying the extension, expected effect,
baseline, controlled budget, primary metric, and a result that would challenge
the hypothesis. Agree on data and compute budgets before scaling. Start with a
CPU pilot: one model, at most 50 updates per arm or 100 move decisions.

The package supplies the shared infrastructure. Students own the extension,
experimental comparison, and interpretation. A new pretraining strategy, learning
objective, or inference procedure can constitute an extension without adding a
new input or output modality.

### Controlled comparisons

- Include a baseline, one substantive extension, and one explanatory ablation.
  Record seeds, model initialization, examples and target tokens processed,
  updates, runtime, and relevant inference costs. For scaling studies, distinguish
  equal-compute comparisons from experiments that increase both data and compute.
- Split by source game before sampling windows, use the same split seed across
  dataset views, inspect cross-split position overlap, and reserve test data for
  the final comparison. Broad-to-expert transfer requires broad-game pretraining;
  the opening fixture does not establish such a baseline.
- Select evidence appropriate to the concept. Masked reconstruction requires
  downstream representation evaluation; preferences require evaluation beyond
  their label generator; visual grounding requires image-dependent controls.
  Notebook 02's simple preference loss is a baseline, not DPO.
- Distinguish recorded-move imitation from playing strength and externally
  enforced legality from learned rules. Reranking should account for cooperative
  sampled opponent replies. For games, balance colors, fix opponents, distinguish
  truncated games, and report uncertainty by game rather than by ply.

### Deliverables and assessment

Submit a runnable experiment, reproducible commands and settings, quantitative
results, and a short report interpreting the findings. Include two inspected
failures and a follow-up experiment that could distinguish alternative
explanations. A task-specific evaluation is sufficient; a playable agent is not
required. Well-supported negative results are valid outcomes.

Assessment: **30%** method and understanding, **30%** controls and reproducibility,
**25%** analysis, **15%** system quality and presentation. Arena rank is not a
substitute for concept-specific evidence.
