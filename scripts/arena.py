
from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from chessfm.app.browser_gui import make_agent
from chessfm.evaluation.arena import run_arena


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-a", choices=["random", "greedy_capture", "direct", "continuation"], default="random")
    parser.add_argument("--agent-b", choices=["random", "greedy_capture", "direct", "continuation"], default="greedy_capture")
    parser.add_argument("--checkpoint", default=None, help="Fallback checkpoint for direct/continuation agents.")
    parser.add_argument("--agent-a-checkpoint", default=None)
    parser.add_argument("--agent-b-checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--out", default="results/arena.json")

    args = parser.parse_args()

    checkpoint_a = args.agent_a_checkpoint or args.checkpoint
    checkpoint_b = args.agent_b_checkpoint or args.checkpoint

    agent_a = make_agent(args.agent_a, checkpoint=checkpoint_a, device=args.device)
    agent_b = make_agent(args.agent_b, checkpoint=checkpoint_b, device=args.device)

    stats = run_arena(
        agent_a,
        agent_b,
        games=args.games,
        max_plies=args.max_plies,
        out=args.out,
    )

    print(stats.to_dict())


if __name__ == "__main__":
    main()
