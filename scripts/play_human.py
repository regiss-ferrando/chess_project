
from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from chessfm.app.browser_gui import (
    make_agent,
    play_terminal,
    serve_browser_gui_blocking,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=["random", "greedy_capture", "direct", "continuation"], default="greedy_capture")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--color", choices=["white", "black"], default="white")
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Use a browser GUI rendered with python-chess SVG.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for --gui mode. Default: 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for --gui mode. Default: 8765.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser in --gui mode.",
    )
    parser.add_argument(
        "--board-size",
        type=int,
        default=560,
        help="Rendered SVG board size in pixels. Default: 560.",
    )

    args = parser.parse_args()

    agent = make_agent(args.agent, checkpoint=args.checkpoint, device=args.device)

    if args.gui:
        serve_browser_gui_blocking(
            agent=agent,
            human_color=args.color,
            host=args.host,
            port=args.port,
            board_size=args.board_size,
            open_browser=not args.no_browser,
        )
    else:
        play_terminal(agent, args.color)


if __name__ == "__main__":
    main()
