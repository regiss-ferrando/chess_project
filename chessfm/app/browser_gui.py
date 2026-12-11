
from __future__ import annotations

import json
import os
import sys
import threading
import urllib.parse
import webbrowser
from dataclasses import dataclass, field
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.svg

from chessfm.agents.continuation_agent import ContinuationSamplingAgent
from chessfm.agents.direct_agent import DirectPredictionAgent
from chessfm.agents.greedy_capture_agent import GreedyCaptureAgent
from chessfm.agents.random_agent import RandomAgent


def make_agent(name, checkpoint=None, device="auto"):
    """Construct one of the project agents by name."""
    if name == "random":
        return RandomAgent()

    if name == "greedy_capture":
        return GreedyCaptureAgent()

    if name == "direct":
        return DirectPredictionAgent(checkpoint, device=device)

    if name == "continuation":
        if checkpoint is None:
            raise ValueError("A continuation agent requires a checkpoint.")
        return ContinuationSamplingAgent(checkpoint, device=device)

    raise ValueError(f"Unknown agent: {name}")


def select_agent_move(agent, board):
    """Validate an agent's select_move(board) contract."""
    if board.is_game_over(claim_draw=True):
        raise ValueError('Cannot request a move from a finished game.')
    if hasattr(agent, "select_move"):
        move = agent.select_move(board.copy())
    else:
        raise TypeError('Agent must define select_move(board).')
    if not isinstance(move, chess.Move) or move not in board.legal_moves:
        raise ValueError(f'Agent returned an invalid or illegal move: {move!r}')
    return move


def play_terminal(agent, human_color):
    """Terminal UCI fallback mode."""
    if not isinstance(human_color, str) or human_color not in {'white', 'black'}:
        raise ValueError('human_color must be white or black.')
    human_white = human_color == "white"
    board = chess.Board()

    while not board.is_game_over(claim_draw=True):
        print()
        print(board)
        print("FEN:", board.fen())

        human_to_move = (
            board.turn == chess.WHITE and human_white
            or board.turn == chess.BLACK and not human_white
        )

        if human_to_move:
            uci = input("Your move (UCI, or 'quit'): ").strip()

            if uci.lower() in {"quit", "exit"}:
                print("Exiting.")
                return

            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                print("Could not parse move. Use UCI format, e.g. e2e4.")
                continue

        else:
            move = select_agent_move(agent, board)
            print(f"Agent plays: {move.uci()}")

        if move not in board.legal_moves:
            print("Illegal move")
            continue

        board.push(move)

    print()
    print(board)
    print("Result:", board.result(claim_draw=True))


def game_transaction(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with self._lock:
            return function(self, *args, **kwargs)
    return wrapped


class BrowserChessGame:
    """Small browser-based chess GUI using python-chess SVG rendering."""

    def __init__(self, agent, human_color: str, board_size: int = 560):
        if not isinstance(human_color, str) or human_color not in {'white', 'black'}:
            raise ValueError('human_color must be white or black.')
        if not isinstance(board_size, int) or board_size < 1:
            raise ValueError('board_size must be a positive integer.')
        self._lock = threading.RLock()
        self.agent = agent
        self.human_white = human_color == "white"
        self.orientation = chess.WHITE if self.human_white else chess.BLACK
        self.board = chess.Board()
        self.board_size = board_size

        self.selected_square = None
        self.legal_destinations = set()
        self.last_move = None
        self.pending_promotion = None
        self.message = ""

    @game_transaction
    def is_human_turn(self):
        return (
            self.board.turn == chess.WHITE and self.human_white
            or self.board.turn == chess.BLACK and not self.human_white
        )

    @game_transaction
    def new_game(self):
        self.board = chess.Board()
        self.selected_square = None
        self.legal_destinations = set()
        self.last_move = None
        self.pending_promotion = None
        self.message = "New game."

        if not self.is_human_turn():
            self.agent_move()

    @game_transaction
    def flip_board(self):
        self.orientation = not self.orientation
        self.selected_square = None
        self.legal_destinations = set()
        self.pending_promotion = None
        self.message = "Board flipped."

    @game_transaction
    def undo_pair(self):
        if len(self.board.move_stack) >= 1:
            self.board.pop()
        if len(self.board.move_stack) >= 1:
            self.board.pop()

        self.selected_square = None
        self.legal_destinations = set()
        self.pending_promotion = None
        self.last_move = self.board.move_stack[-1] if self.board.move_stack else None
        self.message = "Undid last move pair."
        if not self.is_human_turn():
            self.agent_move()

    @game_transaction
    def svg(self):
        highlight_squares = set(self.legal_destinations)

        if self.selected_square is not None:
            highlight_squares.add(self.selected_square)

        king_square = self.board.king(self.board.turn)
        if self.board.is_check() and king_square is not None:
            highlight_squares.add(king_square)

        return chess.svg.board(
            board=self.board,
            size=self.board_size,
            orientation=self.orientation,
            lastmove=self.last_move,
            squares=highlight_squares,
            coordinates=True,
        )

    @game_transaction
    def state(self):
        if self.board.is_game_over(claim_draw=True):
            status = f"Game over. Result: {self.board.result(claim_draw=True)}"
        else:
            turn = "White" if self.board.turn == chess.WHITE else "Black"
            side = "human" if self.is_human_turn() else "agent"
            check = " — check" if self.board.is_check() else ""
            status = f"{turn} to move ({side}){check}"

        return {
            "svg": self.svg(),
            "fen": self.board.fen(),
            "status": status,
            "message": self.message,
            "human_white": self.human_white,
            "orientation_white": self.orientation,
            "human_turn": self.is_human_turn(),
            "game_over": self.board.is_game_over(claim_draw=True),
            "selected_square": chess.square_name(self.selected_square)
            if self.selected_square is not None
            else None,
            "legal_destinations": [
                chess.square_name(square)
                for square in sorted(self.legal_destinations)
            ],
            "pending_promotion": self.pending_promotion is not None,
            "board_size": self.board_size,
        }

    @game_transaction
    def click_square(self, square_name):
        self.message = ""

        if self.board.is_game_over(claim_draw=True):
            self.message = "The game is over."
            return

        if not self.is_human_turn():
            self.message = "Wait for the agent move."
            return

        try:
            square = chess.parse_square(square_name)
        except ValueError:
            self.message = f"Invalid square: {square_name}"
            return

        if self.selected_square is None:
            self.select_square(square)
            return

        if square == self.selected_square:
            self.selected_square = None
            self.legal_destinations = set()
            self.message = "Selection cleared."
            return

        candidate_moves = [
            move
            for move in self.board.legal_moves
            if move.from_square == self.selected_square and move.to_square == square
        ]

        if candidate_moves:
            promotion_moves = [
                move for move in candidate_moves if move.promotion is not None
            ]

            if promotion_moves:
                self.pending_promotion = {
                    "from_square": self.selected_square,
                    "to_square": square,
                }
                self.message = "Choose promotion: queen, rook, bishop, or knight."
                return

            self.push_human_move(candidate_moves[0])
            return

        self.select_square(square)

    @game_transaction
    def select_square(self, square):
        piece = self.board.piece_at(square)

        if piece is None or piece.color != self.board.turn:
            self.selected_square = None
            self.legal_destinations = set()
            self.message = "Select one of your pieces."
            return

        legal_moves = [
            move
            for move in self.board.legal_moves
            if move.from_square == square
        ]

        if not legal_moves:
            self.selected_square = None
            self.legal_destinations = set()
            self.message = "That piece has no legal moves."
            return

        self.selected_square = square
        self.legal_destinations = {move.to_square for move in legal_moves}
        self.message = f"Selected {chess.square_name(square)}."

    @game_transaction
    def promote(self, piece_name):
        if self.pending_promotion is None:
            self.message = "No promotion is pending."
            return

        promotion_map = {
            "q": chess.QUEEN,
            "queen": chess.QUEEN,
            "r": chess.ROOK,
            "rook": chess.ROOK,
            "b": chess.BISHOP,
            "bishop": chess.BISHOP,
            "n": chess.KNIGHT,
            "knight": chess.KNIGHT,
        }

        piece_key = piece_name.strip().lower()

        if piece_key not in promotion_map:
            self.message = "Invalid promotion piece."
            return

        move = chess.Move(
            self.pending_promotion["from_square"],
            self.pending_promotion["to_square"],
            promotion=promotion_map[piece_key],
        )

        if move not in self.board.legal_moves:
            self.message = f"Illegal promotion: {move.uci()}"
            return

        self.pending_promotion = None
        self.push_human_move(move)

    @game_transaction
    def push_human_move(self, move):
        if move not in self.board.legal_moves:
            self.message = f"Illegal move: {move.uci()}"
            return

        self.board.push(move)
        self.last_move = move
        self.selected_square = None
        self.legal_destinations = set()
        self.pending_promotion = None
        self.message = f"You played {move.uci()}."

        if not self.board.is_game_over(claim_draw=True):
            self.agent_move()

    @game_transaction
    def agent_move(self):
        if self.board.is_game_over(claim_draw=True):
            return

        if self.is_human_turn():
            return

        try:
            move = select_agent_move(self.agent, self.board)
        except Exception as exc:
            self.message = f"Agent error: {exc}"
            return

        if move not in self.board.legal_moves:
            self.message = f"Agent produced illegal move: {move.uci()}"
            return

        self.board.push(move)
        self.last_move = move
        self.message += f" Agent played {move.uci()}."


def html_page(*, notebook=False):
    page = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Chess Foundation Labs — Human vs Agent</title>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #f6f4ef;
      --panel: #ffffff;
      --text: #1f2933;
      --muted: #5d6673;
      --border: #d8d2c4;
      --button: #1f2933;
      --button-text: #ffffff;
    }

    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #111827;
        --panel: #1f2937;
        --text: #f9fafb;
        --muted: #cbd5e1;
        --border: #374151;
        --button: #e5e7eb;
        --button-text: #111827;
      }
    }

    body {
      margin: 0;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
    }

    .layout {
      display: grid;
      grid-template-columns: minmax(360px, 620px) minmax(280px, 420px);
      gap: 24px;
      padding: 22px;
      align-items: start;
      box-sizing: border-box;
    }

    .board-card, .side-card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 16px;
      box-shadow: 0 12px 28px rgba(0, 0, 0, 0.08);
    }

    #board {
      width: min(76vw, 560px);
      max-width: 560px;
      margin: 0 auto;
      cursor: pointer;
      user-select: none;
    }

    #board svg {
      width: 100%;
      height: auto;
      display: block;
      border-radius: 8px;
    }

    h1 {
      margin-top: 0;
      font-size: 22px;
    }

    .status {
      font-weight: 700;
      margin: 12px 0 6px 0;
    }

    .message {
      color: var(--muted);
      min-height: 24px;
      margin-bottom: 14px;
    }

    .fen {
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px;
      word-break: break-all;
      color: var(--muted);
      border-top: 1px solid var(--border);
      padding-top: 12px;
      margin-top: 12px;
    }

    .buttons {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin: 14px 0;
    }

    button {
      border: 0;
      border-radius: 10px;
      padding: 9px 12px;
      background: var(--button);
      color: var(--button-text);
      font-weight: 650;
      cursor: pointer;
    }

    button.secondary {
      background: transparent;
      color: var(--text);
      border: 1px solid var(--border);
    }

    .promotion {
      display: none;
      padding: 12px;
      border: 1px solid var(--border);
      border-radius: 12px;
      margin: 12px 0;
    }

    .promotion.visible {
      display: block;
    }

    .help {
      color: var(--muted);
      line-height: 1.45;
      font-size: 14px;
    }

    @media (max-width: 880px) {
      .layout {
        grid-template-columns: 1fr;
        padding: 14px;
      }
    }
  </style>
</head>
<body>
  <main class="layout">
    <section class="board-card">
      <div id="board"></div>
    </section>

    <aside class="side-card">
      <h1>Human vs Agent</h1>

      <div id="status" class="status"></div>
      <div id="message" class="message"></div>

      <div class="buttons">
        <button onclick="postAction('/new')">New game</button>
        <button class="secondary" onclick="postAction('/undo')">Undo pair</button>
        <button class="secondary" onclick="postAction('/flip')">Flip board</button>
      </div>

      <div id="promotion" class="promotion">
        <strong>Promotion</strong>
        <div class="buttons">
          <button onclick="promote('queen')">Queen</button>
          <button onclick="promote('rook')">Rook</button>
          <button onclick="promote('bishop')">Bishop</button>
          <button onclick="promote('knight')">Knight</button>
        </div>
      </div>

      <p class="help">
        Click a piece, then click a destination square. Legal destinations are highlighted.
        The board is rendered with <code>python-chess.svg</code>, the same backend used in the notebooks.
      </p>

      <div id="fen" class="fen"></div>
    </aside>
  </main>

  <script>
    let currentState = null;
    let requestQueue = Promise.resolve();
    let requestPending = false;
    const notebookMode = false;
    let nextRequestId = 0;
    const pending = new Map();

    function updateControls() {
      const disabled = requestPending || currentState?.closed;
      document.querySelectorAll('button').forEach(button => { button.disabled = !!disabled; });
      document.getElementById('board').style.pointerEvents = disabled ? 'none' : '';
      document.getElementById('board').setAttribute('aria-busy', String(requestPending));
    }

    function applyState(state) {
      if (currentState && state.revision < currentState.revision) return;
      currentState = state;
      render(state);
      updateControls();
    }

    if (notebookMode) {
      window.addEventListener('message', event => {
        if (event.source !== window.parent || event.data?.channel !== 'chessfm') return;
        const message = event.data;
        if (message.type === 'snapshot') applyState(message.state);
        if (message.type === 'response') {
          const resolve = pending.get(message.request_id);
          if (resolve) {
            pending.delete(message.request_id);
            resolve(message.state);
          }
        }
      });
      new ResizeObserver(() => {
        window.parent.postMessage({channel: 'chessfm', type: 'resize',
          height: Math.ceil(document.querySelector('main').getBoundingClientRect().height)}, '*');
      }).observe(document.querySelector('main'));
    }

    async function transportRequest(path, options) {
      if (notebookMode) {
        const request_id = ++nextRequestId;
        return new Promise(resolve => {
          pending.set(request_id, resolve);
          window.parent.postMessage({channel: 'chessfm', type: 'request', request_id,
            path, payload: options.body ? JSON.parse(options.body) : {},
            revision: currentState?.revision}, '*');
        });
      }
      // Keep requests under the iframe's proxy prefix on hosted notebooks.
      const relativePath = path.startsWith('/') ? path.slice(1) : path;
      const headers = new Headers(options.headers || {});
      const xsrf = document.cookie.split('; ').find(item => item.startsWith('_xsrf='));
      if (xsrf) headers.set('X-XSRFToken', decodeURIComponent(xsrf.slice(6)));
      const response = await fetch(new URL(relativePath, window.location.href), {...options, headers});
      const state = await response.json();
      if (!response.ok) throw new Error(state.error || 'Request failed');
      return state;
    }

    function requestState(path, options = {}) {
      if (requestPending || currentState?.closed) return requestQueue;
      requestPending = true;
      updateControls();
      requestQueue = requestQueue.then(async () => {
        applyState(await transportRequest(path, options));
      }).catch(error => {
        document.getElementById('message').textContent = error.message;
      }).finally(() => {
        requestPending = false;
        updateControls();
      });
      return requestQueue;
    }

    async function fetchState() {
      return requestState('/state');
    }

    function render(state) {
      document.getElementById('board').innerHTML = state.svg;
      document.getElementById('status').textContent = state.status;
      document.getElementById('message').textContent = state.message || '';
      document.getElementById('fen').textContent = 'FEN: ' + state.fen;

      const promotion = document.getElementById('promotion');
      if (state.pending_promotion) {
        promotion.classList.add('visible');
      } else {
        promotion.classList.remove('visible');
      }

      const svg = document.querySelector('#board svg');
      svg.addEventListener('click', handleBoardClick);
    }

    function squareFromClick(event) {
      const svg = document.querySelector('#board svg');
      const point = svg.createSVGPoint();
      point.x = event.clientX;
      point.y = event.clientY;
      const local = point.matrixTransform(svg.getScreenCTM().inverse());
      for (const square of svg.querySelectorAll('rect.square')) {
        const x = square.x.baseVal.value, y = square.y.baseVal.value;
        if (local.x >= x && local.x < x + square.width.baseVal.value &&
            local.y >= y && local.y < y + square.height.baseVal.value) {
          return Array.from(square.classList).find(name => /^[a-h][1-8]$/.test(name));
        }
      }
      return null;
    }

    async function handleBoardClick(event) {
      if (!currentState || currentState.pending_promotion || currentState.game_over || !currentState.human_turn) return;
      const square = squareFromClick(event);
      if (!square) {
        return;
      }

      return requestState('/click', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ square })
      });

    }

    async function postAction(path) {
      return requestState(path, { method: 'POST' });
    }

    async function promote(piece) {
      return requestState('/promote', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ piece })
      });

    }

    fetchState();
  </script>
</body>
</html>
"""
    if notebook:
        page = page.replace('const notebookMode = false;', 'const notebookMode = true;')
    return page


def make_handler(game: BrowserChessGame):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def send_json(self, payload, status=200):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def send_html(self, html, status=200):
            body = html.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError('Expected a JSON object.')
            return payload

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)

            if parsed.path == "/":
                self.send_html(html_page())
                return

            if parsed.path == "/state":
                self.send_json(game.state())
                return

            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            parsed = urllib.parse.urlparse(self.path)
            actions = {'/new': game.new_game, '/undo': game.undo_pair, '/flip': game.flip_board}
            try:
                with game._lock:
                    if parsed.path in {'/click', '/promote'}:
                        payload = self.read_json()
                        key = 'square' if parsed.path == '/click' else 'piece'
                        value = payload.get(key, '')
                        if not isinstance(value, str):
                            raise ValueError(f'{key} must be a string.')
                        (game.click_square if key == 'square' else game.promote)(value)
                    elif parsed.path in actions:
                        actions[parsed.path]()
                    else:
                        self.send_json({'error': 'Unknown action.'}, status=404)
                        return
                    snapshot = game.state()
            except (ValueError, TypeError, UnicodeDecodeError) as exc:
                self.send_json({'error': str(exc)}, status=400)
                return
            self.send_json(snapshot)

    return Handler


def display_host_for(host: str) -> str:
    if host in {"", "0.0.0.0"}:
        return "127.0.0.1"
    return host


@dataclass
class BrowserGuiHandle:
    """Handle returned by notebook GUI launch helpers."""

    url: str
    server: ThreadingHTTPServer
    thread: threading.Thread
    game: BrowserChessGame
    _stopped: bool = field(default=False, init=False)

    def stop(self):
        if self._stopped:
            return
        self._stopped = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()

    def display(self, width=980, height=760, *, proxy_url=None):
        """Embed locally, through JupyterHub, or using Colab's port forwarding.

        proxy_url optionally specifies an explicit browser-facing URL template
        containing {port}, e.g. '/user/alice/proxy/{port}/'. The Hub must have
        jupyter-server-proxy enabled. self.url remains the kernel-local URL.
        """
        from IPython.display import IFrame, display

        port = self.server.server_address[1]
        if proxy_url is not None:
            url = proxy_url.format(port=port)
        elif 'google.colab' in sys.modules or os.environ.get('COLAB_RELEASE_TAG'):
            from google.colab import output

            output.serve_kernel_port_as_iframe(port, path='/', width=width, height=height)
            return
        elif os.environ.get('JUPYTERHUB_SERVICE_PREFIX'):
            prefix = os.environ['JUPYTERHUB_SERVICE_PREFIX'].rstrip('/')
            url = f'{prefix}/proxy/{port}/'
        else:
            url = self.url
        # Relative API URLs require the GUI page to denote a directory.
        display(IFrame(url.rstrip('/') + '/', width=width, height=height))


def launch_browser_gui(
    agent=None,
    *,
    agent_name="greedy_capture",
    checkpoint=None,
    device="auto",
    human_color="white",
    host="127.0.0.1",
    port=0,
    board_size=560,
    open_browser=False,
):
    """Own one shared game/server; use the handle as a context manager or stop it."""
    if agent is None:
        agent = make_agent(agent_name, checkpoint=checkpoint, device=device)

    game = BrowserChessGame(agent=agent, human_color=human_color, board_size=board_size)

    if not game.is_human_turn():
        game.agent_move()

    server = ThreadingHTTPServer((host, port), make_handler(game))
    actual_host, actual_port = server.server_address
    url = f"http://{display_host_for(actual_host)}:{actual_port}"

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    try:
        thread.start()
    except BaseException:
        server.server_close()
        raise

    handle = BrowserGuiHandle(
        url=url,
        server=server,
        thread=thread,
        game=game,
    )
    try:
        if open_browser:
            webbrowser.open(url)
    except BaseException:
        handle.stop()
        raise
    return handle


def display_browser_gui(
    agent=None,
    *,
    agent_name="greedy_capture",
    checkpoint=None,
    device="auto",
    human_color="white",
    host="127.0.0.1",
    port=0,
    board_size=560,
    width=980,
    height=760,
    proxy_url=None,
):
    """Start and embed the GUI, automatically forwarding on Colab/JupyterHub.

    A Hub requires jupyter-server-proxy; proxy_url overrides automatic routing.
    """
    handle = launch_browser_gui(
        agent=agent,
        agent_name=agent_name,
        checkpoint=checkpoint,
        device=device,
        human_color=human_color,
        host=host,
        port=port,
        board_size=board_size,
        open_browser=False,
    )
    try:
        handle.display(width=width, height=height, proxy_url=proxy_url)
    except BaseException:
        handle.stop()
        raise
    return handle


def serve_browser_gui_blocking(
    agent=None,
    *,
    agent_name="greedy_capture",
    checkpoint=None,
    device="auto",
    human_color="white",
    host="127.0.0.1",
    port=8765,
    board_size=560,
    open_browser=True,
):
    """Run the browser GUI as a blocking CLI server."""
    handle = launch_browser_gui(agent, agent_name=agent_name, checkpoint=checkpoint,
                                device=device, human_color=human_color, host=host,
                                port=port, board_size=board_size,
                                 open_browser=open_browser)
    try:
        print(f'Browser GUI running at: {handle.url}')
        print('Press Ctrl+C to stop.')
        handle.thread.join()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        handle.stop()
