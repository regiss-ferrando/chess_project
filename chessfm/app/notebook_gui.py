"""The browser GUI's SVG interface, transported over notebook widget messages."""

from functools import lru_cache
from pathlib import Path
import sys

from chessfm.app.browser_gui import BrowserChessGame, html_page, make_agent


@lru_cache(maxsize=1)
def _widget_class():
    # Keep importing chessfm.app usable without loading the widget frontend.
    import anywidget
    import traitlets

    class ChessWidget(anywidget.AnyWidget):
        _esm = Path(__file__).with_name("notebook_gui.js")
        page = traitlets.Unicode(html_page(notebook=True)).tag(sync=True)
        snapshot = traitlets.Dict().tag(sync=True)

    return ChessWidget


class NotebookGuiHandle:
    """Own one game and its SVG widget. Call stop() when finished."""

    def __init__(self, agent, human_color="white", board_size=560):
        self.game = BrowserChessGame(agent, human_color, board_size)
        self._stopped = False
        self._revision = 0
        self.game.new_game()
        self.widget = _widget_class()(snapshot=self._snapshot())
        self.widget.on_msg(self._on_message)

    def _snapshot(self):
        return {**self.game.state(), "revision": self._revision, "closed": self._stopped}

    def _on_message(self, _widget, content, _buffers):
        if self._stopped or not isinstance(content, dict) or content.get("type") != "action":
            return
        with self.game._lock:
            # A queued action from an old view must not alter a newer position.
            if content.get("revision") == self._revision:
                try:
                    path = content.get("path")
                    payload = content.get("payload", {})
                    actions = {"/new": self.game.new_game, "/undo": self.game.undo_pair,
                               "/flip": self.game.flip_board}
                    if path in ("/click", "/promote"):
                        key = "square" if path == "/click" else "piece"
                        value = payload.get(key) if isinstance(payload, dict) else None
                        if not isinstance(value, str):
                            raise ValueError(f"{key} must be a string.")
                        action = self.game.click_square if path == "/click" else self.game.promote
                        action(value)
                    elif path in actions:
                        actions[path]()
                    else:
                        raise ValueError("Unknown action.")
                except Exception as exc:
                    self.game.message = f"Action failed: {exc}"
                self.refresh()
            self.widget.send({"type": "response", "request_id": content.get("request_id"),
                              "state": self.widget.snapshot})

    def refresh(self):
        """Publish one complete, versioned SVG snapshot after a game change."""
        if not self._stopped:
            with self.game._lock:
                self._revision += 1
                self.widget.snapshot = self._snapshot()

    def display(self):
        """Display (or redisplay) this handle's board in the current output."""
        from IPython.display import display

        if self._stopped:
            raise RuntimeError("This GUI is stopped; create a new display_notebook_gui().")
        if 'google.colab' in sys.modules:
            from google.colab import output

            output.enable_custom_widget_manager()
        display(self.widget)

    def stop(self):
        """Disconnect the callback and close the widget; safe to call twice."""
        if self._stopped:
            return
        self._stopped = True
        self._revision += 1
        self.widget.snapshot = self._snapshot()
        self.widget.on_msg(self._on_message, remove=True)
        self.widget.close()
        self.widget.layout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def display_notebook_gui(agent=None, *, agent_name="greedy_capture", checkpoint=None,
                         device="auto", human_color="white", board_size=560):
    """Display the legacy SVG GUI through an anywidget kernel connection.

    Requires a frontend with custom-widget support. Colab's widget manager is
    enabled automatically. No HTTP server, port, or proxy is used.
    The returned handle exposes game, widget, display(), refresh(), and stop().
    """
    if agent is None:
        agent = make_agent(agent_name, checkpoint=checkpoint, device=device)
    handle = NotebookGuiHandle(agent, human_color, board_size)
    try:
        handle.display()
    except BaseException:
        handle.stop()
        raise
    return handle
