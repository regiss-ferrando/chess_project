
"""Interactive applications for the chess foundation-model labs."""

from chessfm.app.browser_gui import (
    BrowserChessGame,
    BrowserGuiHandle,
    display_browser_gui,
    launch_browser_gui,
    make_agent,
    play_terminal,
    select_agent_move,
    serve_browser_gui_blocking,
)
from chessfm.app.notebook_gui import NotebookGuiHandle, display_notebook_gui

__all__ = [
    "NotebookGuiHandle",
    "display_notebook_gui",
    "BrowserChessGame",
    "BrowserGuiHandle",
    "display_browser_gui",
    "launch_browser_gui",
    "make_agent",
    "play_terminal",
    "select_agent_move",
    "serve_browser_gui_blocking",
]
