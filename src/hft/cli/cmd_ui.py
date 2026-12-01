"""hft ui : local web control panel (dark mode)."""
from __future__ import annotations


def cmd_ui(a) -> int:
    from hft.ui.server import serve

    return serve(a.port, not a.no_browser)


def register(sub) -> None:
    s = sub.add_parser("ui", help="web control panel at http://127.0.0.1:8765")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    s.set_defaults(fn=cmd_ui)
