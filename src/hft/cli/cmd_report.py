"""hft report : self-contained HTML run report (equity, fills, decision counts, why-samples)."""
from __future__ import annotations

import html
import json
from collections import Counter
from pathlib import Path

from hft.cli.export_data import _jsonl, run_dir
from hft.core import config
from hft.obs.logs import read_stream


def _decisions(name: str, d: Path) -> list[dict]:
    p = d / "decisions.jsonl"
    if p.exists():
        return _jsonl(p)
    st = d / "status.json"
    rid = json.loads(st.read_text(encoding="utf-8")).get("run_id") if st.exists() else None
    out = []
    for r in read_stream("decision"):
        if rid is None or r.get("run_id") == rid:
            out.append({**r, "action": r.get("action") or r.get("event")})
    return out


def _svg(eq: list[dict], w: int = 900, h: int = 220) -> str:
    ys = [float(r["equity"]) for r in eq]
    if len(ys) < 2:
        return "<p>no equity samples</p>"
    lo, hi = min(ys), max(ys)
    span = (hi - lo) or 1.0
    step = max(1, len(ys) // 900)
    pts = " ".join(f"{i * w / (len(ys) - 1):.1f},{h - (y - lo) / span * (h - 10) - 5:.1f}" for i, y in list(enumerate(ys))[::step])
    return (f'<svg width="{w}" height="{h}" style="background:#fafafa;border:1px solid #ccc"><polyline fill="none" '
            f'stroke="#06c" stroke-width="1.5" points="{pts}"/></svg><div>equity min {lo:.2f} / max {hi:.2f}</div>')


def _table(rows: list[dict], cols: list[str]) -> str:
    head = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(r.get(c, '')))}</td>" for c in cols) + "</tr>" for r in rows)
    return f"<table border=1 cellpadding=3 cellspacing=0><tr>{head}</tr>{body}</table>"


def build_report(name: str, out: Path | None = None) -> Path:
    d = run_dir(name)
    if d is None:
        raise SystemExit(f"no run named '{name}'")
    summ = {}
    for f in ("summary.json", "status.json"):
        if (d / f).exists():
            summ = json.loads((d / f).read_text(encoding="utf-8"))
            break
    eq, fills, dec = _jsonl(d / "equity.jsonl"), _jsonl(d / "fills.jsonl"), _decisions(name, d)
    counts = Counter(r.get("action") for r in dec)
    codes = Counter((r.get("action"), r.get("code")) for r in dec if r.get("action") not in ("hold_repeat",))
    why = [r for r in dec if r.get("action") in ("place", "fill", "cancel", "veto", "stop", "suppressed")][-60:]
    fee = sum(float(f.get("fee", 0)) for f in fills)
    maker = sum(1 for f in fills if f.get("maker"))
    parts = [f"<h1>Run report: {html.escape(name)}</h1>",
             "<h2>Summary</h2><pre>" + html.escape(json.dumps({k: v for k, v in summ.items() if k != "last_decisions"}, indent=1, default=str)) + "</pre>",
             f"<p>fills {len(fills)} (maker {maker}), fees {fee:.4f}</p>",
             "<h2>Equity</h2>" + _svg(eq),
             "<h2>Why - decision counts</h2>" + _table([{"action": a, "count": c} for a, c in counts.most_common()], ["action", "count"]),
             "<h2>Why - reason codes</h2>" + _table([{"action": a, "code": c, "count": n} for (a, c), n in codes.most_common(40)], ["action", "code", "count"]),
             "<h2>Recent decisions (placed / filled / cancelled / vetoed)</h2>" +
             _table([{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items() if k not in ("ts", "stream", "component", "run_id")} for r in why],
                    sorted({k for r in why for k in r if k not in ("ts", "stream", "component", "run_id")})[:14] or ["action"]),
             "<h2>Last fills</h2>" + _table(fills[-50:], ["ts", "side", "px", "qty", "maker", "fee", "client_order_id"])]
    out = out or config.subdir("reports") / f"run-{name}.html"
    out.write_text("<html><meta charset=utf-8><body style='font-family:sans-serif'>" + "\n".join(parts) + "</body></html>", encoding="utf-8")
    return out


def cmd_report(a) -> int:
    print(f"report -> {build_report(a.name, Path(a.out) if a.out else None)}")
    return 0


def register(sub) -> None:
    s = sub.add_parser("report", help="HTML report for a paper or replay run")
    s.add_argument("--name", default="paper")
    s.add_argument("--out")
    s.set_defaults(fn=cmd_report)
