"""hft replay <dataset_id> : backtest a strategy on a dataset with full decision logging; saved under var/runs/<name>."""
from __future__ import annotations

import json
import time
from dataclasses import replace

from hft.core import config
from hft.obs.logs import set_run_id
from hft.research import evaluate as EV
from hft.risk.engine import RiskEngine
from hft.paper.engine import paper_risk_config
from hft.sim.runner import run_strategy
from hft.store.catalog import Catalog


def run_replay(dataset_id: int, *, strategy: str = "glft", queue: str = "risk_adverse", capital: float = 1000.0,
               name: str | None = None) -> dict:
    name = name or f"replay-{dataset_id}-{strategy}-{queue}-{int(time.time())}"
    d = config.subdir("runs", name)
    ev = Catalog().load_dataset(dataset_id)
    cfg = replace(EV._base_cfg(queue), start_balance=capital)
    set_run_id(name)
    risk = RiskEngine(paper_risk_config(capital), d / "risk.json")
    res = run_strategy(ev, EV.STRATEGIES[strategy](), cfg, risk=risk, run_id=name)
    with open(d / "fills.jsonl", "w", encoding="utf-8") as f:
        for x in res.fills:
            f.write(json.dumps(x.to_dict(), default=float) + "\n")
    with open(d / "equity.jsonl", "w", encoding="utf-8") as f:
        for ts, eq, pos, mid in res.equity:
            f.write(json.dumps({"ts": ts, "equity": eq, "position": pos, "mid": mid, "pnl": eq - capital}) + "\n")
    with open(d / "decisions.jsonl", "w", encoding="utf-8") as f:
        for x in res.decisions:
            f.write(json.dumps(x, default=str) + "\n")
    summ = {**res.summary(), "name": name, "dataset_id": dataset_id, "strategy": strategy, "queue": queue,
            "capital": capital, "dir": str(d)}
    (d / "summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    return summ


def cmd_replay(a) -> int:
    s = run_replay(a.dataset_id, strategy=a.strategy, queue=a.queue, capital=a.capital, name=a.name)
    print(f"replay '{s['name']}': ticks={s['ticks']} fills={s['fills']} decisions={s['decisions']} vetoes={s['vetoes']}")
    print(f"  pnl={s['pnl']:+.4f} end_equity={s['end_equity']:.2f} position={s['position']:.4f} halted={s['oms_halted']}")
    print(f"  saved: {s['dir']}\n  export: hft export fills --name {s['name']} | hft report --name {s['name']}")
    return 0


def register(sub) -> None:
    s = sub.add_parser("replay", help="backtest a strategy on a dataset (decision-logged, exportable)")
    s.add_argument("dataset_id", type=int)
    s.add_argument("--strategy", default="glft", choices=sorted(EV.STRATEGIES))
    s.add_argument("--queue", default="risk_adverse")
    s.add_argument("--capital", type=float, default=1000.0)
    s.add_argument("--name")
    s.set_defaults(fn=cmd_replay)
