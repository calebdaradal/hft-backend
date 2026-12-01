"""hft research controls|evaluate|list|show : validation controls and the G0->G3 evaluation of a strategy."""
from __future__ import annotations

import json

from hft.core import config
from hft.research import controls as K
from hft.research import evaluate as E
from hft.research.registry import Registry
from hft.store.catalog import Catalog


def _summary(o: dict) -> str:
    g = o["gates"]
    lines = [f"evaluation {o['eval_id']}  strategy={o['strategy']}  dataset=#{o['dataset_id']} ({o['dataset_tag']})",
             f"OVERALL: {o['overall']}   " + "  ".join(f"{k}={v}" for k, v in g.items()),
             f"data span {o['span_hours']:.2f} h (G3 needs >= {o['hours_needed_for_g3']:.1f} h at this window size)",
             f"trials counted: {o['n_trials']}   impact stress pnl: {o['impact_stress_pnl']}"]
    cap = o["g1"]["capacity"]
    lines.append(f"capacity floor ${cap['capacity_floor']:.0f} (strategy needs ${cap['strategy_max_notional']:.0f}, "
                 f"usable={cap['usable']}, basis={cap['basis']})")
    for q, d in o["per_queue"].items():
        if q == "sensitivity":
            lines.append(f"  sensitivity plateau ok={d['plateau'].get('ok')}")
        elif "pnl" in d:
            lines.append(f"  {q:<12} pnl={d['pnl']:+.4f} fills={d['fills']} G2={d['g2']['verdict']} G3={d['g3']['decision']}")
    if o.get("note"):
        lines.append(f"note: {o['note']}")
    lines.append(f"report: {o.get('report_path')}")
    return "\n".join(lines)


def cmd_research(a) -> int:
    cat = Catalog()
    reg = Registry(cat)
    if a.action == "controls":
        out = K.run_controls(reg, cat, directory=config.subdir("datasets", "controls"))
        print(json.dumps(out, indent=2, default=str))
        ver = K.pipeline_version()
        green = reg.controls_green(ver)
        print(f"controls green at pipeline {ver}: {green}")
        return 0 if green else 1
    if a.action == "evaluate":
        if a.id is None:
            print("usage: hft research evaluate <dataset_id>")
            return 2
        plan = E.EvalPlan(strategy_id=a.strategy, delta_ns=a.delta_s * E.S, horizon_ns=a.delta_s * E.S,
                          window_ns=a.window_s * E.S, sensitivity=not a.no_sensitivity)
        try:
            out = E.evaluate(reg, cat, a.id, plan,
                             progress=lambda m: print(m if m.startswith("@@PROGRESS|") else f"  ... {m}", flush=True))
        except K.StaleControls as e:
            print(f"REFUSED: {e}\nrun: hft research controls")
            return 3
        print(_summary(out))
        return 0
    if a.action == "list":
        for e in reg.all(a.strategy):
            print(f"#{e['exp_id']:<4} {e['name'][:44]:<44} verdict={e['verdict'] or '-':<12} fixture={e['fixture']}")
        return 0
    if a.action == "show":
        p = config.subdir("reports") / f"eval-{a.id}.json" if isinstance(a.id, str) else None
        if p is not None and p.exists():
            print(_summary(json.loads(p.read_text())))
            return 0
        print(f"no report for {a.id}; reports are in {config.subdir('reports')}")
        return 1
    return 1


def register(sub) -> None:
    s = sub.add_parser("research", help="validation controls + G0..G3 evaluation")
    s.add_argument("action", choices=["controls", "evaluate", "list", "show"])
    s.add_argument("id", nargs="?", help="dataset id (evaluate) or eval id (show)")
    s.add_argument("--strategy", default="glft", choices=sorted(E.STRATEGIES))
    s.add_argument("--delta-s", type=int, default=60, help="primary bucket width, seconds")
    s.add_argument("--window-s", type=int, default=3600, help="minimum OOS window, seconds")
    s.add_argument("--no-sensitivity", action="store_true")
    s.set_defaults(fn=_dispatch)


def _dispatch(a) -> int:
    if a.action == "evaluate" and a.id is not None:
        a.id = int(a.id)
    return cmd_research(a)
