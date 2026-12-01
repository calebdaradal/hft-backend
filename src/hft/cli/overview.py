"""`hft status` overview: datasets, paper runs, latest verdict, readiness."""
from __future__ import annotations

from hft.core import config
from hft.paper import service as SV
from hft.store.catalog import Catalog


def overview() -> None:
    try:
        ds = Catalog().datasets()
    except Exception as e:  # noqa: BLE001
        ds = []
        print(f"datasets: unavailable ({e})")
    print(f"datasets: {len(ds)}")
    for d in ds[-5:]:
        print(f"  #{d['dataset_id']} {d['name']} tag={d.get('tag')} events={d.get('n_events')}")
    pdir = config.subdir("paper")
    for p in sorted(x for x in pdir.iterdir() if x.is_dir()):
        from hft.cli.cmd_paper import print_status

        print_status(p.name)
    v = SV.latest_verdict("glft")
    if v:
        print(f"latest verdict glft: {v['overall']} {v['gates']}  span={v['span_hours']:.2f}h evidence={v['evidence']}")
    r = SV.readiness()
    print("paper trading ready: " + ("YES" if r["ready"] else "NO"))
    for a in r["actions"]:
        print(f"  -> {a}")
