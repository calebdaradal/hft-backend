"""Portfolio allocation (spec §12, lite). Inverse-volatility weights from PAST PnL only, with a per-strategy cap, a
cluster cap shrunk by within-cluster correlation (correlated-failure limit), and zero weight for any strategy that has
not passed its gates. Riskfolio-Lib stays an optional later wrapper; this module has no heavy dependency.

Weights are fractions of the risk engine's net-exposure budget (see `RiskEngine.set_weight`); their sum may be < 1
(the remainder is cash)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class PortfolioConfig:
    max_weight: float = 0.5                  # per strategy
    cluster_cap: float = 0.6                 # total weight of one correlated cluster (before the correlation shrink)
    lookback_ns: int = 7 * 86_400 * 10**9
    min_obs: int = 30                        # fewer PnL observations than this -> equal weight among eligible
    method: str = "inverse_vol"              # "inverse_vol" | "equal"
    clusters: dict = field(default_factory=dict)   # name -> [strategy ids]


def _window(t: int, series: tuple, lookback_ns: int) -> np.ndarray:
    ts, pnl = np.asarray(series[0]), np.asarray(series[1], dtype="f8")
    m = (ts <= t) & (ts > t - lookback_ns)               # PF-2: nothing after t is ever read
    return pnl[m]


def _cap_fill(raw: dict, cap: float) -> dict:
    """Water-filling: scale to sum 1, clip at cap, redistribute the excess among uncapped names. Sum may end < 1."""
    w = {k: v for k, v in raw.items() if v > 0}
    if not w:
        return {k: 0.0 for k in raw}
    tot = sum(w.values())
    w = {k: v / tot for k, v in w.items()}
    fixed: dict = {}
    for _ in range(len(w) + 1):
        over = [k for k, v in w.items() if v > cap + 1e-12]
        if not over:
            break
        for k in over:
            fixed[k] = cap
            w.pop(k)
        rest = 1.0 - sum(fixed.values())
        s = sum(w.values())
        if not w or rest <= 0:
            break
        w = {k: v / s * rest for k, v in w.items()}
    out = {**w, **fixed}
    return {k: float(out.get(k, 0.0)) for k in raw}


def cluster_corr(t: int, hist: dict, members: list, lookback_ns: int, step_ns: int = 60 * 10**9) -> float:
    """Mean pairwise correlation of the members' PnL per `step_ns` bucket (past only). 0 if undeterminable."""
    cols = []
    for m in members:
        if m not in hist:
            continue
        ts, pnl = np.asarray(hist[m][0]), np.asarray(hist[m][1], dtype="f8")
        sel = (ts <= t) & (ts > t - lookback_ns)
        if sel.sum() < 2:
            continue
        b = (ts[sel] // step_ns).astype("i8")
        cols.append(dict(zip(*_bucket_sum(b, pnl[sel]))))
    if len(cols) < 2:
        return 0.0
    keys = sorted(set().union(*[c.keys() for c in cols]))
    if len(keys) < 5:
        return 0.0
    m = np.array([[c.get(k, 0.0) for k in keys] for c in cols])
    sd = m.std(axis=1)
    if (sd == 0).any():
        return 0.0
    cc = np.corrcoef(m)
    iu = np.triu_indices(len(cols), 1)
    return float(np.nanmean(cc[iu]))


def _bucket_sum(b: np.ndarray, x: np.ndarray):
    u, inv = np.unique(b, return_inverse=True)
    return u.tolist(), np.bincount(inv, weights=x).tolist()


def allocate(t: int, hist: dict, passed: dict, cfg: PortfolioConfig | None = None) -> dict:
    """Weights per strategy at time `t`.

    hist    sid -> (ts_array, pnl_increment_array)
    passed  sid -> bool: the strategy cleared its gates (PF-3: a failed or unknown strategy gets 0)
    """
    cfg = cfg or PortfolioConfig()
    sids = sorted(set(hist) | set(passed))
    elig = [s for s in sids if passed.get(s, False)]
    raw = {s: 0.0 for s in sids}
    for s in elig:
        x = _window(t, hist[s], cfg.lookback_ns) if s in hist else np.array([])
        sd = float(x.std()) if len(x) >= cfg.min_obs else 0.0
        raw[s] = 1.0 / sd if (cfg.method == "inverse_vol" and sd > 0) else 1.0
    # the pure-equal fallback keeps weights comparable when some names have no usable history
    if elig and cfg.method == "inverse_vol" and any(
            (s not in hist) or len(_window(t, hist[s], cfg.lookback_ns)) < cfg.min_obs for s in elig):
        raw = {s: (1.0 if v > 0 else 0.0) for s, v in raw.items()}
    w = _cap_fill(raw, cfg.max_weight)
    for name, members in cfg.clusters.items():          # PF-4: cluster cap shrinks as members become correlated
        mem = [m for m in members if w.get(m, 0.0) > 0]
        if len(mem) < 2:
            continue
        rho = max(0.0, cluster_corr(t, hist, mem, cfg.lookback_ns))
        n = len(mem)
        n_eff = n / (1.0 + (n - 1) * rho)
        cap = min(cfg.cluster_cap, cfg.max_weight * n_eff)
        tot = sum(w[m] for m in mem)
        if tot > cap + 1e-12:
            for m in mem:
                w[m] *= cap / tot
    return w


def apply_to_risk(weights: dict, risk) -> None:
    for s, v in weights.items():
        risk.set_weight(s, v)


def gate_g4(hist: dict, weights: dict, max_giveback: float = 0.5) -> dict:
    """G4 (portfolio): at least one strategy must carry weight. With several, the weighted PnL must end positive and
    its max drawdown must not exceed `max_giveback` of the peak cumulative profit. With a single strategy G4 is not
    applicable (it passes through on that strategy's own gates)."""
    live = [s for s, v in weights.items() if v > 0]
    if not live:
        return {"pass": False, "status": "FAIL", "reason": "no strategy has weight"}
    if len(live) == 1:
        return {"pass": True, "status": "N/A", "reason": "single strategy: portfolio gate not applicable"}
    n = max(len(hist[s][1]) for s in live)
    tot = np.zeros(n)
    for s in live:
        x = np.asarray(hist[s][1], dtype="f8")
        tot[: len(x)] += weights[s] * x
    cum = np.cumsum(tot)
    dd = float((np.maximum.accumulate(cum) - cum).max()) if n else 0.0
    peak = float(np.maximum.accumulate(cum).max()) if n else 0.0
    ok = cum[-1] > 0 and (peak <= 0 or dd / peak <= max_giveback)
    return {"pass": bool(ok), "status": "PASS" if ok else "FAIL", "pnl": float(cum[-1]), "max_dd": dd, "peak": peak}
