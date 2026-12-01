"""Market-regime labelling (spec §12).

Rule-based and fully causal: features use a trailing window only (RG-1); thresholds are percentiles of the TRAINING
window, then frozen and versioned (RG-7); labels switch only after a dwell time and a hysteresis margin (RG-3); a
scheme is only used if it proves separation / stability / incremental value / coverage, otherwise the caller falls
back to the single-regime baseline (RG-6). Labels are persisted so PnL can be attributed per regime (RG-4).

Regimes: 0 quiet, 1 trending, 2 volatile/toxic, 3 illiquid. Precedence when several apply: illiquid > volatile >
trending > quiet.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from hft.core.hashing import hash_obj

QUIET, TRENDING, VOLATILE, ILLIQUID = 0, 1, 2, 3
NAMES = ("quiet", "trending", "volatile", "illiquid")
SEC = 10**9
FEATURES = ("vol", "er", "spread_bps", "depth")


# ---------------------------------------------------------------------------------------------- features
def features_from_arrays(mid: np.ndarray, spread: np.ndarray, depth: np.ndarray, step_ns: int, window_ns: int) -> dict:
    """Trailing-window features per grid step (step i uses samples <= i only). Warm-up rows are NaN.

    vol         realised volatility of mid log-returns, per sqrt(second)
    er          efficiency ratio |sum r| / sum |r|  (1 = one-directional drift, 0 = pure chop)
    spread_bps  mean spread in bps of mid
    depth       mean top-of-book notional
    """
    mid, spread, depth = (np.asarray(x, dtype="f8") for x in (mid, spread, depth))
    n, w = len(mid), max(2, int(round(window_ns / step_ns)))
    out = {k: np.full(n, np.nan) for k in FEATURES}
    if n < w + 1:
        return out
    r = np.zeros(n)
    r[1:] = np.diff(np.log(mid))
    c = lambda x: np.concatenate([[0.0], np.cumsum(x)])
    s_r, s_r2, s_ar = c(r), c(r * r), c(np.abs(r))
    sp = np.where(mid > 0, spread / mid * 1e4, np.nan)
    s_sp, s_dp = c(np.nan_to_num(sp)), c(np.nan_to_num(depth))
    i = np.arange(w, n)                       # window = steps i-w+1 .. i  (returns r[i-w+1..i])
    lo = i - w + 1
    dt = w * step_ns / SEC
    ssq, sm = s_r2[i + 1] - s_r2[lo], s_r[i + 1] - s_r[lo]
    out["vol"][i] = np.sqrt(np.maximum(ssq - sm * sm / w, 0.0) / dt)      # demeaned: pure drift is 'trending', not 'volatile'
    sar = s_ar[i + 1] - s_ar[lo]
    out["er"][i] = np.where(sar > 0, np.abs(s_r[i + 1] - s_r[lo]) / np.where(sar > 0, sar, 1.0), 0.0)
    out["spread_bps"][i] = (s_sp[i + 1] - s_sp[lo]) / w
    out["depth"][i] = (s_dp[i + 1] - s_dp[lo]) / w
    return out


def features_from_events(events: np.ndarray, t0: int, t1: int, step_ns: int = SEC, window_ns: int = 60 * SEC,
                         depth_levels: int = 5) -> tuple[np.ndarray, dict]:
    """Sample a recorded/synthetic event tape on a local-time grid (via the look-ahead-guarded MarketView)."""
    from hft.strategy.base import MarketView
    view = MarketView(events)
    ts = np.arange(int(t0), int(t1) + 1, int(step_ns), dtype="i8")
    mid, spr, dep = (np.full(len(ts), np.nan) for _ in range(3))
    for k, t in enumerate(ts):
        view.advance(int(t))
        m = view.mid()
        if math.isnan(m):
            continue
        mid[k], spr[k] = m, view.spread()
        top = view.top(depth_levels)
        dep[k] = sum(float(p) * float(q) for side in ("bids", "asks") for p, q in zip(*_pq(top, side)))
    ok = ~np.isnan(mid)                      # forward-fill gaps (causal)
    idx = np.where(ok, np.arange(len(ts)), 0)
    np.maximum.accumulate(idx, out=idx)
    return ts, features_from_arrays(mid[idx], spr[idx], np.where(np.isnan(dep[idx]), 0.0, dep[idx]), step_ns, window_ns)


def _pq(top: dict, side: str):
    d = top.get(side) or top.get(side[:-1]) or {}
    if isinstance(d, dict) and "px" in d:
        return d["px"], d["qty"]
    if isinstance(d, (list, tuple)) and d:
        a = np.asarray(d, dtype="f8")
        return a[:, 0], a[:, 1]
    return [], []


# ---------------------------------------------------------------------------------------------- thresholds
@dataclass(frozen=True)
class Thresholds:
    vol_hi: float
    er_hi: float
    spread_hi: float
    depth_lo: float
    train_start: int
    train_end: int            # features used for the fit must lie in [train_start, train_end]  (RG-7)
    n_fit: int
    pct: tuple = (80.0, 70.0, 80.0, 20.0)
    version: str = "regime-v1"

    @property
    def hash(self) -> str:
        return hash_obj(asdict(self))[:12]


def calibrate(ts: np.ndarray, feats: dict, train_end: int, train_start: int | None = None,
              pct: tuple = (80.0, 70.0, 80.0, 20.0)) -> Thresholds:
    """Percentile thresholds from the training window ONLY (ts <= train_end). Everything after is ignored."""
    ts = np.asarray(ts)
    lo = ts[0] if train_start is None else train_start
    m = (ts >= lo) & (ts <= train_end)
    for k in FEATURES:
        m &= ~np.isnan(feats[k])
    if m.sum() < 30:
        raise ValueError(f"need >= 30 valid training samples to calibrate, got {int(m.sum())}")
    p = lambda k, q: float(np.percentile(feats[k][m], q))
    return Thresholds(p("vol", pct[0]), p("er", pct[1]), p("spread_bps", pct[2]), p("depth", pct[3]), int(lo),
                      int(train_end), int(m.sum()), tuple(pct))


# ---------------------------------------------------------------------------------------------- classifier
class RegimeClassifier:
    """Online classifier. Hysteresis: a regime is entered only when the feature clears its threshold by `margin`,
    left only when it falls `margin` back inside, and any switch needs `dwell_ns` of persistence (RG-3)."""

    def __init__(self, th: Thresholds, dwell_ns: int = 5 * SEC, margin: float = 0.10):
        self.th, self.dwell_ns, self.margin = th, int(dwell_ns), margin
        self.state = QUIET
        self._cand: int | None = None
        self._cand_since = 0

    def _raw(self, f: dict, cur: int) -> int:
        m, th = self.margin, self.th
        up = lambda owner: (1 - m) if cur == owner else (1 + m)       # >= type conditions
        dn = (1 + m) if cur == ILLIQUID else (1 - m)                   # <= type condition
        if f["depth"] <= th.depth_lo * dn or f["spread_bps"] >= th.spread_hi * up(ILLIQUID):
            return ILLIQUID
        if f["vol"] >= th.vol_hi * up(VOLATILE):
            return VOLATILE
        if f["er"] >= min(th.er_hi * up(TRENDING), 0.999):                # er is bounded by 1: keep it reachable
            return TRENDING
        return QUIET

    def update(self, t: int, f: dict) -> int:
        if any(math.isnan(f[k]) for k in FEATURES):
            return self.state
        raw = self._raw(f, self.state)
        if raw == self.state:
            self._cand = None
        elif raw != self._cand:
            self._cand, self._cand_since = raw, t
        if self._cand is not None and t - self._cand_since >= self.dwell_ns:
            self.state, self._cand = self._cand, None
        return self.state

    def label_series(self, ts: np.ndarray, feats: dict) -> np.ndarray:
        out = np.empty(len(ts), dtype="i1")
        for i, t in enumerate(ts):
            out[i] = self.update(int(t), {k: feats[k][i] for k in FEATURES})
        return out


# ---------------------------------------------------------------------------------------------- attribution
def attribute(label_ts: np.ndarray, labels: np.ndarray, event_ts: np.ndarray, pnl: np.ndarray) -> dict:
    """Per-regime PnL. Each PnL increment takes the label in force at its timestamp; sums to the total (RG-4)."""
    label_ts, labels = np.asarray(label_ts), np.asarray(labels)
    idx = np.clip(np.searchsorted(label_ts, np.asarray(event_ts), "right") - 1, 0, len(labels) - 1)
    pnl = np.asarray(pnl, dtype="f8")
    return {NAMES[r]: float(pnl[labels[idx] == r].sum()) for r in range(4)}


# ---------------------------------------------------------------------------------------------- validity
@dataclass
class Verdict:
    valid: bool
    reasons: list
    stats: dict

    def to_dict(self) -> dict:
        return {"valid": self.valid, "reasons": self.reasons, "stats": self.stats}


def _between_var(y: np.ndarray, lab: np.ndarray) -> float:
    g = y.mean()
    return sum((lab == r).sum() * (y[lab == r].mean() - g) ** 2 for r in np.unique(lab)) / len(y)


def validate_scheme(labels: np.ndarray, outcome: np.ndarray, step_ns: int = SEC, *, min_cov: float = 0.05,
                    min_run_s: float = 20.0, alpha: float = 0.05, min_gain: float = 0.01, n_perm: int = 400,
                    seed: int = 0) -> Verdict:
    """Is the regime scheme worth using? `outcome` is a per-step quantity (e.g. realised |return| or strategy PnL)
    aligned with `labels`. Four tests; any failure -> use the single-regime baseline (RG-6).

    coverage    >= 2 regimes each holding >= min_cov of the time
    stability   mean run length >= min_run_s
    separation  circular-shift permutation test on the between-regime variance of the outcome mean (keeps the
                autocorrelation of both series, so stationary noise cannot pass)
    incremental out-of-sample: per-regime means fitted on the first half reduce the SSE on the second half by >= min_gain
    """
    lab, y = np.asarray(labels), np.asarray(outcome, dtype="f8")
    ok = ~np.isnan(y)
    lab, y = lab[ok], y[ok]
    n = len(y)
    reasons, st = [], {"n": n}
    if n < 100:
        return Verdict(False, ["insufficient_samples"], st)
    shares = {NAMES[int(r)]: float((lab == r).mean()) for r in np.unique(lab)}
    st["shares"] = shares
    if sum(v >= min_cov for v in shares.values()) < 2:
        reasons.append("coverage")
    runs = 1 + int((lab[1:] != lab[:-1]).sum())
    st["mean_run_s"] = n * step_ns / SEC / runs
    if st["mean_run_s"] < min_run_s:
        reasons.append("stability")
    obs = _between_var(y, lab)
    rs = np.random.default_rng(seed)
    null = np.array([_between_var(y, np.roll(lab, int(rs.integers(n // 10, n - n // 10)))) for _ in range(n_perm)])
    st["p_sep"] = float((1 + (null >= obs).sum()) / (1 + n_perm))
    if st["p_sep"] > alpha:
        reasons.append("separation")
    h = n // 2
    mu_g, sse0, sse1 = y[:h].mean(), 0.0, 0.0
    for r in np.unique(lab[h:]):
        sel = lab[:h] == r
        mu_r = y[:h][sel].mean() if sel.sum() >= 5 else mu_g
        yy = y[h:][lab[h:] == r]
        sse0 += float(((yy - mu_g) ** 2).sum())
        sse1 += float(((yy - mu_r) ** 2).sum())
    st["oos_gain"] = 1 - sse1 / sse0 if sse0 > 0 else 0.0
    if st["oos_gain"] < min_gain:
        reasons.append("incremental_value")
    return Verdict(not reasons, reasons, st)


def effective_labels(labels: np.ndarray, verdict: Verdict) -> np.ndarray:
    """A scheme that failed validation reverts to the single-regime baseline."""
    return np.asarray(labels) if verdict.valid else np.zeros(len(labels), dtype="i1")


# ---------------------------------------------------------------------------------------------- drift / persistence
def needs_recalibration(th: Thresholds, feats: dict, tol: float = 2.0) -> bool:
    """True if the share of 'volatile' samples under frozen thresholds is >= tol x its expected (100-pct)/100 share."""
    v = feats["vol"][~np.isnan(feats["vol"])]
    if len(v) < 30:
        return False
    return float((v >= th.vol_hi).mean()) >= tol * (100 - th.pct[0]) / 100


def save_labels(path: str | Path, ts: np.ndarray, labels: np.ndarray, th: Thresholds, verdict: Verdict | None = None) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, ts=np.asarray(ts, dtype="i8"), labels=np.asarray(labels, dtype="i1"),
                        meta=np.array(json.dumps({"thresholds": asdict(th), "hash": th.hash,
                                                  "verdict": verdict.to_dict() if verdict else None})))
    return p


def load_labels(path: str | Path) -> tuple[np.ndarray, np.ndarray, dict]:
    z = np.load(Path(path), allow_pickle=False)
    return z["ts"], z["labels"], json.loads(str(z["meta"]))
