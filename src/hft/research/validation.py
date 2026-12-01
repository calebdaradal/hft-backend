"""Significance layer (spec §11.3): observation model OBS-1..9, dependence-robust inference, PSR/DSR, PBO/CSCV,
sensitivity plateau, reality check, block permutation and the G2 decision. Implemented from scratch (numpy only);
verified against hand-computed references in tests/test_phase5.py."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from ..core.hashing import hash_obj, rng as _rng

ND = NormalDist()
EULER_GAMMA = 0.5772156649015329


class PerFillRejected(ValueError):
    """VA-10/VA-11: per-fill statistics are diagnostics only; a gate decision needs a declared primary unit."""


class DeclarationError(ValueError):
    pass


# ============================================================================================ primary unit
@dataclass
class PrimarySeries:
    unit: str                       # "bucket" | "episode"
    values: np.ndarray              # net PnL per bucket / episode (currency or fraction)
    horizon_ns: int                 # longest markout / holding horizon h
    delta_ns: int | None = None     # bucket width (bucket unit)
    times_ns: np.ndarray | None = None   # episode end times (episode unit)

    def __post_init__(self):
        if self.unit not in ("bucket", "episode"):
            raise PerFillRejected(f"unit {self.unit!r} is not a primary unit")
        self.values = np.asarray(self.values, dtype=float)
        if self.unit == "bucket" and not self.delta_ns:
            raise ValueError("bucket series needs delta_ns")
        if self.unit == "episode" and self.times_ns is None:
            raise ValueError("episode series needs times_ns")


def bucketize(times_ns, values, t0: int, t1: int, delta_ns: int) -> np.ndarray:
    """Sum of `values` per fixed-width bucket; empty buckets are zeros (they are observations, not gaps)."""
    n = int(math.ceil((t1 - t0) / delta_ns))
    out = np.zeros(n)
    t = np.asarray(times_ns, dtype=np.int64)
    k = (t - t0) // delta_ns
    m = (k >= 0) & (k < n)
    np.add.at(out, k[m], np.asarray(values, dtype=float)[m])
    return out


def bucket_from_equity(equity, t0: int, t1: int, delta_ns: int, start_equity: float | None = None) -> np.ndarray:
    """Per-bucket net PnL from an equity curve [(ts, equity, ...)]: equity at each bucket edge (last sample <= edge)
    differenced. Equity already includes fees, funding and unrealised PnL."""
    ts = np.array([e[0] for e in equity], dtype=np.int64)
    eq = np.array([e[1] for e in equity], dtype=float)
    n = int(math.ceil((t1 - t0) / delta_ns))
    edges = t0 + delta_ns * np.arange(n + 1, dtype=np.int64)
    idx = np.searchsorted(ts, edges, side="right") - 1
    base = eq[0] if start_equity is None else start_equity
    vals = np.where(idx >= 0, eq[np.clip(idx, 0, None)], base)
    return np.diff(vals)


# ============================================================================================ dependence
def _acov(x: np.ndarray, maxlag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    n = len(x)
    maxlag = min(maxlag, n - 1)
    f = np.fft.rfft(x, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: maxlag + 1] / n
    return ac


def integrated_tau(x, c: float = 5.0) -> float:
    """Integrated autocorrelation time, Sokal automatic windowing; clipped to >= 1."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    ac = _acov(x, n // 2)
    if ac[0] <= 0:
        return 1.0
    rho = ac / ac[0]
    tau = 1.0
    for m in range(1, len(rho)):
        tau = 1.0 + 2.0 * float(np.sum(rho[1: m + 1]))
        if m >= c * tau:
            break
    return max(1.0, tau)


def n_eff(x) -> float:
    n = len(x)
    return float(n / integrated_tau(x))


def hac_se(x, L: int) -> float:
    """Bartlett HAC standard error of the mean for a regular series, lag L, weights 1 - l/(L+1)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    ac = _acov(x, L)
    v = ac[0] + 2.0 * sum((1.0 - l / (L + 1.0)) * ac[l] for l in range(1, min(L, n - 1) + 1))
    return float(math.sqrt(max(v, 0.0) / n))


def hac_time_se(times_ns, x, B_ns: float) -> float:
    """Time-kernel HAC SE of the mean for irregular arrivals: weight max(0, 1 - |ti-tj|/B) on products of
    demeaned observations (OBS-3). The ordinal lag is not used."""
    t = np.asarray(times_ns, dtype=np.int64)
    order = np.argsort(t, kind="stable")
    t = t[order]
    e = np.asarray(x, dtype=float)[order]
    e = e - e.mean()
    n = len(e)
    lo = np.searchsorted(t, t - B_ns, side="right")
    hi = np.searchsorted(t, t + B_ns, side="left")
    tot = 0.0
    for i in range(n):
        j = slice(lo[i], hi[i])
        w = 1.0 - np.abs(t[j] - t[i]) / B_ns
        tot += float(e[i] * np.dot(w, e[j]))
    return float(math.sqrt(max(tot, 0.0)) / n)


def b_auto_lags(x) -> int:
    """Politis-White style flat-top lag estimate from the demeaned autocorrelation structure (never the mean)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 20:
        return 1
    kn = max(5, int(math.ceil(math.sqrt(math.log10(n)))))
    ac = _acov(x, min(n // 2, 200))
    if ac[0] <= 0:
        return 1
    rho = np.abs(ac / ac[0])
    thr = 2.0 * math.sqrt(math.log10(n) / n)
    m_hat = 0
    for m in range(0, len(rho) - kn):
        if np.all(rho[m + 1: m + 1 + kn] < thr):
            m_hat = m
            break
    else:
        m_hat = len(rho) - kn - 1
    return max(1, m_hat)


def select_block(x, delta_ns: int, horizon_ns: int) -> tuple[float, float]:
    """(B_auto_ns, T_b_ns): data-driven dependence time and block length, never below the markout horizon."""
    b_auto = b_auto_lags(x) * float(delta_ns)
    return b_auto, max(float(horizon_ns), b_auto)


def block_bootstrap_means(x, block_len: int, n_boot: int, seed: int, stream: str = "bootstrap") -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    b = max(1, min(int(block_len), n))
    nb = int(math.ceil(n / b))
    g = _rng(seed, stream)
    out = np.empty(n_boot)
    chunk = max(1, int(2_000_000 // max(1, nb * b)))
    ar = np.arange(b)
    for s in range(0, n_boot, chunk):
        m = min(chunk, n_boot - s)
        starts = g.integers(0, n, size=(m, nb))
        idx = ((starts[:, :, None] + ar[None, None, :]) % n).reshape(m, nb * b)[:, :n]
        out[s: s + m] = x[idx].mean(axis=1)
    return out


def block_bootstrap_ci(x, block_len: int, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    m = block_bootstrap_means(x, block_len, n_boot, seed)
    return float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))


def naive_mean_ci(x, alpha: float = 0.05):
    """Diagnostic only (i.i.d. assumption)."""
    x = np.asarray(x, dtype=float)
    se = x.std(ddof=1) / math.sqrt(len(x))
    z = ND.inv_cdf(1 - alpha / 2)
    return float(x.mean() - z * se), float(x.mean() + z * se)


def overlap_report(times_ns, horizons_ns) -> dict:
    """OBS-2: per markout horizon, the share of fills whose [t, t+h] windows overlap another fill's, and the mean
    number of concurrent windows (including itself)."""
    t = np.sort(np.asarray(times_ns, dtype=np.int64))
    rep = {}
    for h in horizons_ns:
        cnt = np.searchsorted(t, t + h, side="left") - np.searchsorted(t, t - h, side="right")
        rep[int(h)] = {"overlap_fraction": float(np.mean(cnt > 1)) if len(t) else 0.0,
                       "mean_concurrency": float(np.mean(cnt)) if len(t) else 0.0}
    return rep


# ============================================================================================ PSR / DSR
def _moments(x):
    x = np.asarray(x, dtype=float)
    d = x - x.mean()
    m2 = np.mean(d ** 2)
    if m2 <= 0:
        return 0.0, 3.0
    return float(np.mean(d ** 3) / m2 ** 1.5), float(np.mean(d ** 4) / m2 ** 2)


def psr(sr: float, n: float, skew: float, kurt: float, sr_star: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado); `kurt` is raw (non-excess) kurtosis."""
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if den <= 0 or n <= 1:
        return float("nan")
    return ND.cdf((sr - sr_star) * math.sqrt(n - 1.0) / math.sqrt(den))


def expected_max_sr(n_trials: int, sr_var: float) -> float:
    if n_trials <= 1:
        return 0.0
    return math.sqrt(sr_var) * ((1 - EULER_GAMMA) * ND.inv_cdf(1 - 1.0 / n_trials)
                                + EULER_GAMMA * ND.inv_cdf(1 - 1.0 / (n_trials * math.e)))


def sharpe(x) -> float:
    x = np.asarray(x, dtype=float)
    sd = x.std(ddof=1)
    return float(x.mean() / sd) if sd > 0 else 0.0


def dsr(x, n_trials: int, *, neff: float | None = None, trial_sr_var: float | None = None) -> dict:
    """Deflated Sharpe ratio on an autocorrelation-adjusted sample size. `n_trials` comes from the registry (RE-2).
    Without a measured cross-trial variance the null variance 1/(n-1) of the SR estimator is used."""
    x = np.asarray(x, dtype=float)
    n = neff if neff is not None else float(len(x))
    sk, ku = _moments(x)
    sr = sharpe(x)
    var = trial_sr_var if trial_sr_var is not None else 1.0 / max(n - 1.0, 1.0)
    star = expected_max_sr(int(n_trials), var)
    return {"sr": sr, "sr_star": star, "psr0": psr(sr, n, sk, ku, 0.0), "dsr": psr(sr, n, sk, ku, star),
            "n_used": n, "skew": sk, "kurt": ku, "n_trials": int(n_trials)}


def min_track_record_length(sr: float, skew: float, kurt: float, sr_star: float = 0.0, alpha: float = 0.05) -> float:
    if sr <= sr_star:
        return float("inf")
    den = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    return 1.0 + den * (ND.inv_cdf(1 - alpha) / (sr - sr_star)) ** 2


# ============================================================================================ PBO / RC / permutation
def pbo_cscv(M, n_splits: int = 16, max_combos: int = 1000, seed: int = 0) -> dict:
    """Probability of backtest overfitting (combinatorially symmetric CV). M: (T, S) returns for S candidates."""
    M = np.asarray(M, dtype=float)
    T, S = M.shape
    n_splits = max(2, n_splits - (n_splits % 2))
    edges = np.linspace(0, T, n_splits + 1).astype(int)
    cnt = np.array([edges[i + 1] - edges[i] for i in range(n_splits)], dtype=float)
    s1 = np.stack([M[edges[i]: edges[i + 1]].sum(0) for i in range(n_splits)])
    s2 = np.stack([(M[edges[i]: edges[i + 1]] ** 2).sum(0) for i in range(n_splits)])
    combos = list(itertools.combinations(range(n_splits), n_splits // 2))
    if len(combos) > max_combos:
        sel = _rng(seed, "pbo").choice(len(combos), size=max_combos, replace=False)
        combos = [combos[i] for i in sorted(sel)]

    def sr(idx):
        n = cnt[list(idx)].sum()
        a, b = s1[list(idx)].sum(0), s2[list(idx)].sum(0)
        mean = a / n
        var = np.maximum(b / n - mean ** 2, 1e-18)
        return mean / np.sqrt(var)

    lam = []
    allb = set(range(n_splits))
    for c in combos:
        is_sr, oos_sr = sr(c), sr(sorted(allb - set(c)))
        best = int(np.argmax(is_sr))
        rank = 1 + int(np.sum(oos_sr < oos_sr[best])) + 0.5 * (int(np.sum(oos_sr == oos_sr[best])) - 1)
        w = rank / (S + 1.0)
        lam.append(math.log(w / (1.0 - w)))
    lam = np.array(lam)
    return {"pbo": float(np.mean(lam <= 0)), "n_combos": len(combos), "logits": lam}


def reality_check(D, block_len: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """White's Reality Check on excess returns D: (T, S) vs a benchmark."""
    D = np.asarray(D, dtype=float)
    T, S = D.shape
    mu = D.mean(0)
    v = math.sqrt(T) * float(mu.max())
    b = max(1, min(block_len, T))
    nb = int(math.ceil(T / b))
    g = _rng(seed, "rc")
    ar = np.arange(b)
    exceed = 0
    for _ in range(n_boot):
        idx = ((g.integers(0, T, size=nb)[:, None] + ar[None, :]) % T).reshape(-1)[:T]
        vs = math.sqrt(T) * float((D[idx].mean(0) - mu).max())
        exceed += vs >= v
    return {"stat": v, "p_value": (1 + exceed) / (1 + n_boot)}


def block_sign_flip_pvalue(x, block_len: int, n_perm: int = 2000, seed: int = 0) -> float:
    """Block-level sign-flip test of zero mean (blocks preserve short-range dependence)."""
    x = np.asarray(x, dtype=float)
    starts = np.arange(0, len(x), max(1, block_len))
    bs = np.add.reduceat(x, starts)
    obs = abs(bs.sum())
    g = _rng(seed, "signflip")
    signs = g.choice([-1.0, 1.0], size=(n_perm, len(bs)))
    perm = np.abs(signs @ bs)
    return float((1 + np.sum(perm >= obs - 1e-12)) / (1 + n_perm))


# ============================================================================================ sensitivity (W8 / VA-4)
def sensitivity_plateau(scores, min_ratio: float = 0.5, min_frac: float = 0.75) -> dict:
    """The chosen (best) point must sit on a plateau: at least `min_frac` of its axis-adjacent neighbours score
    >= min_ratio * best and the neighbour median is positive. A one-point spike fails."""
    s = np.asarray(scores, dtype=float)
    best_idx = np.unravel_index(int(np.argmax(s)), s.shape)
    best = float(s[best_idx])
    nbrs = []
    for ax in range(s.ndim):
        for d in (-1, 1):
            j = list(best_idx)
            j[ax] += d
            if 0 <= j[ax] < s.shape[ax]:
                nbrs.append(float(s[tuple(j)]))
    if not nbrs:
        return {"ok": None, "reason": "no neighbours"}
    frac = float(np.mean([v >= min_ratio * best for v in nbrs]))
    ok = best > 0 and frac >= min_frac and float(np.median(nbrs)) > 0
    return {"ok": bool(ok), "best": best, "neighbours": nbrs, "frac_ok": frac}


# ============================================================================================ G2
@dataclass(frozen=True)
class G2Config:
    alpha: float = 0.05
    dsr_min: float = 0.95
    min_obs: int = 30
    min_neff: float = 10.0
    n_boot: int = 1000
    block_mults: tuple = (1, 2, 4)
    delta_mults: tuple = (1, 2, 4)


def declare_primary(reg, subject: str, *, unit: str, delta_ns: int | None, horizon_ns: int,
                    extra: dict | None = None) -> str:
    """Pre-evaluation record (VA-11): primary unit, bucket width and horizon are fixed before results exist."""
    return reg.declare(subject, {"unit": unit, "delta_ns": delta_ns, "horizon_ns": horizon_ns, **(extra or {})})


def verify_declaration(reg, subject: str, series: PrimarySeries, expected_hash: str | None = None) -> str:
    import json
    try:
        decl, h = reg.declaration(subject)
    except KeyError as e:
        raise DeclarationError(str(e)) from None
    if hash_obj(decl) != h:
        raise DeclarationError("pre-evaluation record was modified after it was written")
    if expected_hash is not None and expected_hash != h:
        raise DeclarationError("pre-evaluation record hash differs from the one recorded with the results")
    if (decl["unit"], decl.get("delta_ns"), decl["horizon_ns"]) != (series.unit, series.delta_ns, series.horizon_ns):
        raise DeclarationError(f"series ({series.unit}, {series.delta_ns}, {series.horizon_ns}) differs from the "
                               f"declaration {decl}")
    return h


def _variant(x: np.ndarray, times, delta_ns, T_b_ns: float, h: int, cfg: G2Config, seed: int) -> dict:
    n = len(x)
    mean = float(x.mean())
    neff = n_eff(x)
    z = ND.inv_cdf(1 - cfg.alpha / 2)
    if times is None:
        L = max(1, int(math.ceil(T_b_ns / delta_ns)))
        se_hac = hac_se(x, L)
        blk = L
    else:
        se_hac = hac_time_se(times, x, T_b_ns)
        gap = float(np.median(np.diff(np.sort(times)))) if n > 1 else 1.0
        blk = max(1, int(math.ceil(T_b_ns / max(gap, 1.0))))
    se_neff = float(x.std(ddof=1) / math.sqrt(max(neff, 1.0)))
    se = max(se_hac, se_neff)
    lo_boot, hi_boot = block_bootstrap_ci(x, blk, cfg.n_boot, cfg.alpha, seed)
    ci_hac = (mean - z * se, mean + z * se)
    ok = mean > 0 and ci_hac[0] > 0 and lo_boot > 0
    return {"T_b_ns": T_b_ns, "block_obs": blk, "se_hac": se_hac, "se_neff": se_neff, "se": se,
            "ci_hac": ci_hac, "ci_boot": (lo_boot, hi_boot), "ci_excludes_zero": bool(ok)}


def evaluate_g2(series: PrimarySeries, *, n_trials: int, cfg: G2Config = G2Config(), reg=None,
                subject: str | None = None, expected_hash: str | None = None, seed: int = 0) -> dict:
    """G2 decision on the declared primary unit: PASS | FAIL | UNSTABLE | INSUFFICIENT."""
    if not isinstance(series, PrimarySeries):
        raise PerFillRejected("G2 needs a PrimarySeries (bucket/episode); per-fill input is diagnostics only")
    decl_hash = None
    if reg is not None:
        decl_hash = verify_declaration(reg, subject or "", series, expected_hash)
    x = series.values
    n = len(x)
    out: dict = {"unit": series.unit, "n": n, "mean": float(x.mean()) if n else 0.0, "decl_hash": decl_hash}
    if n < cfg.min_obs:
        return {**out, "verdict": "INSUFFICIENT", "reason": f"n={n} < min_obs={cfg.min_obs}"}
    if float(np.ptp(x)) == 0.0:
        return {**out, "verdict": "FAIL", "reason": "degenerate series (constant PnL / no activity): no evidence"}
    neff = n_eff(x)
    out["n_eff"] = neff
    if neff < cfg.min_neff:
        return {**out, "verdict": "INSUFFICIENT", "reason": f"N_eff={neff:.1f} < {cfg.min_neff}"}
    h = series.horizon_ns
    delta = series.delta_ns or 1
    b_auto, T_b = select_block(x, delta, h) if series.unit == "bucket" else (
        b_auto_lags(x) * float(np.median(np.diff(np.sort(series.times_ns)))), h)
    T_b = max(T_b, float(h), b_auto)
    out.update({"B_auto_ns": b_auto, "T_b_ns": T_b})
    mults = [m for m in cfg.block_mults] + ([0.5] if 0.5 * T_b >= h else [])
    variants = {str(m): _variant(x, series.times_ns, series.delta_ns, m * T_b, h, cfg, seed) for m in mults}
    d = dsr(x, n_trials, neff=neff)
    out.update({"variants": variants, "dsr": d, "psr0": d["psr0"]})
    flags = {m: v["ci_excludes_zero"] for m, v in variants.items()}
    out["stable"] = len(set(flags.values())) == 1
    dsr_ok = d["dsr"] >= cfg.dsr_min
    out["dsr_ok"] = bool(dsr_ok)
    if not out["stable"]:
        out["verdict"], out["reason"] = "UNSTABLE", f"CI decision flips across block lengths: {flags}"
    elif all(flags.values()) and dsr_ok:
        out["verdict"], out["reason"] = "PASS", "CI excludes zero on N_eff and DSR above threshold"
    else:
        out["verdict"] = "FAIL"
        out["reason"] = ("CI includes zero" if not all(flags.values()) else f"DSR {d['dsr']:.3f} < {cfg.dsr_min}")
    return out


def evaluate_g2_events(times_ns, values, t0: int, t1: int, *, delta_ns: int, horizon_ns: int, n_trials: int,
                       cfg: G2Config = G2Config(), reg=None, subject: str | None = None, seed: int = 0) -> dict:
    """Bucketise fill-level net PnL at the declared Delta, evaluate G2, then re-evaluate on the Delta grid; a decision
    that flips across Delta is reported UNSTABLE."""
    base = evaluate_g2(PrimarySeries("bucket", bucketize(times_ns, values, t0, t1, delta_ns), horizon_ns, delta_ns),
                       n_trials=n_trials, cfg=cfg, reg=reg, subject=subject, seed=seed)
    grid = {}
    for m in cfg.delta_mults:
        if m == 1:
            continue
        r = evaluate_g2(PrimarySeries("bucket", bucketize(times_ns, values, t0, t1, delta_ns * m), horizon_ns,
                                      delta_ns * m), n_trials=n_trials, cfg=cfg, seed=seed)
        grid[m] = r["verdict"]
    base["delta_grid"] = grid
    decided = {v for v in [base["verdict"], *grid.values()] if v in ("PASS", "FAIL")}
    if len(decided) > 1 and base["verdict"] in ("PASS", "FAIL"):
        base["verdict"], base["reason"] = "UNSTABLE", f"decision flips across Delta grid: {grid}"
    return base
