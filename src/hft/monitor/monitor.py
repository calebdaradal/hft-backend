"""Phase 8 live-degradation monitor (spec §14, DG-1..9).

Per-trade net PnL is standardised against the strategy's validated profile and fed to four detectors
(CUSUM, Page-Hinkley, rolling z, SPRT). Escalation: alert -> probation (weight 0) -> paused (risk rejects
opening intents) -> halted (strategy kill, manual reset). Reactivation is NEVER automatic: only
`Monitor.requalify(passed=True, note=...)` returns a strategy to active.
"""
from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ..core.accounting import Ledger
from ..obs.logs import get_logger

LEVELS = ("active", "alert", "probation", "paused", "halted")
ZCLIP = 4.0                                   # one bad trade can never contribute more than 4 sigma (DG-5)


# ---------------------------------------------------------------------------------------------- profile
def neff_inflation(x) -> float:
    """Variance inflation 1 + 2*sum(rho_k) (initial positive sequence). N_eff = n / inflation. >= 1."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 8:
        return 1.0
    x = x - x.mean()
    v = float((x * x).mean())
    if v <= 0:
        return 1.0
    s = 0.0
    for k in range(1, min(n // 3, 50)):
        r = float((x[:-k] * x[k:]).mean()) / v
        if r <= 0.0:
            break
        s += r
    return max(1.0, 1.0 + 2.0 * s)


@dataclass
class Profile:
    """Validated per-strategy performance profile (what 'healthy' looks like)."""
    strategy_id: str
    mean: float
    std: float
    inflation: float            # N_eff variance inflation
    n: int
    trades_per_hour: float
    win_rate: float
    source: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        return cls(**d)

    def save(self, path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        os.replace(tmp, p)

    @classmethod
    def load(cls, path) -> "Profile":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def build_profile(strategy_id: str, pnl, duration_ns: float, source: str = "") -> Profile:
    x = np.asarray(pnl, float)
    if len(x) < 10:
        raise ValueError("a validated profile needs at least 10 trades")
    sd = float(x.std(ddof=1))
    hours = max(duration_ns / 3.6e12, 1e-9)
    return Profile(strategy_id, float(x.mean()), max(sd, 1e-12), neff_inflation(x), len(x),
                   len(x) / hours, float((x > 0).mean()), source)


def window_trades(profile: Profile, target_neff: int = 30, lo: int = 20, hi: int = 2000) -> int:
    """DG-8/9: window in TRADES so that it holds `target_neff` effective samples. Autocorrelated PnL -> longer."""
    return int(min(hi, max(lo, math.ceil(target_neff * profile.inflation))))


def window_seconds(profile: Profile, **kw) -> float:
    """Same window expressed in time: scales inversely with the trade rate (100x rate -> 100x shorter)."""
    return window_trades(profile, **kw) / max(profile.trades_per_hour, 1e-9) * 3600.0


# ---------------------------------------------------------------------------------------------- detectors
class Cusum:
    """One-sided (downward) CUSUM on standardised PnL."""
    name = "cusum"

    def __init__(self, k: float = 0.5, h: float = 8.0, infl: float = 1.0):
        self.k, self.h, self.s = k, h * math.sqrt(infl), 0.0

    def update(self, z: float) -> bool:
        self.s = max(0.0, self.s - z - self.k)
        if self.s > self.h:
            self.s = 0.0
            return True
        return False

    def to_state(self): return {"s": self.s}
    def from_state(self, d): self.s = d.get("s", 0.0)


class PageHinkley:
    name = "page_hinkley"

    def __init__(self, delta: float = 0.25, lam: float = 10.0, infl: float = 1.0):
        self.delta, self.lam, self.c, self.mx = delta, lam * math.sqrt(infl), 0.0, 0.0

    def update(self, z: float) -> bool:
        self.c += z + self.delta
        self.mx = max(self.mx, self.c)
        if self.mx - self.c > self.lam:
            self.c = self.mx = 0.0
            return True
        return False

    def to_state(self): return {"c": self.c, "mx": self.mx}
    def from_state(self, d): self.c, self.mx = d.get("c", 0.0), d.get("mx", 0.0)


class RollingZ:
    name = "rolling_z"

    def __init__(self, n: int = 30, thr: float = 3.0, infl: float = 1.0):
        self.n, self.thr, self.infl = n, thr, infl
        self.buf: deque = deque(maxlen=n)
        self.last = 0.0

    def update(self, z: float) -> bool:
        self.buf.append(z)
        if len(self.buf) < self.n:
            return False
        self.last = float(np.mean(self.buf)) * math.sqrt(self.n / self.infl)
        return self.last < -self.thr

    def to_state(self): return {"buf": list(self.buf)}
    def from_state(self, d): self.buf = deque(d.get("buf", []), maxlen=self.n)


class Sprt:
    """Gaussian SPRT: H0 mean z = 0 vs H1 mean z = -d. Accepting H1 = alarm; accepting H0 restarts."""
    name = "sprt"

    def __init__(self, d: float = 0.5, alpha: float = 0.001, beta: float = 0.2, infl: float = 1.0):
        self.d, self.infl = d, infl
        self.up, self.lo, self.llr = math.log((1 - beta) / alpha), math.log(beta / (1 - alpha)), 0.0

    def update(self, z: float) -> bool:
        self.llr += (-self.d) * (z + self.d / 2.0) / self.infl
        if self.llr >= self.up:
            self.llr = 0.0
            return True
        if self.llr <= self.lo:
            self.llr = 0.0
        return False

    def to_state(self): return {"llr": self.llr}
    def from_state(self, d): self.llr = d.get("llr", 0.0)


# ---------------------------------------------------------------------------------------------- divergence
def fill_divergence(paper: list[dict], replay: list[dict], px_tol_bps: float = 1.0, qty_tol: float = 1e-9) -> dict:
    """PA-3: compare paper fills with a simulator replay of the same period (matched by client order id)."""
    def key(f): return f.get("client_order_id") or f.get("coid") or f.get("order_id")

    def sgn(f):
        s = f["side"]
        return 1 if s in ("BUY", 1, "buy") else -1
    rp = {}
    for f in replay:
        rp.setdefault(key(f), []).append(f)
    matched = 0
    px_bad = 0
    for f in paper:
        c = rp.get(key(f))
        if not c:
            continue
        g = c.pop(0)
        if abs(g["qty"] - f["qty"]) <= qty_tol and sgn(g) == sgn(f):
            matched += 1
            if abs(g["px"] - f["px"]) / max(f["px"], 1e-12) * 1e4 > px_tol_bps:
                px_bad += 1
    n = max(len(paper), len(replay), 1)

    def net(fs): return sum(sgn(f) * f["qty"] for f in fs)
    return {"n_paper": len(paper), "n_replay": len(replay), "matched": matched, "matched_frac": matched / n,
            "px_mismatch": px_bad, "net_pos_diff": net(paper) - net(replay)}


# ---------------------------------------------------------------------------------------------- calibration
def _run_detectors(z: np.ndarray, cfg: "MonitorConfig", infl: float) -> bool:
    ds = [Cusum(cfg.cusum_k, cfg.cusum_h, infl), PageHinkley(cfg.ph_delta, cfg.ph_lam, infl),
          RollingZ(cfg.window, cfg.z_thr, infl), Sprt(cfg.sprt_d, cfg.sprt_alpha, cfg.sprt_beta, infl)]
    for v in z:
        v = max(-ZCLIP, min(ZCLIP, float(v)))
        for d in ds:
            if d.update(v):
                return True
    return False


def block_bootstrap(x: np.ndarray, n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    nb = math.ceil(n / block)
    starts = rng.integers(0, max(1, len(x) - block + 1), nb)
    return np.concatenate([x[s:s + block] for s in starts])[:n]


def false_alarm_rate(profile: Profile, pnl, cfg: "MonitorConfig | None" = None, horizon: int = 200, sims: int = 300,
                     seed: int = 0) -> float:
    """DG-6: probability that ANY detector alarms on healthy (block-bootstrapped) PnL within `horizon` trades."""
    cfg = cfg or MonitorConfig.for_profile(profile)
    x = np.asarray(pnl, float)
    rng = np.random.default_rng(seed)
    block = max(2, int(round(profile.inflation * 2)))
    hits = 0
    for _ in range(sims):
        s = block_bootstrap(x, horizon, block, rng)
        hits += _run_detectors((s - profile.mean) / profile.std, cfg, profile.inflation)
    return hits / sims


def detection_power(profile: Profile, pnl, shift_sigma: float = 1.0, cfg: "MonitorConfig | None" = None,
                    horizon: int = 200, sims: int = 300, seed: int = 1) -> float:
    """DG-7: probability of alarming within `horizon` trades when mean PnL drops by `shift_sigma` standard deviations."""
    cfg = cfg or MonitorConfig.for_profile(profile)
    x = np.asarray(pnl, float)
    rng = np.random.default_rng(seed)
    block = max(2, int(round(profile.inflation * 2)))
    hits = 0
    for _ in range(sims):
        s = block_bootstrap(x, horizon, block, rng) - shift_sigma * profile.std
        hits += _run_detectors((s - profile.mean) / profile.std, cfg, profile.inflation)
    return hits / sims


# ---------------------------------------------------------------------------------------------- monitor
@dataclass
class MonitorConfig:
    cusum_k: float = 0.5
    cusum_h: float = 8.0
    ph_delta: float = 0.25
    ph_lam: float = 10.0
    z_thr: float = 3.0
    sprt_d: float = 0.5
    sprt_alpha: float = 0.001
    sprt_beta: float = 0.2
    window: int = 30
    alert_clear: int = 50          # trades without an alarm before alert -> active
    pause_after: int = 20          # trades on probation with the rolling z still bad -> paused
    divergence_min_match: float = 0.8

    @classmethod
    def for_profile(cls, p: Profile, **kw) -> "MonitorConfig":
        return cls(window=window_trades(p), **kw)


class Monitor:
    def __init__(self, profile: Profile, risk=None, cfg: MonitorConfig | None = None, state_path=None):
        self.p = profile
        self.sid = profile.strategy_id
        self.risk = risk
        self.cfg = cfg or MonitorConfig.for_profile(profile)
        self.log = get_logger("monitor")
        infl = profile.inflation
        c = self.cfg
        self.det = {d.name: d for d in (Cusum(c.cusum_k, c.cusum_h, infl), PageHinkley(c.ph_delta, c.ph_lam, infl),
                                        RollingZ(c.window, c.z_thr, infl), Sprt(c.sprt_d, c.sprt_alpha, c.sprt_beta, infl))}
        self.level = "active"
        self.n = 0
        self.since_alarm = 0
        self.level_trades = 0
        self.alarms: list[dict] = []
        self.history: list[dict] = []
        self._ledger = Ledger(0.0)
        self._last_net = 0.0
        self.state_path = Path(state_path) if state_path else None
        if self.state_path and self.state_path.exists():
            self.from_state(json.loads(self.state_path.read_text(encoding="utf-8")))

    # -- fills -> per-trade pnl
    def on_fill(self, f) -> None:
        """Attach to `oms.on_fill`. A 'trade' is any fill that realises PnL (net of fees)."""
        if f.strategy_id and f.strategy_id != self.sid:
            return
        try:
            self._ledger.apply(f)
        except Exception:
            return
        net = self._ledger.realized_net
        d = net - self._last_net
        self._last_net = net
        if d != 0.0:
            self.observe(f.ts, d)

    # -- core
    def observe(self, ts: int, pnl: float) -> str:
        z = (pnl - self.p.mean) / self.p.std
        z = max(-ZCLIP, min(ZCLIP, z))
        self.n += 1
        self.level_trades += 1
        fired = [n for n, d in self.det.items() if d.update(z)]
        if fired:
            self.since_alarm = 0
            self.alarms.append({"ts": ts, "n": self.n, "detectors": fired, "level": self.level})
            self.log.risk("monitor_alarm", strategy=self.sid, detectors=fired, n=self.n, level=self.level, z=round(z, 3))
        else:
            self.since_alarm += 1
        self._escalate(ts, fired)
        return self.level

    def _escalate(self, ts: int, fired: list[str]) -> None:
        lv = self.level
        if lv == "halted":
            return
        if lv == "active" and fired:
            self._set(ts, "alert", f"alarm {fired}")
            lv = "alert"
        if lv == "alert":
            distinct = {a for r in self.alarms[-3:] for a in r["detectors"]}
            if "cusum" in fired or (len(self.alarms) >= 2 and len(distinct) >= 2):
                self._set(ts, "probation", f"sustained degradation {fired}")
            elif self.since_alarm >= self.cfg.alert_clear:
                self._set(ts, "active", "alert cleared")
        elif lv == "probation":
            rz = self.det["rolling_z"]
            if self.level_trades >= self.cfg.pause_after and (fired or rz.last < -self.cfg.z_thr):
                self._set(ts, "paused", "degradation persists on probation")
        # paused -> only requalify() or halt() can move

    def _set(self, ts: int, level: str, why: str) -> None:
        old, self.level, self.level_trades = self.level, level, 0
        rec = {"ts": ts, "from": old, "to": level, "why": why, "n": self.n}
        self.history.append(rec)
        self.log.risk("monitor_level", strategy=self.sid, frm=old, to=level, why=why, n=self.n)
        r = self.risk
        if r is not None:
            if level in ("probation", "paused"):
                r.set_status(self.sid, level, why)
                r.set_weight(self.sid, 0.0)
            elif level == "halted":
                r.set_status(self.sid, "halted", why)
                r.set_weight(self.sid, 0.0)
                r.kill(f"strategy:{self.sid}", why)
            elif level == "active":
                r.set_status(self.sid, "active", why)
        self.save()

    def halt(self, ts: int, why: str) -> None:
        if self.level != "halted":
            self._set(ts, "halted", why)

    def check_divergence(self, ts: int, report: dict) -> bool:
        """DG-4: paper-vs-replay divergence beyond tolerance halts the strategy. Returns True when halted."""
        bad = report["matched_frac"] < self.cfg.divergence_min_match
        self.log.risk("divergence_check", strategy=self.sid, ok=not bad, **{k: report[k] for k in ("n_paper", "n_replay", "matched_frac")})
        if bad:
            self.halt(ts, f"paper/replay divergence matched_frac={report['matched_frac']:.2f}")
        return bad

    def requalify(self, passed: bool, note: str, ts: int = 0) -> bool:
        """DG-3: the ONLY way back to active. Needs a passing requalification (e.g. G2/G3 re-run) and an operator note."""
        if not note:
            raise ValueError("requalification needs a note")
        if self.level == "active":
            return False
        if not passed:
            self.log.risk("requalify_denied", strategy=self.sid, note=note)
            return False
        if self.risk is not None:
            if f"strategy:{self.sid}" in self.risk.kills:
                self.risk.reset(f"strategy:{self.sid}", note)
            self.risk.set_weight(self.sid, 1.0)
        self._reset_detectors()
        self._set(ts, "active", f"requalified: {note}")
        return True

    def _reset_detectors(self) -> None:
        for d in self.det.values():
            for k, v in list(vars(d).items()):
                if isinstance(v, deque):
                    v.clear()
            for k in ("s", "c", "mx", "llr", "last"):
                if hasattr(d, k):
                    setattr(d, k, 0.0)
        self.since_alarm = 0

    # -- state
    def to_state(self) -> dict:
        return {"level": self.level, "n": self.n, "since_alarm": self.since_alarm, "level_trades": self.level_trades,
                "alarms": self.alarms[-200:], "history": self.history, "last_net": self._last_net,
                "ledger": self._ledger.to_state(), "det": {k: d.to_state() for k, d in self.det.items()}}

    def from_state(self, s: dict) -> None:
        self.level, self.n = s["level"], s["n"]
        self.since_alarm, self.level_trades = s["since_alarm"], s["level_trades"]
        self.alarms, self.history, self._last_net = s["alarms"], s["history"], s["last_net"]
        self._ledger = Ledger.from_state(s["ledger"])
        for k, d in self.det.items():
            d.from_state(s["det"].get(k, {}))

    def save(self) -> None:
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_state()), encoding="utf-8")
            os.replace(tmp, self.state_path)

    def snapshot(self) -> dict:
        return {"strategy": self.sid, "level": self.level, "trades": self.n, "alarms": len(self.alarms),
                "since_alarm": self.since_alarm, "history": self.history[-5:]}
