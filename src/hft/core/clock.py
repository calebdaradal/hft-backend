"""Clock handling (spec 4.3): monotonic-anchored local time and min-RTT offset estimation (versioned)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np


class Localizer:
    """CL-2: local receive time derived from the monotonic clock, anchored to wall time. A wall-clock step
    (NTP jump, sleep, new session) starts a new anchor; output is clamped non-decreasing, so a clock jump can
    never change event ordering. Stateful so it can be fed segment by segment."""

    def __init__(self, jump_ns: int = 1_000_000_000):
        self.jump = jump_ns
        self.anchor: int | None = None
        self.prev_mono: int | None = None
        self.last = np.iinfo(np.int64).min

    def reset(self):
        self.anchor = None
        self.prev_mono = None

    def __call__(self, wall_ns, mono_ns) -> np.ndarray:
        """Monotonic time is authoritative inside a session; the anchor (wall - mono) is the median over the
        first samples of the session, so wall steps never move local time. A decrease in mono = new session."""
        wall = np.asarray(wall_ns, dtype=np.int64)
        mono = np.asarray(mono_ns, dtype=np.int64)
        n = len(wall)
        if n == 0:
            return np.empty(0, dtype=np.int64)
        out = np.empty(n, dtype=np.int64)
        brk = np.nonzero(np.diff(mono) < 0)[0] + 1
        if self.prev_mono is not None and mono[0] < self.prev_mono:
            self.anchor = None
        starts = [0] + [int(b) for b in brk]
        ends = starts[1:] + [n]
        for s, e in zip(starts, ends):
            if s > 0:
                self.anchor = None
            if self.anchor is None:
                self.anchor = int(np.median((wall - mono)[s:min(e, s + 1000)]))
            out[s:e] = mono[s:e] + self.anchor
        self.prev_mono = int(mono[-1])
        out = np.maximum.accumulate(np.maximum(out, self.last))
        self.last = int(out[-1])
        return out


def localize(wall_ns, mono_ns, jump_ns: int = 1_000_000_000) -> np.ndarray:
    return Localizer(jump_ns)(wall_ns, mono_ns)


@dataclass(frozen=True)
class ClockCorrection:
    """local_ts_corrected = local_ts + offset_ns  (puts local receipt on the exchange clock)."""
    offset_ns: int
    uncertainty_ns: int
    n_probes: int
    method: str = "min_rtt_quartile_median"

    @property
    def version(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


NO_CORRECTION = ClockCorrection(0, 0, 0, "none")


def estimate_offset(probes: list[dict], keep_frac: float = 0.25) -> ClockCorrection:
    """probes: {rtt_ms, offset_ms}; offset = server - local midpoint. Min-RTT samples bound the asymmetry error
    by rtt/2; uncertainty = max(rtt_min/2, spread of the retained samples)."""
    if not probes:
        return NO_CORRECTION
    rtt = np.array([p["rtt_ms"] for p in probes], dtype=float)
    off = np.array([p["offset_ms"] for p in probes], dtype=float)
    k = max(1, int(np.ceil(len(probes) * keep_frac)))
    idx = np.argsort(rtt, kind="stable")[:k]
    est = float(np.median(off[idx]))
    spread = float(off[idx].max() - off[idx].min()) / 2 if k > 1 else 0.0
    unc = max(float(rtt[idx].min()) / 2, spread)
    return ClockCorrection(int(round(est * 1e6)), int(round(unc * 1e6)), len(probes))
