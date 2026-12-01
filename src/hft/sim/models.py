"""Simulation models (spec §6.1). Everything here is hashable into the canonical input tuple."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from hft.core.accounting import FeeModel
from hft.core.hashing import hash_obj

# L3 FIFO needs an order-by-order feed; Binance gives L2 only, and hftbacktest's L3 exchange is unsupported for
# the L2 hashmap book. Not offered (recorded as a documented deviation from spec §6.1).
QUEUE_NAMES = ("risk_adverse", "power_prob", "log_prob")
TIF = {"GTC": 0, "GTX": 1, "FOK": 2, "IOC": 3}  # hftbacktest has no IOC/FOK constants


@dataclass(frozen=True)
class QueueModel:
    name: str = "risk_adverse"
    param: float = 2.0  # exponent for power_prob

    def __post_init__(self):
        if self.name not in QUEUE_NAMES:
            raise ValueError(f"unknown queue model {self.name!r}; choose from {QUEUE_NAMES}")

    def apply(self, asset):
        if self.name == "risk_adverse":
            return asset.risk_adverse_queue_model()
        if self.name == "power_prob":
            return asset.power_prob_queue_model(self.param)
        if self.name == "log_prob":
            return asset.log_prob_queue_model()


@dataclass(frozen=True)
class LatencyModel:
    """Order latency (entry + response), separate from feed latency (which comes from the recorded data).
    `validated=False` means the value is an assumption, never a measurement; reports must say so."""
    entry_ns: int = 5_000_000
    resp_ns: int = 5_000_000
    validated: bool = False
    source: str = "assumed"


@dataclass(frozen=True)
class ImpactModel:
    """kind: none | stress | calibrated. Stress scenarios are labelled stress, never a forecast."""
    kind: str = "none"
    bps_per_pct: float = 0.0       # bps of price per 1% of top-of-book depth consumed
    permanent: bool = False        # permanent-impact variant (shift persists for later takers)
    label: str = ""
    interval: tuple[float, float] | None = None   # calibrated: parameter interval
    heldout_error: float | None = None            # calibrated: held-out error
    fit_data_hash: str | None = None              # calibrated: hash of the fit data

    def validate(self) -> None:
        if self.kind not in ("none", "stress", "calibrated"):
            raise ValueError(f"unknown impact kind {self.kind!r}")
        if self.kind == "calibrated":
            miss = [n for n in ("interval", "heldout_error", "fit_data_hash") if getattr(self, n) in (None, "")]
            if miss:
                raise ValueError(f"calibrated impact model rejected: missing {miss} (SIM-5b)")


NO_IMPACT = ImpactModel()
STRESS_SCENARIOS = (
    ImpactModel("none", 0.0, False, "impact_off"),
    ImpactModel("stress", 1.0, False, "stress_1bps_per_pct"),
    ImpactModel("stress", 2.0, False, "stress_2bps_per_pct"),
    ImpactModel("stress", 5.0, False, "stress_5bps_per_pct"),
    ImpactModel("stress", 5.0, True, "stress_5bps_per_pct_permanent"),
)


@dataclass(frozen=True)
class SimConfig:
    queue: QueueModel = field(default_factory=QueueModel)
    latency: LatencyModel = field(default_factory=LatencyModel)
    fee: FeeModel = field(default_factory=lambda: FeeModel("value", 2.0, 5.0, 0.0))
    impact: ImpactModel = field(default_factory=ImpactModel)
    partial_fills: bool = True
    tick_size: float = 0.1
    lot_size: float = 0.001
    start_balance: float = 1000.0
    leverage: float = 1.0
    max_leverage: float = 3.0

    def __post_init__(self):
        self.impact.validate()
        if not (1.0 <= self.leverage <= self.max_leverage):
            raise ValueError("leverage must be within [1, max_leverage]")

    def canonical(self) -> dict:
        return asdict(self)

    def hash(self) -> str:
        return hash_obj(self.canonical())
