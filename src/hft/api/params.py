"""Whitelisted, validated parameter overrides. Edits never touch config/hft.toml: they are written to a per-run override file
(`<home>/overrides/<run>.toml` = base config + overrides) and handed to the bot process via HFT_CONFIG, so they apply to
NEW runs only and the exact values are recorded in the run registry."""
from __future__ import annotations

from pathlib import Path

from hft.core import config

# section -> key -> (type, min, max, description)
SCHEMA: dict[str, dict[str, tuple[type, float, float, str]]] = {
    "paper": {
        "leverage": (int, 1, 3, "Isolated leverage (x)"),
        "fee_maker_bps": (float, 0, 50, "Maker fee (bps)"),
        "fee_taker_bps": (float, 0, 100, "Taker fee (bps)"),
        "funding_interval_h": (int, 1, 24, "Funding interval (hours)"),
    },
    "risk": {
        "max_net_position_usdt": (float, 1, 1e7, "Max net position (USDT)"),
        "daily_loss_limit_usdt": (float, 0.1, 1e6, "Daily loss limit (USDT)"),
        "drawdown_kill_usdt": (float, 0.1, 1e6, "Drawdown kill switch (USDT)"),
        "stale_feed_halt_s": (float, 0.5, 120, "Halt when feed is stale (s)"),
    },
    "gates": {
        "k_min": (int, 1, 100, "Min. folds"),
        "n_min": (int, 1, 100000, "Min. trades"),
        "p_win": (float, 0.01, 1, "Win-rate gate"),
        "l_win": (float, 0.0, 1, "Loss-window gate"),
        "d_max": (float, 0.0, 1, "Max drawdown gate"),
    },
}


def schema() -> list[dict]:
    """Schema + current effective defaults, ready for the UI form."""
    base = config.load_config()
    out = []
    for sec, keys in SCHEMA.items():
        for key, (typ, lo, hi, desc) in keys.items():
            out.append({"section": sec, "key": key, "type": "int" if typ is int else "float", "min": lo, "max": hi,
                        "description": desc, "default": base.get(sec, {}).get(key)})
    return out


def validate(params: dict) -> dict[str, dict]:
    """{'risk': {'max_net_position_usdt': '200'}} -> typed, range-checked dict. Raises ValueError on anything unknown."""
    out: dict[str, dict] = {}
    for sec, kv in (params or {}).items():
        if sec not in SCHEMA or not isinstance(kv, dict):
            raise ValueError(f"unknown parameter section '{sec}'")
        for key, raw in kv.items():
            if key not in SCHEMA[sec]:
                raise ValueError(f"unknown parameter '{sec}.{key}'")
            typ, lo, hi, _ = SCHEMA[sec][key]
            try:
                v = typ(float(raw)) if typ is int else float(raw)
            except (TypeError, ValueError):
                raise ValueError(f"{sec}.{key}: not a number") from None
            if typ is int and float(raw) != v:
                raise ValueError(f"{sec}.{key}: must be a whole number")
            if not lo <= v <= hi:
                raise ValueError(f"{sec}.{key}: must be between {lo} and {hi}")
            out.setdefault(sec, {})[key] = v
    return out


# ------------------------------------------------------------------------------------------------ override file
def _toml_val(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, list):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    return '"' + str(v).replace("\\", "\\\\").replace('"', '\\"') + '"'


def _dump(cfg: dict) -> str:
    lines = []
    for sec, kv in cfg.items():
        lines.append(f"[{sec}]")
        lines += [f"{k} = {_toml_val(v)}" for k, v in kv.items()]
        lines.append("")
    return "\n".join(lines)


def override_path(run: str) -> Path:
    """Pure path computation - reading never creates directories (that used to turn a permissions problem into a 500)."""
    return config.home() / "overrides" / f"{run}.toml"


def write_override(run: str, params: dict[str, dict]) -> Path | None:
    """Merge validated params over the base config and write the per-run file. None if there is nothing to override.
    Raises OSError if the data folder is not writable (callers turn that into a readable error)."""
    if not params:
        return None
    merged = {sec: dict(kv) for sec, kv in config.load_config().items()}
    for sec, kv in params.items():
        merged.setdefault(sec, {}).update(kv)
    p = override_path(run)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(_dump(merged), encoding="utf-8")
    return p


def env_for(run: str) -> dict:
    try:
        p = override_path(run)
        return {"HFT_CONFIG": str(p)} if p.exists() else {}
    except OSError:
        return {}
