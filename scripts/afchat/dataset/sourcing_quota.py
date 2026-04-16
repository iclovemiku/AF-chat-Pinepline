"""
Quota helpers for docs/empathetic_voice_sourcing_plan.md.

Loads data/afchat/metadata/sourcing_quota_reference.json and builds integer
allocations for a total clip count (e.g. 3000).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


def _largest_remainder(weights: Dict[str, float], total: int) -> Dict[str, int]:
    """Assign integer counts summing to `total`, proportional to `weights` (any positive scale)."""
    keys = list(weights.keys())
    raw = [weights[k] for k in keys]
    s = sum(raw)
    if s <= 0:
        raise ValueError("weights must sum to positive")
    floats = [total * (w / s) for w in raw]
    floors = [int(x) for x in floats]
    rem = total - sum(floors)
    fracs = sorted(range(len(keys)), key=lambda i: floats[i] - floors[i], reverse=True)
    out = dict(zip(keys, floors))
    for i in range(rem):
        out[keys[fracs[i]]] += 1
    return out


def load_quota_reference(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def emotion_targets(total: int, ref: Dict[str, Any] | None = None) -> Dict[str, int]:
    """E1..E8 integer counts summing to `total`."""
    ref = ref or {}
    buckets = ref.get("emotion_buckets") or {}
    return _largest_remainder({k: float(v) for k, v in buckets.items()}, total)


def scene_targets(total: int, ref: Dict[str, Any] | None = None) -> Dict[str, int]:
    """S1..S10 integer counts summing to `total`."""
    ref = ref or {}
    buckets = ref.get("scene_buckets") or {}
    return _largest_remainder({k: float(v) for k, v in buckets.items()}, total)


def joint_emotion_scene_targets(total: int, ref: Dict[str, Any] | None = None) -> Dict[Tuple[str, str], int]:
    """
    Joint targets T[E,S] = total * P(E) * P(S), adjusted to sum exactly to `total`.

    Sampling order in the plan: stratify by E first, then S within E; this joint table
    is useful for gap reporting and future multi-source waves.
    """
    ref = ref or {}
    e_w = {k: float(v) for k, v in (ref.get("emotion_buckets") or {}).items()}
    s_w = {k: float(v) for k, v in (ref.get("scene_buckets") or {}).items()}
    e_sum = sum(e_w.values())
    s_sum = sum(s_w.values())
    if e_sum <= 0 or s_sum <= 0:
        raise ValueError("invalid emotion or scene buckets")

    cells: Dict[Tuple[str, str], float] = {}
    for ek, ev in e_w.items():
        for sk, sv in s_w.items():
            cells[(ek, sk)] = total * (ev / e_sum) * (sv / s_sum)

    keys = list(cells.keys())
    floats = [cells[k] for k in keys]
    floors = [int(x) for x in floats]
    rem = total - sum(floors)
    fracs = sorted(range(len(keys)), key=lambda i: floats[i] - floors[i], reverse=True)
    out = dict(zip(keys, floors))
    for i in range(rem):
        out[keys[fracs[i]]] += 1
    return out


def default_repo_quota_path() -> Path:
    return Path(__file__).resolve().parents[3] / "data" / "afchat" / "metadata" / "sourcing_quota_reference.json"


# CSEMOTIONS 7 类标签 → 拓源计划 E1–E8（与 emotion_buckets 比例对齐：中性拆成 E1/E8）
# 权重之和为 100，与 sourcing_quota_reference.json 中 emotion_buckets 一致。
CSEMOTION_EMOTION_WEIGHTS: Dict[str, int] = {
    "angry": 12,  # E5
    "fearful": 14,  # E4
    "happy": 14,  # E2
    "playfulness": 12,  # E6
    "sad": 16,  # E3
    "surprise": 10,  # E7
    "neutral_e1": 14,  # E1
    "neutral_e8": 8,  # E8
}

EMOTION_PRIMARY_BY_CSE_SLOT: Dict[str, str] = {
    "angry": "E5",
    "fearful": "E4",
    "happy": "E2",
    "playfulness": "E6",
    "sad": "E3",
    "surprise": "E7",
    "neutral_e1": "E1",
    "neutral_e8": "E8",
}


def csemotions_label_targets(total: int) -> Dict[str, int]:
    """Per CSEMOTIONS-derived slot counts (neutral split into E1/E8) summing to `total`."""
    return _largest_remainder({k: float(v) for k, v in CSEMOTION_EMOTION_WEIGHTS.items()}, total)
