from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable

from .models import StageName, StageState, StageStatus

ORDER = [
    StageName.READ,
    StageName.FFT,
    StageName.GVECTOR,
    StageName.MASK,
    StageName.RAW_PHASE,
    StageName.SYSTEM_CORRECTION,
    StageName.SELF_CORRECTION,
    StageName.DETREND,
    StageName.DISPLACEMENT_STRAIN,
    StageName.EXPORT,
]


def default_states() -> dict[StageName, StageState]:
    return {stage: StageState() for stage in ORDER}


def parameter_hash(payload: object) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def mark_downstream_stale(states: dict[StageName, StageState], changed_stage: StageName) -> None:
    seen = False
    for stage in ORDER:
        if stage == changed_stage:
            seen = True
            continue
        if seen and states.get(stage) and states[stage].status in {StageStatus.COMPLETED, StageStatus.WARNING}:
            states[stage].status = StageStatus.STALE


def can_run(states: dict[StageName, StageState], prerequisites: Iterable[StageName]) -> bool:
    return all(states.get(stage, StageState()).status in {StageStatus.COMPLETED, StageStatus.WARNING} for stage in prerequisites)
