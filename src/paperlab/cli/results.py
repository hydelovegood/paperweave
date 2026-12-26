from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class BatchResult:
    completed: list[int] = field(default_factory=list)
    failed: list[int] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class CitationBatchResult(BatchResult):
    citing_ids: list[int] = field(default_factory=list)
