"""`Detection(type, params, confidence, mask)` and `FilterReport` (with `lost_info_mask`).

Every pipeline stage is pure: (img, report) -> (new img, new report). A FilterReport is never
changed in place; its `with_*` methods return a new one. Detections below CONFIDENT are kept
(and reported) but stages do not act on them: never silently guess (CLAUDE.md).
"""

from dataclasses import dataclass, replace

import numpy as np

CONFIDENT = 0.5  # stages act on detections at or above this confidence


@dataclass(frozen=True, eq=False)
class Detection:
    type: str  # taxonomy name, e.g. "rgb_split"
    params: dict  # what the matching inverse needs, JSON-safe
    confidence: float  # 0..1
    mask: np.ndarray | None = None  # bool (H, W) where it applies; None = the whole image

    @property
    def confident(self) -> bool:
        return self.confidence >= CONFIDENT

    def to_dict(self) -> dict:
        coverage = None if self.mask is None else float(self.mask.mean())
        return {
            "type": self.type,
            "params": self.params,
            "confidence": round(float(self.confidence), 4),
            "mask_coverage": coverage,
        }


@dataclass(frozen=True, eq=False)
class FilterReport:
    shape: tuple[int, int]  # (H, W) of the image it describes
    lost_info_mask: np.ndarray  # bool (H, W): pixels no inverse can bring back
    detections: tuple[Detection, ...] = ()
    notes: tuple[str, ...] = ()  # things the user should know (low confidence, skipped stages)
    stages: tuple[str, ...] = ()  # stages applied, in order

    @classmethod
    def empty(cls, shape: tuple[int, ...]) -> "FilterReport":
        height, width = shape[:2]
        return cls((height, width), np.zeros((height, width), dtype=bool))

    def with_detection(self, detection: Detection) -> "FilterReport":
        return replace(self, detections=(*self.detections, detection))

    def find(self, kind: str) -> Detection | None:
        """The most confident detection of this type, if any."""
        matches = [d for d in self.detections if d.type == kind]
        return max(matches, key=lambda d: d.confidence) if matches else None

    def with_lost(self, mask: np.ndarray) -> "FilterReport":
        if mask.shape != self.shape:
            raise ValueError(f"lost mask {mask.shape} does not match the image {self.shape}")
        return replace(self, lost_info_mask=self.lost_info_mask | mask)

    def with_note(self, text: str) -> "FilterReport":
        return replace(self, notes=(*self.notes, text))

    def with_stage(self, name: str) -> "FilterReport":
        return replace(self, stages=(*self.stages, name))

    def to_dict(self) -> dict:
        return {
            "shape": list(self.shape),
            "detections": [d.to_dict() for d in self.detections],
            "lost_share": float(self.lost_info_mask.mean()),
            "notes": list(self.notes),
            "stages": list(self.stages),
        }
