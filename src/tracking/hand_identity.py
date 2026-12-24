"""Persistent hand identity association across frames.

Uses greedy minimum-cost matching based on palm centroid distance, scale
similarity, and handedness agreement so Left/Right labels and track IDs do not
flicker when hands cross or briefly drop out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .landmark_model import HandDetection


@dataclass(slots=True)
class _TrackedSlot:
    track_id: int
    handedness: str
    handedness_votes: list[float]  # +score for Right, -score for Left
    palm_center: np.ndarray
    scale_est: float
    last_seen: float
    misses: int = 0


def _palm_center(lm: np.ndarray) -> np.ndarray:
    return np.mean(lm[[0, 5, 9, 13, 17], :2], axis=0)


def _scale_est(lm: np.ndarray) -> float:
    return float(max(1e-4, np.linalg.norm(lm[0, :2] - lm[9, :2])))


class HandIdentityTracker:
    """Assigns stable track IDs and debounced handedness across frames."""

    def __init__(self, max_lost_ms: float = 220.0, max_match_dist: float = 0.30) -> None:
        self.max_lost_s = max(0.05, max_lost_ms / 1000.0)
        self.max_match_dist = float(max_match_dist)
        self._slots: dict[int, _TrackedSlot] = {}
        self._next_id = 1

    def reset(self) -> None:
        self._slots.clear()
        self._next_id = 1

    def update(self, detections: list[HandDetection], timestamp: float) -> list[HandDetection]:
        """Match current frame detections to existing track IDs and smooth handedness."""
        # Prune stale slots (keep unmatched slots briefly during low-FPS dips so
        # track IDs do not churn on every single frame below ~4.5 FPS).
        expired = [
            tid for tid, slot in self._slots.items()
            if (timestamp - slot.last_seen) > self.max_lost_s
            and (slot.misses >= 2 or (timestamp - slot.last_seen) > max(self.max_lost_s, 1.5))
        ]
        for tid in expired:
            del self._slots[tid]

        if not detections:
            for slot in self._slots.values():
                slot.misses += 1
            return []

        det_centers = [_palm_center(d.landmarks) for d in detections]
        det_scales = [_scale_est(d.landmarks) for d in detections]

        # Build pairwise cost matrix (lower is better)
        pairs: list[tuple[float, int, int]] = []
        for di, det in enumerate(detections):
            for tid, slot in self._slots.items():
                dist = float(math.hypot(
                    det_centers[di][0] - slot.palm_center[0],
                    det_centers[di][1] - slot.palm_center[1],
                ))
                if dist > self.max_match_dist:
                    continue
                scale_ratio = abs(math.log(max(1e-4, det_scales[di]) / max(1e-4, slot.scale_est)))
                hand_penalty = 0.0 if det.handedness.lower() == slot.handedness.lower() else 0.10
                cost = dist + 0.08 * scale_ratio + hand_penalty
                pairs.append((cost, di, tid))

        pairs.sort(key=lambda item: item[0])
        matched_det: set[int] = set()
        matched_tid: set[int] = set()

        for _, di, tid in pairs:
            if di in matched_det or tid in matched_tid:
                continue
            matched_det.add(di)
            matched_tid.add(tid)
            slot = self._slots[tid]
            det = detections[di]
            vote = det.handedness_score if det.handedness.lower() == "right" else -det.handedness_score
            slot.handedness_votes.append(vote)
            if len(slot.handedness_votes) > 7:
                slot.handedness_votes.pop(0)
            avg_vote = sum(slot.handedness_votes) / len(slot.handedness_votes)
            slot.handedness = "Right" if avg_vote >= 0.0 else "Left"
            slot.palm_center = det_centers[di]
            slot.scale_est = det_scales[di]
            slot.last_seen = timestamp
            slot.misses = 0

            det.track_id = tid
            det.handedness = slot.handedness
            det.missing_frames = 0

        # Allocate new IDs for unmatched detections
        for di, det in enumerate(detections):
            if di in matched_det:
                continue
            tid = self._next_id
            self._next_id += 1
            vote = det.handedness_score if det.handedness.lower() == "right" else -det.handedness_score
            self._slots[tid] = _TrackedSlot(
                track_id=tid,
                handedness=det.handedness,
                handedness_votes=[vote],
                palm_center=det_centers[di],
                scale_est=det_scales[di],
                last_seen=timestamp,
                misses=0,
            )
            det.track_id = tid
            det.missing_frames = 0

        for tid, slot in self._slots.items():
            if tid not in matched_tid:
                slot.misses += 1

        return detections
