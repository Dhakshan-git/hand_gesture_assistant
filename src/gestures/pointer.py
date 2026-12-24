"""Index-finger pointer gesture detector."""

from __future__ import annotations

from ..mathematics.normalization import NormalizedHand


class PointerDetector:
    """Detects deliberate index-finger pointing posture for cursor control."""

    def is_pointing(self, hand: NormalizedHand) -> bool:
        """True when index is extended and middle/ring/pinky are not forming a scroll/open-palm pose."""
        ext = hand.fingers_extended
        index_up = ext.get("index", False)
        middle_up = ext.get("middle", False)
        ring_up = ext.get("ring", False)
        pinky_up = ext.get("pinky", False)

        # Classic single-index point: index extended, middle curled.
        # Ring/pinky tolerance avoids flicker when a user naturally relaxes them.
        if index_up and not middle_up and not (ring_up and pinky_up):
            return True

        # Slightly bent index while aiming near pinch: allow pointer when index is far
        # straighter than middle/ring/pinky.
        if (
            hand.finger_ext_ratio.get("index", 0.0) >= 0.72
            and not middle_up
            and not ring_up
            and not pinky_up
            and hand.finger_curl_deg.get("index", 0.0) >= 132.0
        ):
            return True

        return False

    def is_open_palm(self, hand: NormalizedHand) -> bool:
        """True when all four fingers (and thumb reasonably away) are clearly extended."""
        ext = hand.fingers_extended
        four_extended = (
            ext.get("index", False)
            and ext.get("middle", False)
            and ext.get("ring", False)
            and ext.get("pinky", False)
        )
        if not four_extended:
            return False
        # Require index and middle not pinched tightly with thumb (slightly relaxed
        # so a natural open palm facing a laptop webcam registers reliably).
        return hand.thumb_index_ratio() > 0.48 and hand.finger_ext_ratio.get("thumb", 0.0) >= 0.60

    def is_closed_fist(self, hand: NormalizedHand) -> bool:
        """True when all four non-thumb fingers are clearly curled into the palm.

        Distinguishes a true fist from a thumb-index pinch (where the index
        extends forward/upward from its MCP rather than folding into the palm).
        """
        ext = hand.fingers_extended
        if any(ext.get(f, False) for f in ("index", "middle", "ring", "pinky")):
            return False
        curls = hand.finger_curl_deg
        ratios = hand.finger_ext_ratio
        lm = hand.landmarks_palm_rel
        wrist = lm[0, :2]

        for f, mcp_i, tip_i in (
            ("index", 5, 8),
            ("middle", 9, 12),
            ("ring", 13, 16),
            ("pinky", 17, 20),
        ):
            curled = curls.get(f, 180.0) < 130.0 or ratios.get(f, 1.0) < 0.68
            if not curled:
                return False
            # In a true fist, fingertips stay close to or below the MCP knuckles
            # relative to the wrist (not reaching out forward to pinch the thumb).
            tip_dist = float(((lm[tip_i, :2] - wrist) ** 2).sum() ** 0.5)
            mcp_dist = float(((lm[mcp_i, :2] - wrist) ** 2).sum() ** 0.5)
            if f == "index" and tip_dist > mcp_dist * 1.12:
                return False
        return True
