"""左右手分配 + 类别短时平滑。

镜像后的画面里，中线左侧置信度最高的手 = 左手（摇杆），右侧 = 右手（按键）。
"""

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HandState:
    present: bool = False
    cls: str = "other"
    score: float = 0.0
    box: np.ndarray = field(default=None)
    kpts: np.ndarray = field(default=None)
    ts: float = 0.0

    @property
    def center(self):
        return (float(self.box[0] + self.box[2]) / 2, float(self.box[1] + self.box[3]) / 2)


class HandAssigner:
    def __init__(self, cfg):
        self.midline = float(cfg.get("midline", 0.5))
        self.smooth_frames = max(1, int(cfg.get("smooth_frames", 3)))
        self.min_score = float(cfg.get("min_score", 0.4))
        self._hist = {
            "left": deque(maxlen=self.smooth_frames),
            "right": deque(maxlen=self.smooth_frames),
        }
        self.left = HandState()
        self.right = HandState()

    def update(self, hands, width, ts):
        mid = width * self.midline
        best = {"left": None, "right": None}
        for h in hands:
            side = "left" if h.center[0] < mid else "right"
            if best[side] is None or h.score > best[side].score:
                best[side] = h
        self.left = self._smooth("left", best["left"], ts)
        self.right = self._smooth("right", best["right"], ts)
        return self.left, self.right

    def _smooth(self, side, hand, ts):
        prev = getattr(self, side)
        hist = self._hist[side]
        if hand is None:
            hist.clear()
            return HandState(present=False, ts=ts)

        cls = hand.cls
        if hand.score < self.min_score and prev.present:
            cls = prev.cls
        hist.append(cls)
        if self.smooth_frames > 1 and len(hist) >= 2:
            counts = {}
            for c in hist:
                counts[c] = counts.get(c, 0) + 1
            top = max(counts.values())
            winners = [c for c, n in counts.items() if n == top]
            if cls not in winners:
                cls = winners[0]
        return HandState(
            present=True, cls=cls, score=hand.score, box=hand.box, kpts=hand.kpts, ts=ts
        )
