"""左手 -> 摇杆离散状态。

每帧用 feature_ref.stick_probs() 得到 5 维概率，这份概率原样喂给搓招模型；
摇杆状态另外从同一份概率里取，规则：
- 只有 classes 里列出的手势（默认 thumb / one）才算方向，其他类别一律当 N；
- 方向候选只在 L/U/R/D 四个概率里取，不和 p_N = 1 - score 竞争
  （否则检测分数一低，方向就永远出不来）；
- 最高方向概率低于 dir_thres、或检测分数低于 min_score，也当 N，
  收手时的尾帧不会把摇杆带偏；
- 新方向要连续成立 hysteresis_frames 帧才切换；
- hold_s 里配了的方向还要连续保持那么久才生效（只影响摇杆输出，
  概率本身不变，搓招模型不受这个延迟影响）；
- 处于某个方向时出现 1~2 帧 N（换手指的过渡帧）保持原方向，
  连续 neutral_hold_frames 帧都是 N 才回中。
"""

import time

import numpy as np

from .features import PROB_ORDER

NEUTRAL_PROBS = np.array([1.0, 0.0, 0.0, 0.0, 0.0], np.float32)


class StickLogic:
    def __init__(self, cfg, feature_ref):
        self.hyst = max(1, int(cfg.get("hysteresis_frames", 2)))
        self.low_fps = float(cfg.get("low_fps_threshold", 40))
        self.neutral_hold = max(1, int(cfg.get("neutral_hold_frames", 3)))
        self.classes = tuple(cfg.get("classes", ("thumb", "one")))
        self.dir_thres = float(cfg.get("dir_thres", 0.15))
        self.min_score = float(cfg.get("min_score", 0.25))
        self.hold_s = {str(k): float(v) for k, v in (cfg.get("hold_s") or {}).items()}
        self.fref = feature_ref

        self.state = "N"
        self.probs = NEUTRAL_PROBS.copy()
        self._pending = None
        self._pending_n = 0
        self._pending_t0 = 0.0
        self._n_count = 0

    def _candidate(self, left, probs):
        if (not left.present) or left.cls not in self.classes or left.score < self.min_score:
            return "N"
        i = int(np.argmax(probs[1:])) + 1
        return PROB_ORDER[i] if probs[i] >= self.dir_thres else "N"

    def update(self, left, fps, now=None):
        if now is None:
            now = time.perf_counter()
        if left.present:
            probs = self.fref.stick_probs(left.cls, left.score, left.kpts)
        else:
            probs = NEUTRAL_PROBS.copy()
        self.probs = probs

        cand = self._candidate(left, probs)
        hyst = 1 if fps < self.low_fps else self.hyst

        if cand == self.state:
            self._pending, self._pending_n, self._n_count = None, 0, 0
            return self.state

        if cand == "N":
            self._n_count += 1
            self._pending, self._pending_n = None, 0
            if self._n_count >= self.neutral_hold:
                self.state = "N"
                self._n_count = 0
            return self.state

        self._n_count = 0
        if cand == self._pending:
            self._pending_n += 1
        else:
            self._pending, self._pending_n = cand, 1
            self._pending_t0 = now
        if self._pending_n >= hyst and now - self._pending_t0 >= self.hold_s.get(cand, 0.0):
            self.state = cand
            self._pending, self._pending_n = None, 0
        return self.state
