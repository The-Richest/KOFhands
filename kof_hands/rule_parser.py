"""规则解析器（本地替身）：把窗口内的摇杆状态序列匹配到招式表。

服务器会交付 models/seq/rule_parser.py（模拟格斗游戏输入缓冲的版本），到手后优先用它。
这份是简化版：argmax -> 去抖 -> 状态段 -> 在时间窗内匹配 hand 序列，
并处理两类歧义：
- 包含关系：←↓→ 的后半段就是 ↓→，短招式只是长招式的后缀时压低它的分数；
- 前缀关系：只匹配到前缀时给一个不高的分数（prefix_score），供仲裁和 HUD 使用。
"""

import numpy as np

from .features import PROB_ORDER


class RuleParser:
    def __init__(
        self,
        moves,
        max_window_s=0.6,
        linger_s=0.3,
        max_hold_s=0.25,
        charge_hold_s=0.4,
        debounce_frames=1,
        prefix_score=0.35,
    ):
        self.moves = moves
        self.nm = max(moves)
        self.max_window_s = max_window_s
        self.linger_s = linger_s
        self.max_hold_s = max_hold_s
        self.charge_hold_s = charge_hold_s
        self.debounce_frames = max(1, int(debounce_frames))
        self.prefix_score = prefix_score

    # ------------------------------------------------------------ 状态段
    @staticmethod
    def _to_runs(states):
        runs = []
        start = 0
        for i in range(1, len(states) + 1):
            if i == len(states) or states[i] != states[start]:
                runs.append((states[start], start, i))
                start = i
        return runs

    def _debounce(self, runs):
        if self.debounce_frames <= 1:
            return runs
        out = []
        for state, s, e in runs:
            if out and (e - s) < self.debounce_frames:
                prev = out[-1]
                out[-1] = (prev[0], prev[1], e)
            else:
                out.append((state, s, e))
        return out

    # ------------------------------------------------------------ 匹配
    def _match(self, move, nz, hz, T):
        dirs = move.hand_dirs()
        k = len(dirs)
        if not nz:
            return 0.0, 0.0

        if len(nz) >= k:
            tail = nz[-k:]
            if [r[0] for r in tail] == dirs:
                # 蓄力招的时间窗从蓄力段结束算起，否则长按本身就把窗口撑爆了
                span_start = tail[0][2] if move.charge else tail[0][1]
                span = (tail[-1][2] - span_start) / hz
                ok = span <= self.max_window_s
                if ok and move.charge:
                    ok = (tail[0][2] - tail[0][1]) / hz >= self.charge_hold_s
                if ok:
                    ongoing = tail[-1][2] >= T
                    if ongoing:
                        live = (T - tail[-1][1]) / hz <= self.max_hold_s
                    else:
                        live = (T - tail[-1][2]) / hz <= self.linger_s
                    if live:
                        return 1.0, 1.0

        for length in range(min(k - 1, len(nz)), 0, -1):
            tail = nz[-length:]
            if [r[0] for r in tail] != dirs[:length]:
                continue
            # 蓄力段只要还在按着就算“进行中”，所以用它的结束时刻判断新鲜度
            fresh_from = tail[0][2] if (move.charge and length == 1) else tail[0][1]
            if (T - fresh_from) / hz > self.max_window_s:
                continue
            score = self.prefix_score
            if move.charge and length == 1:
                held = (tail[0][2] - tail[0][1]) / hz
                score = self.prefix_score * min(1.0, held / self.charge_hold_s)
            return score, length / k
        return 0.0, 0.0

    def parse(self, window, hz):
        """window: [T,6]；返回 (scores[NM+1], progress[NM+1])，索引 0 是 none。"""
        window = np.asarray(window, np.float32).reshape(-1, 6)
        T = len(window)
        states = [PROB_ORDER[int(np.argmax(row[:5]))] for row in window]
        runs = self._debounce(self._to_runs(states))
        nz = [r for r in runs if r[0] != "N"]

        scores = np.zeros(self.nm + 1, np.float32)
        progress = np.zeros(self.nm + 1, np.float32)
        matched = []
        for move in self.moves.values():
            if move.idx == 0:
                continue
            s, p = self._match(move, nz, hz, T)
            scores[move.idx] = s
            progress[move.idx] = p
            if s >= 1.0:
                matched.append(move)

        for a in matched:
            da = a.hand_dirs()
            for b in matched:
                if b.idx == a.idx:
                    continue
                db = b.hand_dirs()
                if len(db) < len(da) and da[-len(db) :] == db:
                    scores[b.idx] = min(scores[b.idx], self.prefix_score)
                    progress[b.idx] = min(progress[b.idx], len(db) / len(da))

        scores[0] = 1.0 - float(scores[1:].max()) if self.nm else 1.0
        return scores, progress
