"""右手 -> 按键状态机。

IDLE（张掌或手不在画面里）<-> PRESS(X)：
- 从 IDLE 切到按键手势 X：X 要连续稳定 stable_frames 帧才算按下，并发出 press 事件；
- 回到张掌或手离开画面：立刻松开；
- 从 X 直接切到 Y：先松开 X，再按 Y；
- other 类别保持当前状态，不触发任何操作。
"""

IDLE_DEFAULT = "palm"
MAP_DEFAULT = {"thumb": "A", "fist": "B", "one": "C", "peace": "D"}


class ButtonLogic:
    def __init__(self, cfg):
        self.map = dict(cfg.get("map", MAP_DEFAULT))
        self.idle = cfg.get("idle", IDLE_DEFAULT)
        self.stable = max(1, int(cfg.get("stable_frames", 2)))
        self.current = None
        self._pending = None
        self._pending_n = 0

    def update(self, right):
        """返回事件列表，元素是 ('press'|'release', 按键名)。"""
        events = []
        if (not right.present) or right.cls == self.idle:
            if self.current is not None:
                events.append(("release", self.current))
                self.current = None
            self._pending, self._pending_n = None, 0
            return events

        if right.cls not in self.map:
            self._pending, self._pending_n = None, 0
            return events

        btn = self.map[right.cls]
        if btn == self.current:
            self._pending, self._pending_n = None, 0
            return events

        if btn == self._pending:
            self._pending_n += 1
        else:
            self._pending, self._pending_n = btn, 1

        if self._pending_n >= self.stable:
            if self.current is not None:
                events.append(("release", self.current))
            events.append(("press", btn))
            self.current = btn
            self._pending, self._pending_n = None, 0
        return events
