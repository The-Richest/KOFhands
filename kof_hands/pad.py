"""虚拟手柄后端 + 宏播放器。

vgamepad（ViGEmBus 驱动）把输入变成 Xbox 手柄信号；模拟器里把十字键映射成方向、
把 A/B/X/Y 映射成 KOF 的 A/B/C/D（对应关系在 config.yaml 的 pad.button_map）。
宏播放器在独立线程里按帧精确计时，播放期间由仲裁器屏蔽普通摇杆和按键输出。
"""

import queue
import threading
import time

DIGIT_TO_DIRS = {
    1: {"DOWN", "LEFT"},
    2: {"DOWN"},
    3: {"DOWN", "RIGHT"},
    4: {"LEFT"},
    5: set(),
    6: {"RIGHT"},
    7: {"UP", "LEFT"},
    8: {"UP"},
    9: {"UP", "RIGHT"},
}

STATE_TO_DIRS = {
    "N": set(),
    "L": {"LEFT"},
    "U": {"UP"},
    "R": {"RIGHT"},
    "D": {"DOWN"},
}


class DummyBackend:
    """没装 vgamepad / ViGEmBus 时用来调试：只记录状态，不发任何输入。"""

    def __init__(self, log=print):
        self._log = log
        self.dirs = set()
        self.buttons = set()
        self._last = (frozenset(), frozenset())

    def set_dirs(self, dirs):
        self.dirs = set(dirs)

    def set_buttons(self, names):
        self.buttons = set(names)

    def update(self):
        cur = (frozenset(self.dirs), frozenset(self.buttons))
        if cur != self._last:
            self._log(f"[pad-dummy] dirs={sorted(self.dirs)} buttons={sorted(self.buttons)}")
            self._last = cur


class VGamepadBackend:
    def __init__(self, button_map, log=print):
        import vgamepad as vg

        self._vg = vg
        self.pad = vg.VX360Gamepad()
        self.button_map = dict(button_map)
        self._dirs = set()
        self._btns = set()
        log("[pad] vgamepad 已连接（Xbox 360 虚拟手柄）")

    def _xusb(self, name):
        # vgamepad 新旧版本的枚举名不同（XUSB_GAMEPAD_DPAD_UP / DPAD_UP），都试一遍
        for candidate in (
            f"XUSB_GAMEPAD_DPAD_{name}",
            f"XUSB_GAMEPAD_{name}",
            f"DPAD_{name}",
            name,
        ):
            btn = getattr(self._vg.XUSB_BUTTON, candidate, None)
            if btn is not None:
                return btn
        raise AttributeError(f"vgamepad 里找不到按钮 {name}")

    def _kof_button(self, kof_name):
        return self._xusb(self.button_map.get(kof_name, kof_name))

    def set_dirs(self, dirs):
        dirs = set(dirs)
        for d in self._dirs - dirs:
            self.pad.release_button(button=self._xusb(f"DPAD_{d}"))
        for d in dirs - self._dirs:
            self.pad.press_button(button=self._xusb(f"DPAD_{d}"))
        self._dirs = dirs

    def set_buttons(self, names):
        names = set(names)
        for n in self._btns - names:
            self.pad.release_button(button=self._kof_button(n))
        for n in names - self._btns:
            self.pad.press_button(button=self._kof_button(n))
        self._btns = names

    def update(self):
        self.pad.update()


def build_pad(cfg, log=print):
    kind = cfg.get("backend", "vgamepad")
    if kind == "vgamepad":
        try:
            return VGamepadBackend(cfg.get("button_map", {}), log=log)
        except Exception as exc:
            log(f"[pad] vgamepad 不可用（{exc!r}），退回 dummy 后端")
    return DummyBackend(log=log)


class MacroPlayer(threading.Thread):
    def __init__(self, backend, cfg, log=print):
        super().__init__(name="macro", daemon=True)
        self.backend = backend
        self.hz = float(cfg.get("frame_hz", 60))
        self.frames_per_dir = max(1, int(cfg.get("frames_per_dir", 2)))
        self.button_frames = max(1, int(cfg.get("button_frames", 3)))
        self._queue = queue.Queue(maxsize=4)
        self._busy = threading.Event()
        self._log = log
        self.start()

    def busy(self):
        return self._busy.is_set()

    def play(self, digits, button, name=""):
        """digits: 小键盘数字序列（已按朝向镜像）；button: KOF 按键名。"""
        if self._busy.is_set():
            return False
        frames = []
        for i, d in enumerate(digits):
            last = i == len(digits) - 1
            frames.append(
                (
                    DIGIT_TO_DIRS[d],
                    {button} if last else set(),
                    self.button_frames if last else self.frames_per_dir,
                )
            )
        try:
            self._queue.put_nowait((name, frames))
            return True
        except queue.Full:
            return False

    def run(self):
        while True:
            job = self._queue.get()
            if job is None:
                break
            name, frames = job
            self._busy.set()
            try:
                self._play(frames)
            finally:
                self.backend.set_dirs(set())
                self.backend.set_buttons(set())
                self.backend.update()
                self._busy.clear()

    def _play(self, frames):
        t0 = time.perf_counter()
        n = 0
        for dirs, buttons, count in frames:
            for _ in range(count):
                self.backend.set_dirs(dirs)
                self.backend.set_buttons(buttons)
                self.backend.update()
                n += 1
                self._wait_until(t0 + n / self.hz)

    @staticmethod
    def _wait_until(t):
        while True:
            rem = t - time.perf_counter()
            if rem <= 0:
                return
            if rem > 0.002:
                time.sleep(rem - 0.001)
