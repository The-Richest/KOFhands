"""仲裁：普通输入 vs 招式宏。

右手每产生一次“按键按下”事件：
- 读最近 0.3 秒内各招式的最大概率，最高的招式超过它自己的阈值 τ 就注入招式宏；
- 前缀关系（qcf 是 dqcf 的前缀）：如果更长的同前缀招式概率也不低（> prefix_longer_thres），
  就按长招式自己的阈值来决定放哪一个；
- 都没超过阈值：当作普通按键，按住到松开为止。
蓄力招的宏只补发蓄力之后的部分（用户已经蓄过力了）。
"""

import os
from dataclasses import dataclass

import numpy as np
import yaml

from .moves import prefix_related
from .pad import STATE_TO_DIRS


@dataclass
class TriggerConfig:
    tau: dict            # {招式 idx: 阈值}
    cooldown_s: float
    read_window_s: float
    source: str


def load_trigger_config(path, moves, default_tau=0.6, hz=30.0, log=print):
    """读服务器交付的 trigger_config.yaml。

    实测格式（20261212 版）：
        cooldown_frames: 9
        hz: 30
        read_window_frames: 9
        tau: 0.9
        window: 48
    tau 也支持按招式给字典；另外兼容直接写秒的 cooldown_s / read_window_s。
    """
    tau = {m.idx: float(default_tau) for m in moves.values() if m.idx}
    cooldown_s, read_window_s = 0.3, 0.3
    source = "默认值"

    if not (path and os.path.exists(path)):
        log(f"[arbiter] 没有 trigger_config.yaml，全部招式用默认阈值 {default_tau}")
        return TriggerConfig(tau, cooldown_s, read_window_s, source)

    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
    except Exception as exc:
        log(f"[arbiter] trigger_config.yaml 读取失败（{exc!r}），用默认值")
        return TriggerConfig(tau, cooldown_s, read_window_s, source)

    source = path
    hz = float(raw.get("hz", hz))
    if isinstance(raw.get("tau"), (int, float)):
        for idx in tau:
            tau[idx] = float(raw["tau"])

    tables = []
    for key in ("tau", "thresholds", "per_move", "moves"):
        if isinstance(raw.get(key), dict):
            tables.append(raw[key])
    tables.append(raw)
    for table in tables:
        for key, val in table.items():
            if isinstance(val, dict):
                val = val.get("tau", val.get("threshold"))
            if not isinstance(val, (int, float)):
                continue
            for m in moves.values():
                if m.name == str(key):
                    tau[m.idx] = float(val)

    if isinstance(raw.get("cooldown_s"), (int, float)):
        cooldown_s = float(raw["cooldown_s"])
    elif isinstance(raw.get("cooldown_frames"), (int, float)):
        cooldown_s = float(raw["cooldown_frames"]) / hz

    if isinstance(raw.get("read_window_s"), (int, float)):
        read_window_s = float(raw["read_window_s"])
    elif isinstance(raw.get("read_window_frames"), (int, float)):
        read_window_s = float(raw["read_window_frames"]) / hz

    log(
        f"[arbiter] 触发参数来自 {path}: tau={sorted(set(tau.values()))} "
        f"冷却={cooldown_s:.2f}s 读取窗口={read_window_s:.2f}s"
    )
    return TriggerConfig(tau, cooldown_s, read_window_s, source)


class Arbiter:
    def __init__(self, cfg, moves, pad, macro, motion, trigger=None, log=print):
        self.moves = moves
        self.pad = pad
        self.macro = macro
        self.motion = motion
        self._log = log

        if trigger is None:
            trigger = load_trigger_config(
                cfg.get("trigger_config"), moves, cfg.get("default_tau", 0.6), motion.hz, log
            )
            if trigger.source == "默认值" and cfg.get("cooldown_s") is not None:
                trigger.cooldown_s = float(cfg["cooldown_s"])
        self.trigger = trigger
        self.tau = trigger.tau
        self.cooldown = trigger.cooldown_s
        self.prefix_thres = float(cfg.get("prefix_longer_thres", 0.3))
        self.prefix_map = prefix_related(moves)

        self._last_trigger = {}
        self._muted = None      # 宏触发后，等用户松开这个按键再恢复普通按键
        self._applied = None    # 上一次发给手柄的 (方向, 按键)，没变化就不重复发送
        self.last_trigger = None  # 给 HUD：{'name', 'prob', 'ts', 'button', 'source'}
        self.trigger_log = []

    # ------------------------------------------------------------ 按键事件
    def on_button_event(self, kind, button, facing_left, ts):
        if kind == "release":
            if self._muted == button:
                self._muted = None
            return None
        if kind != "press":
            return None

        probs = self.motion.recent_max(ts)
        cand = int(np.argmax(probs[1:])) + 1
        if probs[cand] <= self.tau.get(cand, 1.0):
            return None

        best = cand
        longers = [i for i in self.prefix_map.get(cand, []) if probs[i] > self.prefix_thres]
        if longers:
            longer = max(longers, key=lambda i: probs[i])
            if probs[longer] > self.tau.get(longer, 1.0):
                best = longer

        if ts - self._last_trigger.get(best, -1e9) < self.cooldown:
            return None

        move = self.moves[best]
        digits = move.game_digits(facing_left=facing_left)
        if not self.macro.play(digits, button, name=move.name):
            return None

        self._last_trigger[best] = ts
        self._muted = button
        event = {
            "name": move.name,
            "idx": best,
            "prob": float(probs[best]),
            "ts": ts,
            "button": button,
            "source": self.motion.kind,
            "digits": digits,
            "facing_left": facing_left,
        }
        self.last_trigger = event
        self.trigger_log.append(event)
        self._log(
            f"[trigger] {move.name} p={probs[best]:.2f} 按键={button} "
            f"序列={''.join(map(str, digits))} 朝向={'左' if facing_left else '右'} 来源={self.motion.kind}"
        )
        return event

    # ------------------------------------------------------------ 120Hz 输出
    def tick(self, stick_state, held_button):
        """普通输出：摇杆方向 + 当前按住的按键；宏播放期间全部屏蔽。"""
        if self.macro.busy():
            self._applied = None
            return
        dirs = STATE_TO_DIRS.get(stick_state, set())
        buttons = {held_button} if (held_button and held_button != self._muted) else set()
        key = (frozenset(dirs), frozenset(buttons))
        if key == self._applied:
            return
        self._applied = key
        self.pad.set_dirs(dirs)
        self.pad.set_buttons(buttons)
        self.pad.update()
