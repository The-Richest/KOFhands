"""主程序：把采集 / 感知 / 控制 / 界面四条线程接起来。

在仓库根目录下运行：
    python -m kof_hands.app
    python -m kof_hands.app --detector onnx --no-hud --max-seconds 20

热键：F 翻转朝向   H 显示/隐藏 HUD   M 切换搓招引擎（模型/规则）   Q / ESC 退出

线程结构：
    采集线程   摄像头 -> 只保留最新一帧
    感知线程   镜像 -> 检测 -> 左右手分配
    控制线程   120Hz：摇杆 + 按键状态机，每 33.3ms 采样一次喂搓招模型 -> 仲裁 -> 手柄
    界面线程   HUD + 特效（主线程，OpenCV 窗口必须在主线程）
"""

import argparse
import os
import threading
import time
from collections import deque

import cv2
import numpy as np
import yaml

from .arbiter import Arbiter, load_trigger_config
from .buttons import ButtonLogic
from .camera import Camera
from .detector import build_detector
from .features import FeatureRef, make_feat, swap_lr
from .fx import ParticleSystem
from .hands import HandAssigner
from .hud import STATE_ARROW, Hud
from .motion import MotionEngine
from .moves import load_moves
from .pad import MacroPlayer, build_pad
from .stick import StickLogic

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONTROL_HZ = 120


class Shared:
    """线程之间共享的最新状态：只保留最新值，不排队，避免延迟堆积。"""

    def __init__(self):
        self.lock = threading.Lock()
        self.perc = None            # (frame, left, right, ts, det_ms)
        self.facing_left = False
        self.stick = "N"
        self.stick_change_ts = None
        self.button = None
        self.probs = None
        self.trigger = None
        self.e2e_ms = 0.0
        self.history = deque(maxlen=64)


class Stats:
    def __init__(self):
        self.cam_fps = 0.0
        self.perc_fps = 0.0
        self.det_ms = 0.0
        self.e2e = deque(maxlen=200)
        self.e2e_ms = 0.0

    def push_det(self, v):
        self.det_ms = v if self.det_ms == 0.0 else 0.9 * self.det_ms + 0.1 * v

    def push_e2e(self, v):
        self.e2e.append(v)
        self.e2e_ms = float(np.mean(self.e2e))


def perception_loop(shared, cam, detector, assigner, stats, stop, mirror):
    last_fid = -1
    n, t_window = 0, time.perf_counter()
    while not stop.is_set():
        frame, ts, fid = cam.read()
        if frame is None or fid == last_fid:
            time.sleep(0.001)
            continue
        last_fid = fid
        if mirror:
            frame = cv2.flip(frame, 1)

        t0 = time.perf_counter()
        hands = detector.detect(frame)
        left, right = assigner.update(hands, frame.shape[1], ts)
        stats.push_det((time.perf_counter() - t0) * 1000.0)

        with shared.lock:
            shared.perc = (frame, left, right, ts, stats.det_ms)

        n += 1
        now = time.perf_counter()
        if now - t_window >= 0.5:
            stats.perc_fps = n / (now - t_window)
            stats.cam_fps = cam.fps
            n, t_window = 0, now


def control_loop(shared, stick, buttons, motion, arbiter, stats, stop):
    period = 1.0 / CONTROL_HZ
    motion_period = 1.0 / motion.hz
    next_tick = time.perf_counter()
    next_motion = next_tick
    last_stick = None

    while not stop.is_set():
        now = time.perf_counter()
        if now < next_tick:
            time.sleep(min(0.002, next_tick - now))
            continue
        next_tick += period
        if next_tick < now - 0.05:
            next_tick = now

        with shared.lock:
            perc = shared.perc
            facing_left = shared.facing_left
        if perc is None:
            continue
        _, left, right, ts, _ = perc

        state = stick.update(left, stats.cam_fps or 60.0)
        events = buttons.update(right)
        now = time.perf_counter()

        new_symbols = []
        changed = state != last_stick
        if changed:
            last_stick = state
            new_symbols.append(STATE_ARROW.get(state, state))

        for kind, btn in events:
            ev = arbiter.on_button_event(kind, btn, facing_left, now)
            if kind == "press":
                new_symbols.append(btn)
            if ev is not None:
                with shared.lock:
                    shared.trigger = ev

        if now >= next_motion:
            next_motion += motion_period
            if next_motion < now - 0.05:
                next_motion = now
            probs = swap_lr(stick.probs) if facing_left else stick.probs
            motion.step(make_feat(probs, left.present), now)

        arbiter.tick(state, buttons.current)
        e2e = (time.perf_counter() - ts) * 1000.0
        stats.push_e2e(e2e)

        with shared.lock:
            shared.stick = state
            if changed:
                shared.stick_change_ts = now
            shared.button = buttons.current
            shared.probs = motion.last_probs
            shared.e2e_ms = e2e
            for sym in new_symbols:
                shared.history.append((now, sym))


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    ap = argparse.ArgumentParser(description="KOF·Hands 本地实时程序")
    ap.add_argument("--config", default=os.path.join(ROOT, "config.yaml"))
    ap.add_argument("--detector", choices=["onnx", "mediapipe"])
    ap.add_argument("--no-hud", action="store_true")
    ap.add_argument("--dummy-pad", action="store_true", help="不接虚拟手柄，只打日志")
    ap.add_argument("--max-seconds", type=float, default=0.0, help="跑多少秒后自动退出（调试用）")
    args = ap.parse_args()

    os.chdir(ROOT)  # config 里的相对路径都相对 local/ 目录
    cfg = load_config(args.config)
    if args.detector:
        cfg["detector"] = args.detector
    if args.dummy_pad:
        cfg.setdefault("pad", {})["backend"] = "dummy"
    show_hud = bool(cfg.get("hud", {}).get("show", True)) and not args.no_hud

    moves, moves_source = load_moves(cfg.get("motion", {}).get("moves"))
    print(f"[app] 招式表: {moves_source}")

    feature_ref = FeatureRef(cfg.get("motion", {}).get("feature_ref"))
    print(f"[app] 特征公式: {feature_ref.source}")

    detector = build_detector(cfg)
    assigner = HandAssigner(cfg.get("hands", {}))
    stick = StickLogic(cfg.get("stick", {}), feature_ref)
    buttons = ButtonLogic(cfg.get("buttons", {}))

    motion_cfg = dict(cfg.get("motion", {}))
    trigger = load_trigger_config(
        motion_cfg.get("trigger_config"),
        moves,
        cfg.get("arbiter", {}).get("default_tau", 0.6),
        hz=float(motion_cfg.get("hz", 30)),
    )
    tau_override = cfg.get("arbiter", {}).get("tau")
    if tau_override is not None:
        trigger.tau = {idx: float(tau_override) for idx in trigger.tau}
        print(f"[arbiter] 阈值被 config.yaml 覆盖为 {float(tau_override):.2f}")
    motion_cfg["read_window_s"] = trigger.read_window_s
    motion = MotionEngine(motion_cfg, moves, feature_ref)

    pad = build_pad(cfg.get("pad", {}))
    macro = MacroPlayer(pad, cfg.get("pad", {}))
    arbiter = Arbiter(cfg.get("arbiter", {}), moves, pad, macro, motion, trigger=trigger)
    hud = Hud(cfg.get("hud", {}), moves, cfg.get("move_names_zh"))
    fx = ParticleSystem(cfg.get("fx", {}))

    cam = Camera(cfg.get("camera", {}))
    cam.start()

    shared, stats, stop = Shared(), Stats(), threading.Event()
    threads = [
        threading.Thread(
            target=perception_loop,
            args=(shared, cam, detector, assigner, stats, stop, bool(cfg.get("camera", {}).get("mirror", True))),
            name="perception",
            daemon=True,
        ),
        threading.Thread(
            target=control_loop,
            args=(shared, stick, buttons, motion, arbiter, stats, stop),
            name="control",
            daemon=True,
        ),
    ]
    for t in threads:
        t.start()

    if show_hud:
        hud.setup_window()
    print("[app] 已启动。热键：F 朝向  H HUD  M 搓招引擎  Q/ESC 退出")

    t_start = time.perf_counter()
    t_last = t_start
    last_trigger_ts = 0.0
    try:
        while not stop.is_set():
            now = time.perf_counter()
            if args.max_seconds and now - t_start > args.max_seconds:
                break
            with shared.lock:
                perc = shared.perc
                state = {
                    "left": perc[1] if perc else None,
                    "right": perc[2] if perc else None,
                    "stick": shared.stick,
                    "stick_change_ts": shared.stick_change_ts,
                    "button": shared.button,
                    "probs": shared.probs,
                    "trigger": shared.trigger,
                    "history": list(shared.history),
                    "facing_left": shared.facing_left,
                    "e2e_ms": shared.e2e_ms,
                }
            if perc is None:
                time.sleep(0.005)
                continue

            frame = perc[0]
            trigger = state["trigger"]
            if trigger is not None and trigger["ts"] != last_trigger_ts:
                last_trigger_ts = trigger["ts"]
                right = state["right"]
                if right is not None and right.present:
                    cx, cy = right.center
                else:
                    cx, cy = frame.shape[1] * 0.75, frame.shape[0] * 0.5
                fx.trigger(trigger["name"], cx, cy, is_super=trigger["idx"] in (6, 7, 8))

            fx.update(now - t_last)
            t_last = now
            out = fx.draw(frame)
            if show_hud:
                state.update(
                    now=now,
                    fps=stats.perc_fps or stats.cam_fps,
                    det_ms=stats.det_ms,
                    detector=detector.name,
                    engine=motion.kind,
                    tau=arbiter.tau,
                )
                out = hud.draw(out, state)
                cv2.imshow(hud.window, out)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("f"):
                    with shared.lock:
                        shared.facing_left = not shared.facing_left
                    print(f"[app] 朝向: {'左' if shared.facing_left else '右'}")
                elif key == ord("h"):
                    hud.show = not hud.show
                elif key == ord("m"):
                    motion.switch("rule" if motion.kind == "onnx" else "onnx")
            else:
                time.sleep(0.01)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=1.0)
        cam.stop()
        if show_hud:
            cv2.destroyAllWindows()
        print(
            f"[app] 退出。感知 {stats.perc_fps:.1f}fps，检测 {stats.det_ms:.1f}ms，"
            f"端到端 {stats.e2e_ms:.0f}ms，共触发 {len(arbiter.trigger_log)} 次招式"
        )


if __name__ == "__main__":
    main()
