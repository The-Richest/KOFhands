"""HUD：在镜像后的摄像头画面上叠加显示。

画的东西：两只手的框 / 关键点骨架 / 类别和置信度、左手手指方向箭头、
左下角虚拟摇杆、右下角 ABCD 按键灯、顶部输入历史条、右侧招式概率条、
触发时的招式名（中文）+ 动画，以及角落的 FPS / 检测耗时 / 端到端延迟。
中文用 PIL 画（OpenCV 自带的 putText 不支持中文），每帧只转换一次。
"""

import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]

STATE_ARROW = {"N": "•", "L": "←", "U": "↑", "R": "→", "D": "↓"}
SUPER_MOVES = {"qcf_hcb", "qcb_hcf", "dqcf"}
DEFAULT_FONT = "C:/Windows/Fonts/msyh.ttc"

_FONT_CACHE = {}


def load_font(font_path, size):
    if not font_path or not os.path.exists(font_path):
        return None
    key = (font_path, size)
    if key not in _FONT_CACHE:
        _FONT_CACHE[key] = ImageFont.truetype(font_path, size)
    return _FONT_CACHE[key]


def render_texts(frame, texts, font_path=DEFAULT_FONT):
    """texts: [(x, y, 文本, 字号, BGR 颜色)]。有中文字体就用 PIL 画，否则退回 cv2.putText。"""
    if not texts:
        return frame
    if load_font(font_path, texts[0][3]) is None:
        for x, y, text, size, bgr in texts:
            cv2.putText(
                frame, text, (int(x), int(y) + size), cv2.FONT_HERSHEY_SIMPLEX, size / 28.0, bgr, 1, cv2.LINE_AA
            )
        return frame
    img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img)
    for x, y, text, size, bgr in texts:
        draw.text((x, y), text, font=load_font(font_path, size), fill=(bgr[2], bgr[1], bgr[0]))
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


class Hud:
    def __init__(self, cfg, moves, move_names_zh=None):
        self.show = bool(cfg.get("show", True))
        self.window = cfg.get("window", "KOF-Hands HUD")
        self.topmost = bool(cfg.get("topmost", True))
        self.borderless = bool(cfg.get("borderless", False))
        self.history_seconds = float(cfg.get("history_seconds", 2.0))
        self.flash_seconds = float(cfg.get("flash_seconds", 0.12))
        self.moves = moves
        self.names_zh = dict(move_names_zh or {})
        self.hidden = {str(n) for n in (cfg.get("hide_moves") or [])}

        font_path = cfg.get("font", DEFAULT_FONT)
        self._font_path = font_path if os.path.exists(font_path) else None
        if self._font_path is None:
            print(f"[hud] 找不到中文字体 {font_path}，中文改用英文显示")

    def _name(self, move):
        return self.names_zh.get(move.name, move.name)

    def setup_window(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        if self.topmost:
            cv2.setWindowProperty(self.window, cv2.WND_PROP_TOPMOST, 1)
        if self.borderless:
            self._make_borderless()

    def _make_borderless(self):
        """去掉标题栏（OpenCV 没有直接接口，用 Win32 改窗口样式）。"""
        try:
            import ctypes

            user32 = ctypes.windll.user32
            hwnd = user32.FindWindowW(None, self.window)
            if not hwnd:
                return
            GWL_STYLE = -16
            WS_CAPTION = 0x00C00000
            style = user32.GetWindowLongW(hwnd, GWL_STYLE)
            user32.SetWindowLongW(hwnd, GWL_STYLE, style & ~WS_CAPTION)
        except Exception as exc:
            print(f"[hud] 去边框失败：{exc!r}")

    # ------------------------------------------------------------ 绘制
    def draw(self, frame, s):
        """frame: 镜像后的 BGR 画面；s: 状态字典（见 app.py 的 _hud_state）。"""
        if not self.show:
            return frame
        out = frame.copy()
        h, w = out.shape[:2]
        texts = []  # (x, y, text, size, bgr)

        self._draw_hands(out, s, texts)
        self._draw_stick(out, s, texts, h)
        self._draw_buttons(out, s, texts, w, h)
        self._draw_history(out, s, texts, w)
        self._draw_move_bars(out, s, texts, w)
        self._draw_trigger(out, s, texts, w, h)
        self._draw_flash(out, s, w)
        self._draw_stats(out, s, texts)

        return render_texts(out, texts, self._font_path)

    def _draw_hands(self, img, s, texts):
        for side, color in (("left", (60, 220, 255)), ("right", (255, 160, 60))):
            hand = s.get(side)
            if hand is None or not hand.present:
                continue
            x1, y1, x2, y2 = [int(v) for v in hand.box]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            kpts = hand.kpts
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, (int(kpts[a, 0]), int(kpts[a, 1])), (int(kpts[b, 0]), int(kpts[b, 1])), color, 1, cv2.LINE_AA)
            for i in range(21):
                cv2.circle(img, (int(kpts[i, 0]), int(kpts[i, 1])), 2, (255, 255, 255), -1, cv2.LINE_AA)
            texts.append((x1, max(0, y1 - 22), f"{'左手' if side == 'left' else '右手'} {hand.cls} {hand.score:.2f}", 16, color))

            if side == "left" and hand.cls in ("one", "thumb"):
                a, b = (4, 2) if hand.cls == "thumb" else (8, 5)
                p0 = (int(kpts[a, 0]), int(kpts[a, 1]))
                v = np.array([kpts[a, 0] - kpts[b, 0], kpts[a, 1] - kpts[b, 1]], np.float32)
                n = float(np.linalg.norm(v))
                if n > 1e-3:
                    p1 = (int(p0[0] + v[0] / n * 60), int(p0[1] + v[1] / n * 60))
                    cv2.arrowedLine(img, p0, p1, (0, 255, 255), 3, cv2.LINE_AA, tipLength=0.3)

    def _draw_stick(self, img, s, texts, h):
        cx, cy, r = 70, h - 70, 42
        cv2.circle(img, (cx, cy), r, (90, 90, 90), 2, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 8, (90, 90, 90), -1, cv2.LINE_AA)
        offsets = {"L": (-r, 0), "U": (0, -r), "R": (r, 0), "D": (0, r)}
        state = s.get("stick", "N")
        for key, (dx, dy) in offsets.items():
            px, py = cx + dx, cy + dy
            if key == state:
                cv2.circle(img, (px, py), 14, (60, 220, 255), -1, cv2.LINE_AA)
            else:
                cv2.circle(img, (px, py), 10, (70, 70, 70), 1, cv2.LINE_AA)
        texts.append((cx - r, cy + r + 4, f"摇杆 {STATE_ARROW.get(state, state)}", 15, (220, 220, 220)))

    def _draw_buttons(self, img, s, texts, w, h):
        held = s.get("button")
        for i, name in enumerate(("A", "B", "C", "D")):
            cx = w - 210 + i * 52
            cy = h - 50
            if held == name:
                cv2.circle(img, (cx, cy), 20, (60, 220, 255), -1, cv2.LINE_AA)
                cv2.circle(img, (cx, cy), 20, (255, 255, 255), 2, cv2.LINE_AA)
            else:
                cv2.circle(img, (cx, cy), 20, (90, 90, 90), 2, cv2.LINE_AA)
            texts.append((cx - 7, cy - 12, name, 20, (255, 255, 255) if held == name else (180, 180, 180)))

    def _draw_history(self, img, s, texts, w):
        now = s.get("now", time.perf_counter())
        x = 12
        y = 10
        cv2.rectangle(img, (x - 6, y - 4), (min(w - 170, x + 420), y + 30), (30, 30, 30), -1)
        for ts, sym in s.get("history", []):
            if now - ts > self.history_seconds:
                continue
            texts.append((x, y, sym, 20, (240, 240, 240)))
            x += 24
            if x > w - 180:
                break

    def _draw_move_bars(self, img, s, texts, w):
        probs = s.get("probs")
        if probs is None:
            return
        x0 = w - 158
        y0 = 56
        bar_w = 100
        y = y0
        for move in self.moves.values():
            if move.idx == 0 or move.name in self.hidden:
                continue
            p = float(probs[move.idx])
            tau = float(s.get("tau", {}).get(move.idx, 0.6))
            cv2.rectangle(img, (x0 + 50, y + 4), (x0 + 50 + bar_w, y + 18), (50, 50, 50), -1)
            color = (60, 220, 255) if p < tau else (60, 255, 120)
            cv2.rectangle(img, (x0 + 50, y + 4), (x0 + 50 + int(bar_w * min(1.0, p)), y + 18), color, -1)
            cv2.line(img, (x0 + 50 + int(bar_w * tau), y + 2), (x0 + 50 + int(bar_w * tau), y + 20), (255, 255, 255), 1)
            texts.append((x0, y, self._name(move), 15, (230, 230, 230)))
            y += 26

    def _draw_trigger(self, img, s, texts, w, h):
        ev = s.get("trigger")
        if not ev:
            return
        age = s.get("now", time.perf_counter()) - ev["ts"]
        if age > 1.2:
            return
        move = self.moves[ev["idx"]]
        if move.name in self.hidden:
            return
        name = self._name(move)
        is_super = move.name in SUPER_MOVES
        size = int(44 + 26 * max(0.0, 1.0 - age / 0.35)) if is_super else 38
        color = (200, 90, 255) if is_super else (60, 220, 255)
        texts.append((max(10, w // 2 - 90), h // 2 - 60, f"{name}！", size, color))

    def _draw_flash(self, img, s, w):
        """摇杆状态一变就在右上角闪一下色块，手机 240fps 慢动作里靠它对齐时间。"""
        ts = s.get("stick_change_ts")
        now = s.get("now", time.perf_counter())
        x1, y1, x2, y2 = w - 68, 8, w - 8, 44
        if ts is not None and 0.0 <= now - ts < self.flash_seconds:
            cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), -1)
        else:
            cv2.rectangle(img, (x1, y1), (x2, y2), (70, 70, 70), 1)

    def _draw_stats(self, img, s, texts):
        lines = [
            f"FPS {s.get('fps', 0):.0f}  检测 {s.get('det_ms', 0):.1f}ms  端到端 {s.get('e2e_ms', 0):.0f}ms",
            f"检测器 {s.get('detector', '-')}  搓招 {s.get('engine', '-')}  朝向 {'左' if s.get('facing_left') else '右'}",
        ]
        for i, line in enumerate(lines):
            texts.append((12, 44 + i * 20, line, 15, (200, 200, 200)))
