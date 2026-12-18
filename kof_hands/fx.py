"""AR 特效：招式触发时在右手位置喷出火焰粒子，超必杀闪白 + 画面轻微震动。

粒子系统是自己写的：每个粒子有位置、速度、寿命，颜色随寿命从亮到暗；
先画到一张黑底图层上，再用加法混合叠回画面，最后加一层高斯模糊做辉光。
"""

import cv2
import numpy as np


class ParticleSystem:
    def __init__(self, cfg):
        self.enabled = bool(cfg.get("enabled", True))
        self.n = int(cfg.get("particles_per_trigger", 90))
        self.colors = cfg.get("colors", {})
        self.flash_on_super = bool(cfg.get("flash_on_super", True))
        self._rng = np.random.default_rng(0)

        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros((0,), np.float32)
        self.max_life = np.zeros((0,), np.float32)
        self.col = np.zeros((0, 3), np.float32)
        self.flash = 0.0
        self.shake = 0.0

    def trigger(self, move_name, x, y, is_super=False):
        if not self.enabled:
            return
        rgb = self.colors.get(move_name, [255, 140, 40])
        bgr = np.array(rgb[::-1], np.float32)
        n = self.n
        angles = self._rng.uniform(0, 2 * np.pi, n)
        speeds = self._rng.uniform(60, 320, n)
        self.pos = np.vstack([self.pos, np.tile(np.array([x, y], np.float32), (n, 1))])
        self.vel = np.vstack(
            [
                self.vel,
                np.stack(
                    [np.cos(angles) * speeds, np.sin(angles) * speeds - 120.0], axis=1
                ).astype(np.float32),
            ]
        )
        life = self._rng.uniform(0.35, 0.9, n).astype(np.float32)
        self.life = np.concatenate([self.life, life])
        self.max_life = np.concatenate([self.max_life, life])
        self.col = np.vstack([self.col, np.tile(bgr, (n, 1))])
        if is_super and self.flash_on_super:
            self.flash = 0.25
            self.shake = 0.35

    def update(self, dt):
        if not self.enabled or len(self.life) == 0:
            self.flash = max(0.0, self.flash - dt)
            self.shake = max(0.0, self.shake - dt)
            return
        self.pos += self.vel * dt
        self.vel *= max(0.0, 1.0 - 2.2 * dt)
        self.vel[:, 1] -= 260.0 * dt          # 火焰往上飘
        self.life -= dt
        keep = self.life > 0
        self.pos, self.vel = self.pos[keep], self.vel[keep]
        self.life, self.max_life = self.life[keep], self.max_life[keep]
        self.col = self.col[keep]
        self.flash = max(0.0, self.flash - dt)
        self.shake = max(0.0, self.shake - dt)

    def draw(self, frame):
        if not self.enabled:
            return frame
        out = frame
        if len(self.life):
            overlay = np.zeros_like(frame)
            ratio = np.clip(self.life / np.maximum(self.max_life, 1e-6), 0.0, 1.0)
            for (x, y), r, c in zip(self.pos, ratio, self.col):
                color = tuple(float(v) * float(r) for v in c)
                radius = int(2 + 6 * r)
                cv2.circle(overlay, (int(x), int(y)), radius, color, -1, cv2.LINE_AA)
            glow = cv2.GaussianBlur(overlay, (0, 0), 9)
            out = cv2.add(out, cv2.add(overlay, cv2.convertScaleAbs(glow, alpha=0.6)))
        if self.flash > 0:
            a = min(0.6, self.flash * 2.5)
            white = np.full_like(out, 255)
            out = cv2.addWeighted(out, 1.0 - a, white, a, 0)
        if self.shake > 0:
            dx, dy = self._rng.uniform(-6, 6, 2) * (self.shake / 0.35)
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            out = cv2.warpAffine(out, m, (out.shape[1], out.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        return out
