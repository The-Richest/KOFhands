"""摇杆特征计算（左手）。

优先复用服务器交付的 models/seq/feature_ref.py —— local.md 要求不要自己重写公式。
服务器模型还没交付时，用这里按 CODEX_TASK.md 第 2.2 节写的临时实现顶上；
feature_ref.py 一旦到位，FeatureRef 会自动切过去，并在启动日志里打印用的是哪一份。

特征（每个时间步 6 维）：[p_N, p_L, p_U, p_R, p_D, present]
"""

import importlib.util
import os

import numpy as np

CLASSES = ["fist", "palm", "one", "peace", "three", "thumb", "other"]
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}

KAPPA = 4.0
DIR_ANGLES = {"L": 180.0, "U": 270.0, "R": 0.0, "D": 90.0}  # 镜像画面坐标，y 向下
DIR_ORDER = ["L", "U", "R", "D"]
PROB_ORDER = ["N", "L", "U", "R", "D"]
WINDOW = 48
NEUTRAL_FEAT = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], np.float32)


def _local_stick_probs(cls, score, kpts21):
    """按 CODEX_TASK.md 2.2 的公式算 5 维摇杆概率 [p_N, p_L, p_U, p_R, p_D]。"""
    name = cls if isinstance(cls, str) else CLASSES[int(cls)]
    kpts = np.asarray(kpts21, np.float32)
    if name == "thumb":
        v = kpts[4, :2] - kpts[2, :2]
    elif name == "one":
        v = kpts[8, :2] - kpts[5, :2]
    else:
        return np.array([1.0, 0.0, 0.0, 0.0, 0.0], np.float32)

    theta = float(np.arctan2(v[1], v[0]))
    logits = np.array(
        [KAPPA * np.cos(theta - np.deg2rad(DIR_ANGLES[k])) for k in DIR_ORDER],
        np.float64,
    )
    logits -= logits.max()
    m = np.exp(logits)
    m /= m.sum()

    p = np.empty(5, np.float32)
    p[0] = 1.0 - float(score)
    p[1:] = float(score) * m
    return p


def _local_build_window(history, window=WINDOW):
    """把历史特征整理成 [48, 6]，不足的在前面补 [1,0,0,0,0,0]，最新的在最后。"""
    h = np.asarray(history, np.float32).reshape(-1, 6)
    if len(h) >= window:
        return np.ascontiguousarray(h[-window:])
    pad = np.tile(NEUTRAL_FEAT, (window - len(h), 1))
    return np.ascontiguousarray(np.vstack([pad, h]))


class FeatureRef:
    """统一封装：服务器 feature_ref.py 在就用它，否则用本地临时实现。"""

    def __init__(self, path=None):
        self.source = "local-fallback"
        self._mod = None
        self._cls_as_id = True
        if path and os.path.exists(path):
            spec = importlib.util.spec_from_file_location("server_feature_ref", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._mod = mod
            self.source = path

    def stick_probs(self, cls, score, kpts21):
        if self._mod is None:
            return _local_stick_probs(cls, score, kpts21)
        try:
            if self._cls_as_id:
                return np.asarray(
                    self._mod.stick_probs(CLASS_ID[cls] if isinstance(cls, str) else int(cls), score, kpts21),
                    np.float32,
                )
            return np.asarray(self._mod.stick_probs(cls, score, kpts21), np.float32)
        except (KeyError, IndexError, TypeError, ValueError):
            # 服务器实现对类别参数的形式可能不同（id 或名字），第一次失败后换另一种再试
            self._cls_as_id = not self._cls_as_id
            return self.stick_probs(cls, score, kpts21)

    def build_window(self, history, window=WINDOW):
        if self._mod is None:
            return _local_build_window(history, window)
        try:
            return np.asarray(self._mod.build_window(history), np.float32)
        except TypeError:
            return np.asarray(self._mod.build_window(np.asarray(history, np.float32)), np.float32)


def make_feat(probs, present):
    """5 维摇杆概率 + present 拼成 6 维特征。"""
    f = np.empty(6, np.float32)
    f[:5] = probs
    f[5] = 1.0 if present else 0.0
    return f


def swap_lr(probs):
    """角色面朝左时，把 p_L 和 p_R 对调后再喂给搓招模型。"""
    p = np.array(probs, np.float32)
    p[1], p[3] = p[3], p[1]
    return p
