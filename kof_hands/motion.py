"""搓招推理：30Hz 采样左手特征 -> 48 步窗口 -> 各招式概率。

两种后端，接口一致（infer(window, hz) -> (probs[NM+1], progress)）：
- OnnxMotion：服务器交付的 motion_seq.onnx，读最后一步的 softmax(early_logits)；
- RuleMotion：规则解析器（优先用服务器交付的 rule_parser.py，否则用本地替身）。
角色面朝左时，调用方先把特征的 p_L / p_R 对调再传进来。
"""

import importlib.util
import os
import time
from collections import deque

import numpy as np

from .rule_parser import RuleParser


def _softmax(x):
    x = np.asarray(x, np.float64)
    x = x - x.max()
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)


class OnnxMotion:
    def __init__(self, model_path, nm, log=print):
        import onnxruntime as ort

        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]
        self.nm = nm
        dummy = np.zeros((1, 48, 6), np.float32)
        for _ in range(5):
            self.sess.run(None, {self.input: dummy})
        log(f"[motion] onnx 加载 {model_path} 输出 {self.out_names}")

    def infer(self, window, hz):
        x = np.asarray(window, np.float32)[None]
        outs = dict(zip(self.out_names, self.sess.run(None, {self.input: x})))
        early = outs.get("early_logits")
        if early is None:
            early = list(outs.values())[1]
        probs = _softmax(early[0, -1])

        progress = 0.0
        if "progress" in outs:
            progress = float(np.asarray(outs["progress"]).reshape(-1)[-1])
        return probs, progress


class RuleMotion:
    def __init__(self, moves, server_path=None, log=print):
        self.parser = RuleParser(moves)
        self.source = "local"
        if server_path and os.path.exists(server_path):
            try:
                spec = importlib.util.spec_from_file_location("server_rule_parser", server_path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                cls = getattr(mod, "RuleParser", None)
                if cls is not None and hasattr(cls, "parse"):
                    self.parser = cls(moves)
                    self.source = server_path
                else:
                    log("[motion] 服务器 rule_parser.py 里没有 RuleParser(moves).parse()，先用本地替身")
            except Exception as exc:  # 服务器版本接口不同就退回本地替身，不影响主流程
                log(f"[motion] 服务器 rule_parser.py 加载失败（{exc!r}），先用本地替身")
        log(f"[motion] 规则解析器: {self.source}")

    def infer(self, window, hz):
        return self.parser.parse(window, hz)


class MotionEngine:
    def __init__(self, cfg, moves, feature_ref, log=print):
        self._cfg = cfg
        self._log = log
        self.hz = float(cfg.get("hz", 30))
        self.window = int(cfg.get("window", 48))
        self.read_window_s = float(cfg.get("read_window_s", 0.3))
        self.fref = feature_ref
        self.moves = moves
        self.nm = max(moves)

        kind = cfg.get("engine", "auto")
        model = cfg.get("model")
        if kind in ("onnx", "auto") and model and os.path.exists(model):
            self.backend = OnnxMotion(model, self.nm, log)
            self.kind = "onnx"
        else:
            self.backend = RuleMotion(moves, cfg.get("rule_parser"), log)
            self.kind = "rule"
        log(f"[motion] 引擎: {self.kind}")

        self._hist = deque(maxlen=self.window)
        self._prob_hist = deque(maxlen=128)
        self.last_probs = np.zeros(self.nm + 1, np.float32)
        self.last_probs[0] = 1.0
        self.last_progress = 0.0
        self.latency_ms = 0.0

    def step(self, feat6, ts):
        """压入一个 30Hz 特征并推理一次，返回当前各招式概率。"""
        self._hist.append(np.asarray(feat6, np.float32))
        window = self.fref.build_window(np.array(self._hist))
        t0 = time.perf_counter()
        probs, progress = self.backend.infer(window, self.hz)
        self.latency_ms = (time.perf_counter() - t0) * 1000.0
        self.last_probs = probs
        self.last_progress = progress
        self._prob_hist.append((ts, probs))
        return probs

    def recent_max(self, now=None):
        """最近 read_window_s 内每个招式的最大概率（按键时读这个）。"""
        if not self._prob_hist:
            return self.last_probs
        now = self._prob_hist[-1][0] if now is None else now
        out = np.zeros(self.nm + 1, np.float32)
        for ts, probs in self._prob_hist:
            if now - ts <= self.read_window_s:
                out = np.maximum(out, probs)
        return out

    def reset(self):
        self._hist.clear()
        self._prob_hist.clear()
        self.last_probs = np.zeros(self.nm + 1, np.float32)
        self.last_probs[0] = 1.0
        self.last_progress = 0.0

    def switch(self, kind):
        """运行时在模型和规则之间切换（热键 M）。"""
        model = self._cfg.get("model")
        if kind == "onnx":
            if not (model and os.path.exists(model)):
                self._log(f"[motion] 没有 {model}，保持规则引擎")
                return self.kind
            self.backend = OnnxMotion(model, self.nm, self._log)
            self.kind = "onnx"
        else:
            self.backend = RuleMotion(self.moves, self._cfg.get("rule_parser"), self._log)
            self.kind = "rule"
        self.reset()
        self._log(f"[motion] 切换到 {self.kind}")
        return self.kind
