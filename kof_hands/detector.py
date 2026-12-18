"""检测器封装：统一接口 detect(frame_bgr) -> List[Hand]，坐标都映射回原图。

- OnnxPoseDetector：服务器交付的 YOLO26n-pose。默认按端到端输出 [1,300,6+21*3]
  解码（不需要 NMS）；如果实际给的是原始格式 [1,4+nc+21*3,anchors]，就自己做 NMS。
  实际格式以服务器的 MANIFEST.md 为准，启动时会打印一次输出形状。
- MediaPipeDetector：替身。MediaPipe Gesture Recognizer + 关键点几何规则，
  服务器模型到达之前先把整条流水线跑通，之后作为本地对比实验的基线。
  几何规则参考 MediaPipe 官方的手指伸展判据（指尖到手腕的距离 / 关节夹角），
  属于本项目自己写的简化版本。
"""

import os
import time
import urllib.request
from dataclasses import dataclass

import cv2
import numpy as np

from .features import CLASS_ID, CLASSES

MEDIAPIPE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)

# MediaPipe 官方手势名 -> 我们的 7 类
GESTURE_MAP = {
    "Closed_Fist": "fist",
    "Open_Palm": "palm",
    "Pointing_Up": "one",
    "Victory": "peace",
    "Thumb_Up": "thumb",
    "Thumb_Down": "thumb",
}

# 手指关键点索引：(mcp, pip, dip, tip)
FINGERS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
THUMB = (1, 2, 3, 4)
WRIST = 0


@dataclass
class Hand:
    box: np.ndarray     # [x1, y1, x2, y2]，原图像素坐标
    cls: str            # fist/palm/one/peace/three/thumb/other
    cls_id: int
    score: float
    kpts: np.ndarray    # [21, 3]，x/y 原图像素坐标，第三列是关键点置信度

    @property
    def center(self):
        return (float(self.box[0] + self.box[2]) / 2, float(self.box[1] + self.box[3]) / 2)

    @property
    def area(self):
        return float(max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1]))


def ensure_mediapipe_model(path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"[mediapipe] 下载 gesture_recognizer.task -> {path}")
    urllib.request.urlretrieve(MEDIAPIPE_MODEL_URL, path)
    return path


# ---------------------------------------------------------------- ONNX 检测器

def _ensure_cuda_dlls():
    """让 onnxruntime 找得到 cuDNN / cuBLAS / cudart。

    pip 装的 nvidia-* 包把 DLL 放在 site-packages/nvidia/*/bin，不在默认搜索路径上；
    cudart / cufft 又只在 CUDA Toolkit 的 bin 里。Python 3.8+ 的 ctypes 走
    LOAD_LIBRARY_SEARCH_DEFAULT_DIRS，不搜 PATH，所以必须用 os.add_dll_directory
    显式登记目录，否则 CUDA 后端会被静默降级成 CPU。
    """
    import glob
    import site

    import onnxruntime as ort

    dirs = []
    for base in site.getsitepackages():
        dirs += glob.glob(os.path.join(base, "nvidia", "*", "bin"))
    for env_dir in os.environ.get("PATH", "").split(os.pathsep):
        if os.path.isdir(env_dir) and os.path.basename(env_dir).lower() == "bin":
            if glob.glob(os.path.join(env_dir, "cudart64*.dll")):
                dirs.append(env_dir)

    for dll_dir in dirs:
        if dll_dir not in os.environ.get("PATH", ""):
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(dll_dir)
        except OSError:
            pass

    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass


def _has_tensorrt():
    """TensorRT 库不在就直接跳过，否则 ORT 会打一堆错误日志还白等两秒。"""
    import ctypes

    for dll in ("nvinfer_10.dll", "nvinfer.dll"):
        try:
            ctypes.WinDLL(dll)
            return True
        except OSError:
            continue
    return False


def _candidate_providers(cfg):
    """按配置顺序给出候选后端：[(名字, providers 参数)]。"""
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    out = []
    for name in cfg.get("providers", ["tensorrt", "cuda", "cpu"]):
        if name == "tensorrt" and "TensorrtExecutionProvider" in available and _has_tensorrt():
            out.append(
                (
                    "tensorrt",
                    [
                        (
                            "TensorrtExecutionProvider",
                            {
                                "trt_fp16_enable": bool(cfg.get("trt_fp16", True)),
                                "trt_engine_cache_enable": True,
                                "trt_engine_cache_path": cfg.get("trt_cache", ".cache/trt"),
                            },
                        ),
                        "CUDAExecutionProvider",
                        "CPUExecutionProvider",
                    ],
                )
            )
        elif name == "cuda" and "CUDAExecutionProvider" in available:
            out.append(("cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"]))
        elif name == "cpu":
            out.append(("cpu", ["CPUExecutionProvider"]))
    if not out:
        out.append(("cpu", ["CPUExecutionProvider"]))
    return out


def make_session(model_path, cfg, log=print):
    """逐个尝试后端，并确认真的用上了（ORT 失败时会悄悄退回 CPU）。"""
    import onnxruntime as ort

    _ensure_cuda_dlls()
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    for name, providers in _candidate_providers(cfg):
        try:
            sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)
        except Exception as exc:
            log(f"[detector] {name} 后端创建失败：{exc!r}")
            continue
        wanted = providers[0] if isinstance(providers[0], str) else providers[0][0]
        if wanted not in sess.get_providers():
            log(f"[detector] {name} 不可用（实际后端 {sess.get_providers()}），试下一个")
            continue
        log(f"[detector] 推理后端: {name}")
        return sess
    raise RuntimeError("没有可用的推理后端")


class OnnxPoseDetector:
    def __init__(self, model_path, cfg, imgsz=None, log=print):
        self.name = "onnx"
        self.imgsz = int(imgsz or cfg.get("imgsz", 320))
        self.score_thres = float(cfg.get("score_thres", 0.35))
        self.nms_iou = float(cfg.get("nms_iou", 0.6))
        self._log = log
        self._warned = False

        self.sess = make_session(model_path, cfg, log)
        self.input_name = self.sess.get_inputs()[0].name
        self.output_names = [o.name for o in self.sess.get_outputs()]
        log(f"[detector] onnx 加载 {model_path} imgsz={self.imgsz} providers={self.sess.get_providers()}")

        dummy = np.zeros((1, 3, self.imgsz, self.imgsz), np.float32)
        for _ in range(int(cfg.get("warmup_runs", 10))):
            self.sess.run(None, {self.input_name: dummy})
        out = self.sess.run(None, {self.input_name: dummy})[0]
        log(f"[detector] 输出形状 {out.shape}，字段按 x1,y1,x2,y2,score,cls + 21*(kx,ky,kconf) 解码")

    def _letterbox(self, img):
        h, w = img.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        new_w, new_h = int(round(w * r)), int(round(h * r))
        dw = (self.imgsz - new_w) / 2
        dh = (self.imgsz - new_h) / 2
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return canvas, r, left, top

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        canvas, r, left, top = self._letterbox(frame_bgr)
        blob = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).transpose(2, 0, 1)[None]
        blob = np.ascontiguousarray(blob, dtype=np.float32) / 255.0
        outs = self.sess.run(None, {self.input_name: blob})

        out = outs[0]
        if out.ndim == 3 and out.shape[2] > 1000:
            rows = self._decode_raw(out[0].T)
        else:
            rows = self._decode_e2e(out[0])

        hands = []
        for row in rows:
            box = row[:4].astype(np.float32)
            score = float(row[4])
            cls_id = int(row[5])
            kpts = row[6:].reshape(21, 3).astype(np.float32)
            box[0::2] = (box[0::2] - left) / r
            box[1::2] = (box[1::2] - top) / r
            kpts[:, 0] = (kpts[:, 0] - left) / r
            kpts[:, 1] = (kpts[:, 1] - top) / r
            box[0::2] = np.clip(box[0::2], 0, w)
            box[1::2] = np.clip(box[1::2], 0, h)
            kpts[:, 0] = np.clip(kpts[:, 0], 0, w)
            kpts[:, 1] = np.clip(kpts[:, 1], 0, h)
            cls_id = int(np.clip(cls_id, 0, len(CLASSES) - 1))
            hands.append(Hand(box, CLASSES[cls_id], cls_id, score, kpts))
        return hands

    def _decode_e2e(self, rows):
        """端到端输出 [N, 6+63]：x1,y1,x2,y2,score,cls + 21*(kx,ky,kconf)。"""
        if rows.shape[1] != 6 + 21 * 3 and not self._warned:
            self._log(f"[detector] 警告：端到端输出列数 {rows.shape[1]} != {6 + 21 * 3}，请核对 MANIFEST.md")
            self._warned = True
        keep = rows[:, 4] >= self.score_thres
        return rows[keep]

    def _decode_raw(self, rows):
        """原始输出 [anchors, 4+nc+63]：cx,cy,w,h + 各类分数 + 21*(kx,ky,kconf)，需要 NMS。"""
        nc = len(CLASSES)
        scores_all = rows[:, 4 : 4 + nc]
        cls_ids = scores_all.argmax(1)
        scores = scores_all.max(1)
        keep = scores >= self.score_thres
        rows, scores, cls_ids = rows[keep], scores[keep], cls_ids[keep]
        if len(rows) == 0:
            return np.zeros((0, 6 + 21 * 3), np.float32)

        boxes = rows[:, :4].copy()
        boxes[:, 0] -= boxes[:, 2] / 2
        boxes[:, 1] -= boxes[:, 3] / 2
        boxes[:, 2] += boxes[:, 0]
        boxes[:, 3] += boxes[:, 1]

        picked = []
        for c in np.unique(cls_ids):
            idx = np.where(cls_ids == c)[0]
            nms = cv2.dnn.NMSBoxes(
                boxes[idx].tolist(), scores[idx].tolist(), self.score_thres, self.nms_iou
            )
            if len(nms):
                picked.extend(idx[np.array(nms).reshape(-1)].tolist())

        out = np.zeros((len(picked), 6 + 21 * 3), np.float32)
        for i, j in enumerate(picked):
            out[i, :4] = boxes[j]
            out[i, 4] = scores[j]
            out[i, 5] = cls_ids[j]
            out[i, 6:] = rows[j, 4 + nc :]
        return out


# ------------------------------------------------------------ MediaPipe 替身

def _angle_deg(a, b, c):
    """顶点 b 处的夹角（度）。"""
    v1, v2 = a - b, c - b
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def finger_states(kpts):
    """返回 (thumb, index, middle, ring, pinky) 是否伸直。"""
    xy = np.asarray(kpts)[:, :2]
    ext = {}
    for name, (mcp, pip, dip, tip) in FINGERS.items():
        straight = _angle_deg(xy[mcp], xy[pip], xy[tip]) > 140.0
        reach = np.linalg.norm(xy[tip] - xy[WRIST]) > np.linalg.norm(xy[pip] - xy[WRIST]) * 1.05
        ext[name] = bool(straight and reach)
    mcp, pip, dip, tip = THUMB
    thumb_straight = _angle_deg(xy[mcp], xy[pip], xy[tip]) > 135.0
    palm = np.linalg.norm(xy[WRIST] - xy[FINGERS["middle"][0]]) + 1e-6
    thumb_out = np.linalg.norm(xy[tip] - xy[FINGERS["index"][0]]) / palm > 0.55
    ext["thumb"] = bool(thumb_straight and thumb_out)
    return ext["thumb"], ext["index"], ext["middle"], ext["ring"], ext["pinky"]


def classify_by_keypoints(kpts):
    """关键点几何规则 -> 7 类之一。"""
    thumb, index, middle, ring, pinky = finger_states(kpts)
    if index and not middle and not ring and not pinky and not thumb:
        return "one"
    if thumb and not index and not middle and not ring and not pinky:
        return "thumb"
    if index and middle and not ring and not pinky and not thumb:
        return "peace"
    if index and middle and ring and not pinky and not thumb:
        return "three"
    if index and middle and ring and pinky:
        return "palm"
    if not (thumb or index or middle or ring or pinky):
        return "fist"
    return "other"


class MediaPipeDetector:
    def __init__(self, cfg, log=print):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self.name = "mediapipe"
        self._mp = mp
        self.min_gesture_conf = float(cfg.get("min_gesture_conf", 0.6))
        self.three_by_keypoints = bool(cfg.get("three_by_keypoints", True))
        self.geo_score = float(cfg.get("geo_score", 0.75))
        self._ts_ms = 0

        model_path = ensure_mediapipe_model(cfg.get("model", "models/mediapipe/gesture_recognizer.task"))
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=float(cfg.get("min_detect_conf", 0.5)),
            min_hand_presence_confidence=float(cfg.get("min_detect_conf", 0.5)),
            min_tracking_confidence=float(cfg.get("min_detect_conf", 0.5)),
        )
        self.rec = vision.GestureRecognizer.create_from_options(options)
        log(f"[detector] mediapipe 替身加载 {model_path}")

    def detect(self, frame_bgr):
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._ts_ms = max(self._ts_ms + 1, int(time.time() * 1000))
        result = self.rec.recognize_for_video(image, self._ts_ms)

        hands = []
        for i, landmarks in enumerate(result.hand_landmarks or []):
            kpts = np.array([[lm.x * w, lm.y * h, 1.0] for lm in landmarks], np.float32)
            gesture, gscore = "None", 0.0
            if result.gestures and i < len(result.gestures) and result.gestures[i]:
                g = result.gestures[i][0]
                gesture, gscore = g.category_name, float(g.score)

            geo = classify_by_keypoints(kpts)
            if self.three_by_keypoints and geo == "three":
                cls, score = "three", self.geo_score
            elif gesture in GESTURE_MAP and gscore >= self.min_gesture_conf:
                cls, score = GESTURE_MAP[gesture], gscore
            else:
                cls, score = geo, self.geo_score

            x1, y1 = kpts[:, 0].min(), kpts[:, 1].min()
            x2, y2 = kpts[:, 0].max(), kpts[:, 1].max()
            mx, my = (x2 - x1) * 0.15, (y2 - y1) * 0.15
            box = np.array([x1 - mx, y1 - my, x2 + mx, y2 + my], np.float32)
            hands.append(Hand(box, cls, CLASS_ID[cls], score, kpts))
        return hands


def build_detector(cfg, log=print):
    """按 config.yaml 的 detector 字段构造检测器。"""
    kind = cfg.get("detector", "mediapipe")
    if kind == "onnx":
        onnx_cfg = cfg.get("onnx", {})
        imgsz = int(onnx_cfg.get("imgsz", 320))
        path = onnx_cfg["det_model_640"] if imgsz == 640 else onnx_cfg["det_model"]
        return OnnxPoseDetector(path, onnx_cfg, imgsz=imgsz, log=log)
    return MediaPipeDetector(cfg.get("mediapipe", {}), log=log)

