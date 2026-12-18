"""摄像头采集线程：只保留最新一帧，旧帧直接丢掉，避免排队带来的延迟。"""

import threading
import time

import cv2


class Camera:
    def __init__(self, cfg):
        self.index = int(cfg.get("index", 0))
        self.backend = cv2.CAP_DSHOW if cfg.get("backend", "dshow") == "dshow" else cv2.CAP_ANY
        self.width = int(cfg.get("width", 640))
        self.height = int(cfg.get("height", 480))
        self.fps_target = float(cfg.get("fps", 60))
        self.mjpg = bool(cfg.get("mjpg", True))
        self.buffer_size = int(cfg.get("buffer_size", 1))

        self._cap = None
        self._lock = threading.Lock()
        self._frame = None
        self._ts = 0.0
        self._frame_id = 0
        self._stop = threading.Event()
        self._thread = None

        self.fps = 0.0          # 实际采集帧率
        self.actual = {}        # 启动时打印用的实际参数

    def start(self):
        cap = cv2.VideoCapture(self.index, self.backend)
        if not cap.isOpened():
            raise RuntimeError(f"摄像头 {self.index} 打不开")
        if self.mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps_target)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, self.buffer_size)
        except cv2.error:
            pass

        self.actual = {
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": cap.get(cv2.CAP_PROP_FPS),
            "fourcc": int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii", "replace"),
        }
        print(f"[camera] index={self.index} 实际参数: {self.actual}")

        self._cap = cap
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        t_window = time.perf_counter()
        n = 0
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue
            ts = time.perf_counter()
            with self._lock:
                self._frame = frame
                self._ts = ts
                self._frame_id += 1
            n += 1
            if ts - t_window >= 0.5:
                self.fps = n / (ts - t_window)
                n = 0
                t_window = ts

    def read(self):
        """返回 (frame_bgr 副本, 采集时间戳, 帧号)；还没有帧时返回 (None, 0.0, 0)。"""
        with self._lock:
            if self._frame is None:
                return None, 0.0, 0
            return self._frame.copy(), self._ts, self._frame_id

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._cap is not None:
            self._cap.release()
            self._cap = None
