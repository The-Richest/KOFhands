# KOF·Hands

用摄像头识别双手手势，将方向和按键映射到虚拟 Xbox 360 手柄。仓库包含 320 输入的 YOLO26n-pose 手势检测模型和 CausalTCN 搓招模型，默认可在 CPU 上推理。

## Windows 快速运行

准备 Python 3.10（64 位）和摄像头。在仓库根目录打开 PowerShell，执行以下命令即可预览识别效果，无需安装手柄驱动。

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m kof_hands.app --dummy-pad
```

需要输出手柄信号时，安装 ViGEmBus 驱动和 vgamepad，然后启动完整模式。

```powershell
.\.venv\Scripts\python.exe -m pip install vgamepad==0.2.0
.\.venv\Scripts\python.exe -m kof_hands.app
```

如已配置兼容的 CUDA 和 cuDNN，可将 requirements.txt 中的 onnxruntime 换成 onnxruntime-gpu 后在新环境中安装。启动时检查终端显示的推理后端。摄像头打不开时，在 config.yaml 中调整 camera.index。

## 操作

- 镜像画面左半侧用拇指指向控制方向，收手回中。
- 右半侧握拳待机，拇指、张开手掌、食指、剪刀手分别对应 A、B、C、D。手柄映射依次为 A、B、X、Y。
- 在预览窗口按 F 翻转朝向，H 切换信息显示，M 切换模型与规则，Q 或 Esc 退出。
