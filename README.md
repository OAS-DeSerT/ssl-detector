- # ssl-detector-master（Arduino UNO-Q 移植版）

  RoboCup Junior Soccer Vision（原 Open 赛项）视觉项目，移植自基于 Jetson Nano 的
  [ssl-detector](https://github.com/jgocm/ssl-detector) 开源项目（原版含 TensorRT / 模型训练产物 / Jetson 安装文档）。

  本目录只保留 **Arduino UNO-Q 上运行所需** 的内容，检测方案由 TensorRT SSD 模型
  推理改为 **OpenCV HSV 颜色检测**（黄色高尔夫球）。

  ## 目录结构

  ```
  ├── requirements.txt          # Python 依赖（板上重建环境用）
  ├── src/
  │   ├── test_main.py         # ★ UNO-Q 主入口：MJPG采集 + HSV小球检测 + 场地线 + 坐标定位
  │   ├── test_tflite.py            # TFLite主入口：原版ssdlite模型，球/门/机器人三类检测
  │   ├── object_detection_uno.py   # HSV颜色检测器（替代TensorRT DetectNet，保持调用接口兼容）
  │   ├── object_detection_tflite.py# TFLite检测器（跑原版model.tflite，接口与HSV版一致）
  │   ├── field_detection.py        # 场地边界/白线检测（垂直扫描线）
  │   ├── object_localization.py    # Camera像素反投影 + 关键点回归（sklearn）
  │   ├── test_camera.py           # GStreamer UDP 采集预览调试工具
  │   ├── test_mjpg.py        # 纯MJPG采集测速工具
  │   ├── camera_calibration.py     # 相机标定工具（控制层，备用）
  │   ├── entities.py / navigation.py / fsm.py / interface.py   # 机器人状态机/控制层（后续移植用）
  │   └── communication_proto.py / CommTypes_pb2.py             # 原protobuf UDP通信（备用，见下方说明）
  ├── configs/                  # 场地尺寸 + 相机标定参数（原Jetson标定结果，UNO标定后替换）
  ├── models/
  │   ├── ssl_labels.txt        # 检测标签
  │   ├── ssdlite_mobilenet_v2_300x300_ssl.tflite  # 原版SSD模型（TFLite，含NMS）
  │   └── regression_weights.txt# 检测框->像素回归权重（原方案，备用）
  └── communication/            # CommTypes.proto 及编译/网络配置脚本
  ```

  ## 板上环境

  测试环境：Python 3.13（Linux），依赖见 `requirements.txt`：

  ```bash
  python3 -m venv pyenv
  source pyenv/bin/activate
  pip install -r requirements.txt
  ```

  ## 运行

  ```bash
  cd src
  python3 test_main.py            # 主测试（HSV）：实时检测 + 场地坐标输出，按 q 退出
  python3 test_tflite.py          # 主测试（TFLite）：原版ssdlite模型，球/门/机器人三类
  python3 object_detection_uno.py # 仅小球HSV检测
  python3 test_mjpg.py            # 仅采集测FPS
  ```

  ### 路线A：跑原版 TFLite 模型（在UNO-Q上复现原版三类检测）

  模型 `models/ssdlite_mobilenet_v2_300x300_ssl.tflite` 取自原版项目（内置NMS后处理），
  板上部署三步：

  ```bash
  # 1. 装运行时（二选一；若cp313无轮子，用python3.11/3.10单独建venv）
  pip install ai-edge-litert
  # 或: pip install tflite-runtime --index-url https://google-coral.github.io/py-repo/
  
  # 2. 单检测器验证：看模型签名与类别id（球应报 class 1；若报 0，
  #    把 object_detection_tflite.py 的 class_id_offset 改为 1）
  python3 src/object_detection_tflite.py
  
  # 3. 完整管线实测帧率
  python3 src/test_tflite.py
  ```

  按实测 `Infer` 耗时判定：

  - **≤50ms（≥15 FPS）**：可直接以 TFLite 后端为主，进入数据重训阶段；
  - **50~120ms**：能跑，先隔帧推理，再考虑 int8 量化（路线B）；
  - **>120ms**：走 ncnn Vulkan（Adreno GPU）或 onnxruntime int8。

  注意：原模型权重是在 SSL 场地/视角下训练的，在 RCJ 场地上精度大概率下降；
  帧率过关后，重训数据集才是恢复三类检测精度的关键（PC上训练，板子只跑推理）。

  ### UNO-Q 实测基准（640×480 MJPG，2026-11）

  | 环节                              | 耗时            | 说明                                |
  | --------------------------------- | --------------- | ----------------------------------- |
  | NN 推理（TFLite FP32，4线程）     | ~112ms          | 已占帧预算85%，下一步靠int8重训提速 |
  | 场地线检测（numpy向量化后，隔帧） | ~11ms           | 向量化前为~104ms（纯Python逐像素）  |
  | 端到端                            | **7.4~7.7 FPS** | 球检测score 0.98+，位置抖动±0.5px   |

  线程数实测：4GB板 3线程与4线程统计打平（NN ~107~109ms，FPS ~7.8~8.0）；
  早期"2GB上3线程慢6%"的数据受每帧额外打印输出干扰，不可作数。
  **比赛多进程（视觉+控制+通信）建议固定 3 线程**：性能无损，留一核调度余量。
  2GB与4GB版本实测无差异（同一QRB2210 SoC，管线峰值内存<1GB，容量不构成瓶颈）；
  4GB价值在于多进程并发（视觉+控制+通信）与App Lab/Docker余量，不在推理帧率。

  ### 数据采集（标定/重训通用）

  ```bash
  python3 test_capture.py              # 自动模式：每2秒存一张到 data/capture/
  python3 test_capture.py 0 0          # 手动模式：按s存图，q退出
  ```

  - 相机设备按实际情况修改脚本中的 `cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)`。
  - 小球 HSV 阈值在 `object_detection_uno.py` 的 `lower_hsv / upper_hsv`（当前为
    黄色球：H 5~18, S 120~255, V 100~255），光照变化时需重调。
  - 最小检测面积 `min_area`（默认 450 像素²）可过滤远处噪点。

  ### 比赛部署配置（UNO-Q 单板承载视觉+控制+通信）

  - **内存**：全链路 ~1.0~1.2GB，2GB 版够用（webserver/football-vision 不上板）
  - **CPU**：NN 3线程 ~2.6核 + 采集/融合/策略/通信 ~0.5核 ≈ 3.1/4核，留一核余量
  - **架构**：视觉进程与控制进程分离；控制进程独立跑100Hz环（odom+IMU融合、指令下发），
    视觉8FPS只更新目标；控制进程监控视觉心跳，超时自动安全停车（watchdog）
  - **比赛模式**：无头（去imshow/print）、日志降级、加散热、nice -n -5 提控制进程优先级
  - **彩排**：全进程30分钟连跑，监控 free -h / top / 温度 / swapon -s

  ## 与原 Jetson 版的差异

  | 原版（Jetson Nano）                            | 本版（UNO-Q）                                            |
  | ---------------------------------------------- | -------------------------------------------------------- |
  | TensorRT SSD-MobileNetV2 目标检测（.trt 引擎） | OpenCV HSV 颜色检测（无模型文件）                        |
  | pycuda / tensorrt / 自编译 TFLiteNMS 插件      | 仅 numpy / opencv / scikit-learn（+可选 ai-edge-litert） |
  | stage1~4 状态机入口（protobuf UDP 发给下位机） | 检测+定位已通，状态机/通信层待移植                       |
  | 相机标定（C922，configs/ 内参数）              | 当前使用单位阵临时参数（test_main 内 fake_*）            |

  ## 待办 / 已知问题

  - [ ] UNO-Q 相机实际标定：用 `camera_calibration.py` 重新标定后替换 test_main中的
        `fake_camera_matrix` / `fake_init_pos` 临时参数，坐标输出才有真实物理意义。
  - [ ] 控制层移植：`fsm.py` / `navigation.py` / `entities.py` 已保留（纯 Python，
        不依赖 TensorRT），接上通信后即可复用原 Vision Blackout 状态机。
  - [ ] 重训数据集：用 `test_capture.py` 在 RCJ 场地采集帧（含球/门/机器人），
        PC 上训练后导出 int8 tflite 替换现有模型——速度（~112ms→40~60ms）和精度一起解决。
  - [ ] 通信方案选型：原 `communication_proto.py` 依赖 protobuf（板子未安装）；
        新 UDP 通信见工作区 `skuba_ssl_communication-udp-dev` 项目。

