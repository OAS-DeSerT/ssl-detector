"""
数据采集工具：为相机标定（camera_calibration.py）和重训数据集保存摄像头帧

用法:
  python3 test_capture.py                    # 自动模式：默认相机，每2秒存一张
  python3 test_capture.py /dev/video0 1.0    # 指定设备和间隔（秒）
  python3 test_capture.py 0 0                # 间隔0 = 手动模式：按 s 存图，q 退出

存图位置: <项目根>/data/capture/frame_序号.jpg（目录自动创建）
"""
import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import sys
import time
import cv2

# ========= 相机：V4L2 MJPG（与其他测试脚本一致的自动探测）=========
CAM_CANDIDATES = ["/dev/video0", "/dev/video2", "/dev/video4", 0]

def open_camera(candidates):
    for dev in candidates:
        cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FPS, 30)
        ret, probe = cap.read()
        if cap.isOpened() and ret and probe is not None:
            print(f"[CAM] 使用设备: {dev}")
            return cap
        print(f"[CAM] 设备 {dev} 不可用（不存在或被占用）")
        cap.release()
    return None

# ========= 参数 =========
DEVICE = sys.argv[1] if len(sys.argv) > 1 else None
INTERVAL = float(sys.argv[2]) if len(sys.argv) > 2 else 2.0   # 秒；0=手动
if DEVICE is not None:
    CAM_CANDIDATES = [DEVICE]
cap = open_camera(CAM_CANDIDATES)
if cap is None:
    print("没有可用相机！检查：ls -l /dev/video* / v4l2-ctl --list-devices")
    sys.exit(1)

# ========= 存图目录 =========
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SAVE_DIR = os.path.join(PROJECT_ROOT, "data", "capture")
os.makedirs(SAVE_DIR, exist_ok=True)

# 从现有最大序号继续，避免覆盖
existing = [f for f in os.listdir(SAVE_DIR) if f.startswith("frame_") and f.endswith(".jpg")]
counter = max([int(f[6:-4]) for f in existing], default=-1) + 1

mode = "手动（s=存图, q=退出）" if INTERVAL == 0 else f"自动每 {INTERVAL}s"
print(f"【采集】模式: {mode} | 保存到: {SAVE_DIR}")
last_save = 0.0

while True:
    ret, img = cap.read()
    if not ret or img is None:
        print("相机读取失败！")
        break

    cv2.imshow("Capture (s=save, q=quit)", img)
    key = cv2.waitKey(1 if INTERVAL == 0 else max(1, int(INTERVAL * 1000))) & 0xFF

    save_now = False
    if INTERVAL == 0:
        save_now = (key == ord('s'))
    elif time.time() - last_save >= INTERVAL:
        save_now = True

    if save_now:
        path = os.path.join(SAVE_DIR, f"frame_{counter:05d}.jpg")
        cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"已保存 {path}")
        counter += 1
        last_save = time.time()

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print(f"采集结束，共 {counter} 张（含之前已有），目录: {SAVE_DIR}")
