import os
os.environ["OPENCV_LOG_LEVEL"] = "ERROR"
import sys
import cv2
import numpy as np
import time
from field_detection import FieldDetection
from object_detection_uno import DetectNet
from object_localization import Camera, KeypointRegression

# ========= SSL 检测模块初始化 =========
fd = FieldDetection(
    vertical_lines_offset=80,
    min_line_length=1,
    max_line_length=20,
    min_wall_length=10
)
detector = DetectNet(
    labels_path="../models/ssl_labels.txt",
    score_threshold=0.5,
    draw=False
)
detector.loadModel()

fake_camera_matrix = np.eye(3)
fake_dist = np.zeros((4, 1))
fake_init_pos = np.zeros(3)
ssl_cam = Camera(
    camera_matrix=fake_camera_matrix,
    camera_distortion=fake_dist,
    camera_initial_position=fake_init_pos
)
ssl_cam.rotation_matrix = np.eye(3)
ssl_cam.height = 0.3
ssl_cam.rotation_vector, _ = cv2.Rodrigues(ssl_cam.rotation_matrix)
ssl_cam.translation_vector = np.array([[0.0], [0.0], [0.0]])
kr = KeypointRegression()

# ========= 相机：V4L2 MJPG =========
# V4L2节点号随开机枚举顺序漂移（UVC相机还会额外占一个metadata节点），
# 自动在候选设备里找"能打开且能出图"的；也可命令行指定：python3 test_main.py /dev/video2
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

if len(sys.argv) > 1:
    CAM_CANDIDATES = [sys.argv[1]]
cap = open_camera(CAM_CANDIDATES)
if cap is None:
    print("没有可用相机！检查：ls -l /dev/video* / v4l2-ctl --list-devices / fuser -v /dev/video*")
    sys.exit(1)

# FPS统计
fps_counter = 0
fps_start = time.time()
fps = 0.0

# 隔帧场地检测：初始化为空列表，不再是None！
frame_cnt = 0
field_update_interval = 2
last_boundary = []
last_line = []

print("【MJPG 30fps】SSL实时检测启动，按 q 退出")
while True:
    ret, img = cap.read()
    if not ret or img is None:
        print("相机读取失败！")
        break
    vis_img = img.copy()
    t_start = time.time()
    frame_cnt += 1
    if frame_cnt % field_update_interval == 0:
        boundary_points, line_points = fd.detectFieldLinesAndBoundary(img)
        last_boundary = boundary_points
        last_line = line_points
    else:
        boundary_points = last_boundary
        line_points = last_line

    # 绘图
    for (py, px) in boundary_points:
        cv2.circle(vis_img, (px, py), 3, (0, 0, 255), -1)
    for (py, px) in line_points:
        cv2.circle(vis_img, (px, py), 2, (255, 0, 0), -1)

    # 目标推理
    res = detector.inference(img)
    detections = res.detections
    infer_ms = (time.time() - t_start) * 1000

    for d in detections:
        class_id, score, xmin, xmax, ymin, ymax = d
        cv2.rectangle(vis_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
        ball_px, ball_py = kr.ballAsPoint(left=xmin, top=ymin, right=xmax, bottom=ymax, weight_x=0.5, weight_y=0.15)
        x_robot, y_robot, w_robot = ssl_cam.pixelToRobotCoordinates(ball_px, ball_py, z_world=0)
        print(f"小球像素 px={ball_px:.1f}, py={ball_py:.1f}, score={score:.2f} -> 场地坐标 x={x_robot:.3f} m, y={y_robot:.3f} m, 角度w={w_robot:.2f} rad")

    # FPS计算
    fps_counter += 1
    now = time.time()
    if now - fps_start >= 1.0:
        fps = fps_counter / (now - fps_start)
        fps_counter = 0
        fps_start = now
        print(f"FPS: {fps:.1f} | Infer: {infer_ms:.1f}ms")

    # 绘制文字
    text_fps = f"FPS:{fps:.1f}"
    text_infer = f"Infer:{infer_ms:.1f}ms"
    cv2.putText(vis_img, text_fps, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
    cv2.putText(vis_img, text_fps, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(vis_img, text_infer, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 4)
    cv2.putText(vis_img, text_infer, (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("SSL RealTime Detection (MJPG)", vis_img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("程序退出")
