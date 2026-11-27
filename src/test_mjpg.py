import cv2
import time

cap = cv2.VideoCapture("/dev/video2", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
cap.set(cv2.CAP_PROP_FPS, 30)

fps_counter = 0
fps_start = time.time()
fps = 0.0
print("无预览纯采集，Ctrl+C退出")
try:
    while True:
        ret, img = cap.read()
        if not ret:
            break
        fps_counter +=1
        now = time.time()
        if now - fps_start >=1.0:
            fps = fps_counter
            fps_counter =0
            fps_start = now
            print(f"FPS: {fps:.1f}")
        # 这里放你的检测逻辑
        # result = detector.detect(img)
except KeyboardInterrupt:
    print("\nStop")

cap.release()
cv2.destroyAllWindows()
