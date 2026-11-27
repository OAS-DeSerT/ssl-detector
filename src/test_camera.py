'''
terminal 1
gst-launch-1.0 v4l2src device=/dev/video2 ! video/x-raw,width=640,height=480,framerate=30/1 ! queue leaky=2 max-size-buffers=4 ! videoconvert ! jpegenc quality=70 ! rtpjpegpay ! udpsink host=127.0.0.1 port=5000 sync=false
'''

import cv2
import numpy as np
import time

# gst UDP管道直接给OpenCV
gst_pipe = "udpsrc port=5000 ! application/x-rtp,encoding-name=JPEG,payload=26 ! rtpjpegdepay ! jpegdec ! videoconvert ! appsink"
cap = cv2.VideoCapture(gst_pipe, cv2.CAP_GSTREAMER)
cap.set(cv2.CAP_PROP_BUFFERSIZE,1)

prev_time = time.time()
fps = 0.0
print("UDP图像预览，按 q 退出")

while True:
    # 丢弃积压旧帧
    for _ in range(3):
        ret, img = cap.read()
        if not ret:
            continue
    if img is None:
        continue

    vis_img = img.copy()

    # 计算FPS
    current_time = time.time()
    fps = 1.0 / (current_time - prev_time)
    prev_time = current_time

    # 左上角绘制FPS，黑色描边
    text_fps = f"FPS:{fps:.1f}"
    cv2.putText(vis_img, text_fps, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 4)
    cv2.putText(vis_img, text_fps, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Camera Preview", vis_img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("程序退出")