import numpy as np
import time
import random
import colorsys
import cv2
import os

# ========= HSV颜色检测器（Arduino UNO-Q 移植版，无 TensorRT 依赖）=========
class DetectNet():
    def __init__(
                self,
                labels_path="../models/ssl_labels.txt",
                score_threshold=0.5,
                draw=False,
                display_fps=True,
                min_area=450
                ):
        super(DetectNet, self).__init__()
        self.labels_path = labels_path
        self.score_threshold = score_threshold
        self.draw = draw
        self.display_fps = display_fps
        self.min_area = min_area

        self.labels = None
        self.colors = None
        self.elapsed_list = []
        self.detections = []

        # HSV黄色小球阈值，SSL黄色高尔夫球
        self.lower_hsv = np.array([5, 120, 100])
        self.upper_hsv = np.array([18, 255, 255])

    def readLabelFile(self, file_path):
        with open(file_path, "r") as f:
            lines = f.readlines()
        ret = {}
        for line in lines:
            pair = line.strip().split(maxsplit=1)
            ret[int(pair[0])] = pair[1].strip()
        return ret

    def randomColors(self, N):
        N = N + 1
        hsv = [(i / N, 1.0, 1.0) for i in range(N)]
        colors = list(
            map(lambda c: tuple(int(i * 255) for i in colorsys.hsv_to_rgb(*c)), hsv)
        )
        random.shuffle(colors)
        return colors

    def readLabels(self):
        labels = self.readLabelFile(self.labels_path)
        self.labels = labels
        last_key = sorted(labels.keys())[len(labels.keys()) - 1]
        random.seed(42)
        colors = self.randomColors(last_key)
        self.colors = colors

    def loadModel(self):
        self.readLabels()
        print("[HSV DETECTOR] Model loaded (color-based ball detector, no TensorRT)")
        return self

    def draw_rectangle(self, image, box, color, thickness=2):
        b = np.array(box).astype(int)
        cv2.rectangle(image, (b[0], b[1]), (b[2], b[3]), color, thickness)

    def draw_caption(self, image, box, caption):
        b = np.array(box).astype(int)
        cv2.putText(
            image, caption, (b[0], b[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2
        )
        cv2.putText(
            image, caption, (b[0], b[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1
        )

    def inference(self, img):
        # ORIGINAL IMAGE DIMENSIONS
        start = time.perf_counter()

        # ========== HSV小球检测 ==========
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, self.lower_hsv, self.upper_hsv)
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        detections = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            score = 0.92
            if score < self.score_threshold:
                continue
            # 原项目类别：小球class_id=1（labels读取时class_id-1）
            class_id = 1
            xmin = x
            ymin = y
            xmax = x + w
            ymax = y + h
            detection = (class_id, score, xmin, xmax, ymin, ymax)
            detections.append(detection)

            if self.draw:
                caption = "{0}({1:.2f})".format(self.labels[class_id - 1], score)
                self.draw_rectangle(img, (xmin, ymin, xmax, ymax), self.colors[class_id - 1])

        inference_time = (time.perf_counter() - start) * 1000
        self.detections = detections

        # FPS计算
        self.elapsed_list.append(inference_time)
        avg_text = ""
        if len(self.elapsed_list) > 100:
            self.elapsed_list.pop(0)
            avg_elapsed_ms = np.mean(self.elapsed_list)
            avg_text = " AVG: {0:.2f}ms".format(avg_elapsed_ms)

        fps_text = "Inference: {0:.2f}ms".format(inference_time)
        display_text = fps_text + avg_text
        if self.display_fps:
            self.draw_caption(img, (10, 30), display_text)
        return self

if __name__ == "__main__":
    DISPLAY_WINDOW = True
    WINDOW_NAME = 'Object Detection'
    cap = cv2.VideoCapture("/dev/video0")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    # 获取项目根目录（src的上一级）
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    detector = DetectNet(
                labels_path=os.path.join(project_root, "models/ssl_labels.txt"),
                score_threshold=0.5,
                draw=True,
                display_fps=True
                )

    detector.loadModel()
    start_time = time.time()
    # 先创建窗口，再moveWindow
    if DISPLAY_WINDOW:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.moveWindow(WINDOW_NAME, 100, 50)

    while True:
        if cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Check video capture path")
                break
            else:
                img = frame
        detections = detector.inference(img).detections
        for detection in detections:
            class_id, score, xmin, xmax, ymin, ymax = detection
            print(f"Class ID: {class_id} | Score: {score} | Bounding Box: {xmin}, {ymin}, {xmax}, {ymax}")
        # DISPLAY WINDOW
        if DISPLAY_WINDOW:
            cv2.imshow(WINDOW_NAME, img)
            key = cv2.waitKey(10) & 0xFF
            if key == ord("q"):
                break

        elif time.time() - start_time > 10:
            break
    # RELEASE WINDOW AND DESTROY
    cap.release()
    cv2.destroyAllWindows()
