import numpy as np
import time
import random
import colorsys
import cv2
import os

# ========= TFLite/LiteRT 检测器（跑原版 ssdlite 模型，恢复 球/门/机器人 三类检测）=========
# 运行时依赖（板上安装，二选一）：
#   pip install ai-edge-litert     # 新版 LiteRT（推荐）
#   pip install tflite-runtime     # 旧包
try:
    from ai_edge_litert.interpreter import Interpreter
    RUNTIME_NAME = "ai-edge-litert"
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
        RUNTIME_NAME = "tflite-runtime"
    except ImportError:
        from tensorflow.lite.python.interpreter import Interpreter  # 完整版TF兜底
        RUNTIME_NAME = "tensorflow"


class DetectNet():
    def __init__(
                self,
                model_path="../models/ssdlite_mobilenet_v2_300x300_ssl.tflite",
                labels_path="../models/ssl_labels.txt",
                input_width=300,
                input_height=300,
                score_threshold=0.5,
                draw=False,
                display_fps=True,
                num_threads=4,
                # 本模型类别id为0基（0球/1门/2机器人），+1对齐原版TRT约定（1球/2门/3机器人）
                # 已在UNO-Q实测确认；若换用其他导出版本的模型再按需调整
                class_id_offset=1
                ):
        super(DetectNet, self).__init__()
        self.model_path = model_path
        self.labels_path = labels_path
        self.input_width = input_width
        self.input_height = input_height
        self.score_threshold = score_threshold
        self.draw = draw
        self.display_fps = display_fps
        self.num_threads = num_threads
        self.class_id_offset = class_id_offset

        self.interpreter = None
        self.input_index = None
        self.input_shape = None
        self.output_details = None
        self.labels = None
        self.colors = None
        self.elapsed_list = []
        self.detections = []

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
        self.interpreter = Interpreter(
            model_path=self.model_path,
            num_threads=self.num_threads
        )
        self.interpreter.allocate_tensors()

        input_details = self.interpreter.get_input_details()
        output_details = self.interpreter.get_output_details()
        self.input_index = input_details[0]["index"]
        self.input_shape = input_details[0]["shape"]  # 例: [1 300 300 3]
        self.output_details = output_details

        # 模型输入尺寸以模型签名为准（构造参数只是兜底）
        if len(self.input_shape) == 4:
            self.input_height = int(self.input_shape[1])
            self.input_width = int(self.input_shape[2])

        print(f"[TFLITE] runtime={RUNTIME_NAME} threads={self.num_threads}")
        print(f"[TFLITE] input: index={self.input_index} shape={self.input_shape}"
              f" dtype={input_details[0]['dtype']}")
        for i, out in enumerate(output_details):
            print(f"[TFLITE] output[{i}]: shape={out['shape']}")
        print(f"[TFLITE] model loaded: {self.model_path}")

        # 预热一次（首次invoke含内存arena分配，不计入后续耗时统计）
        dummy = np.zeros(
            (1, self.input_height, self.input_width, 3), dtype=np.float32)
        self.interpreter.set_tensor(self.input_index, dummy)
        self.interpreter.invoke()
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

    def convertImage(self, img):
        # 与原版TRT预处理一致：BGR->RGB，缩放到模型输入尺寸，归一化到[-1,1]
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        resized_im = cv2.resize(img, (self.input_width, self.input_height))
        normalized_im = np.asarray(resized_im, dtype="float32") / 127.5 - 1.0
        normalized_im = np.expand_dims(normalized_im, axis=0)
        return normalized_im

    def inference(self, img):
        # ORIGINAL IMAGE DIMENSIONS
        capture_height = int(img.shape[0])
        capture_width = int(img.shape[1])

        cvt_img = self.convertImage(img)

        start = time.perf_counter()
        self.interpreter.set_tensor(self.input_index, cvt_img)
        self.interpreter.invoke()

        # 标准TF1-SSD tflite输出: [0]=boxes [1]=classes [2]=scores [3]=num
        out = [self.interpreter.get_tensor(d["index"]) for d in self.output_details]
        boxes = out[0][0]        # [N,4] 归一化坐标，顺序 [ymin,xmin,ymax,xmax]
        classes = out[1][0]      # [N]
        scores = out[2][0]       # [N]
        num = int(out[3][0])     # 检测数量
        inference_time = (time.perf_counter() - start) * 1000

        detections = []
        for index in range(num):
            score = float(scores[index])
            if score < self.score_threshold:
                continue

            class_id = int(classes[index]) + self.class_id_offset

            # 过滤无效类别（NMS结果槽位的padding会输出-1等非法id）
            if class_id < 1 or class_id > len(self.labels):
                continue

            # 归一化[ymin,xmin,ymax,xmax] -> 像素坐标，输出格式与TRT/HSV版一致
            ymin, xmin, ymax, xmax = boxes[index]
            xmin = int(xmin * capture_width)
            xmax = int(xmax * capture_width)
            ymin = int(ymin * capture_height)
            ymax = int(ymax * capture_height)
            detection = (class_id, score, xmin, xmax, ymin, ymax)
            detections.append(detection)

            if self.draw:
                caption = "{0}({1:.2f})".format(self.labels[class_id - 1], score)
                self.draw_rectangle(img, (xmin, ymin, xmax, ymax), self.colors[class_id - 1])

        self.detections = detections

        # FPS统计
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
    WINDOW_NAME = 'Object Detection (TFLite)'
    cap = cv2.VideoCapture("/dev/video0")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # 获取项目根目录（src的上一级）
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    detector = DetectNet(
                model_path=os.path.join(project_root, "models/ssdlite_mobilenet_v2_300x300_ssl.tflite"),
                labels_path=os.path.join(project_root, "models/ssl_labels.txt"),
                score_threshold=0.5,
                draw=True,
                display_fps=True,
                num_threads=4
                )

    detector.loadModel()
    start_time = time.time()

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
            label = detector.labels[class_id - 1]
            print(f"{label} | ID: {class_id} | Score: {score:.2f} | Box: {xmin},{ymin},{xmax},{ymax}")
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
