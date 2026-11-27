import numpy as np
import cv2
import os

class FieldDetection():
    """
    场地边界/白线检测（垂直扫描线法，numpy向量化版）

    算法语义与原逐像素版完全一致：
    - 边界点：每根扫描线自底向上，找第一条长度 > min_wall_length 的连续黑像素段，
      取该段最靠下（最贴近图像底部）的像素作为围墙点；
    - 白线点：自底向上扫描非黑像素，遇到非绿起段、遇绿收段（黑像素视作透明断点），
      段长在 (min_line_length, max_line_length) 开区间内时记录段内像素平均行号。
    向量化后不再对原图做分割喷涂，调用方图像不会被修改。
    """
    def __init__(
            self,
            vertical_lines_offset = 240,
            min_line_length = 1,
            max_line_length = 20,
            min_wall_length = 10
            ):
        # DEFINE COLORS:
        self.BLACK = [0, 0, 0]
        self.BLUE = [255, 0, 0]
        self.GREEN = [0, 255, 0]
        self.RED = [0, 0, 255]
        self.WHITE = [255, 255, 255]

        # min/max amount of pixels for detection
        self.min_line_length = min_line_length
        self.max_line_length = max_line_length
        self.min_wall_length = min_wall_length

        # line scans offset
        self.vertical_lines_offset = int(vertical_lines_offset)

        self.mask_points = []

    def isBlack(self, src):
        blue, green, red = src
        if green < 50 and red < 50 and blue < 50:
            return True
        else:
            return False

    def isGreen(self, src):
        blue, green, red = src
        if green > 90 and red < 110:
            return True
        else:
            return False

    def isWhite(self, src):
        blue, green, red = src
        if blue > 130 and green > 130 and red > 130:
            return True
        else:
            return False

    def _scanColumns(self, width):
        # 与原版一致的扫描列：从 offset+5 开始，每 offset 一根
        return range(self.vertical_lines_offset + 5, width, self.vertical_lines_offset)

    def detectFieldLinesAndBoundary(self, src):
        """
        返回 (boundary_points, line_points)，元素均为 (row, col)，
        与原逐像素实现输出格式一致
        """
        height, width = src.shape[0], src.shape[1]

        # 一次性构建整幅布尔掩码（行范围与原扫描范围一致：1..height-1）
        b = src[1:height, :, 0].astype(np.int16)
        g = src[1:height, :, 1].astype(np.int16)
        r = src[1:height, :, 2].astype(np.int16)
        black = (b < 50) & (g < 50) & (r < 50)
        green = (g > 90) & (r < 110)

        boundary_points = []
        line_points = []

        for line_x in self._scanColumns(width):
            # ---------- 边界（围墙）：底部起第一条足够长的连续黑段 ----------
            col_black = black[:, line_x]
            idx = np.flatnonzero(col_black)
            if idx.size:
                breaks = np.flatnonzero(np.diff(idx) > 1)
                runs = np.split(idx, breaks + 1) if idx.size > 1 else [idx]
                for run in runs[::-1]:  # 自底向上（行号大到小）
                    # 原实现需在段后还有一次迭代才会记录：段的顶端行号>=2（局部>=1）
                    if run.size > self.min_wall_length and run[0] >= 1:
                        # wall_points[0] = 段内最先扫到的像素 = 最靠下的黑像素
                        boundary_points.append((int(run[-1]) + 1, line_x))
                        break

            # ---------- 白线：非黑序列上被绿色收尾的非绿段（可跨黑点） ----------
            col_nb = ~black[:, line_x]
            nb_idx = np.flatnonzero(col_nb)
            if nb_idx.size:
                seq = nb_idx[::-1]        # 自底向上的非黑行序列
                gvals = green[seq, line_x]
                gp = np.flatnonzero(gvals)
                prev = -1
                for gi in gp:
                    run_len = gi - prev - 1
                    if run_len > self.min_line_length and run_len < self.max_line_length:
                        rows = seq[prev + 1:gi] + 1  # 还原真实行号
                        line_points.append((int(np.mean(rows)), line_x))
                    prev = gi

        return boundary_points, line_points


if __name__ == "__main__":

    cwd = os.getcwd()

    FRAME_NR = 5
    STAGE = 2
    IMG_PATH = cwd + f'/data/stage{STAGE}/frame{FRAME_NR}.jpg'
    WINDOW_NAME = "BOUNDARY DETECTION"
    VERTICAL_LINES_NR = 1

    img = cv2.imread(IMG_PATH)
    height, width = img.shape[0], img.shape[1]

    # FIELD DETECTION TESTS
    field_detector = FieldDetection(
                    vertical_lines_offset=1,
                    min_line_length=1,
                    max_line_length=20,
                    min_wall_length=10)

    while True:
        boundary_points, line_points = field_detector.detectFieldLinesAndBoundary(img)

        for point in boundary_points:
            pixel_y, pixel_x = point
            img[pixel_y, pixel_x] = field_detector.RED

        for point in line_points:
            pixel_y, pixel_x = point
            img[pixel_y, pixel_x] = field_detector.RED

        cv2.imshow(WINDOW_NAME, img)

        key = cv2.waitKey(-1) & 0xFF
        if key == ord('q'):
            break

    # RELEASE WINDOW AND DESTROY
    cv2.destroyAllWindows()
