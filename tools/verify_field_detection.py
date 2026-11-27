# 等价性测试：原版逐像素算法 vs 向量化版（field_detection.py）
# 用法: python tools/verify_field_detection.py
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import numpy as np
from field_detection import FieldDetection as NewFD

# ---------- 原版逐像素实现（逐行复刻自原 field_detection.py）----------
class OldFD:
    def __init__(self, vertical_lines_offset=240, min_line_length=1, max_line_length=20, min_wall_length=10):
        self.min_line_length = min_line_length
        self.max_line_length = max_line_length
        self.min_wall_length = min_wall_length
        self.vertical_lines_offset = int(vertical_lines_offset)

    def isBlack(self, src):
        blue, green, red = src
        return green < 50 and red < 50 and blue < 50

    def isGreen(self, src):
        blue, green, red = src
        return green > 90 and red < 110

    def segmentPixel(self, src):
        blue, green, red = src
        if blue > 130 and green > 130 and red > 130:
            return [255, 255, 255]
        elif green < 50 and red < 50 and blue < 50:
            return [0, 0, 0]
        elif green > 90 and red < 110:
            return [0, 255, 0]
        return src

    def segmentField(self, src):
        segmented_img = src
        height, width = src.shape[0], src.shape[1]
        for line_x in range(self.vertical_lines_offset+5, width, self.vertical_lines_offset):
            for pixel_y in range(0, height):
                segmented_img[pixel_y, line_x] = self.segmentPixel(src[pixel_y, line_x])
        return segmented_img

    def fieldWallDetection(self, src):
        height, width = src.shape[0], src.shape[1]
        boundary_points = []
        for line_x in range(self.vertical_lines_offset+5, width, self.vertical_lines_offset):
            wall_points = []
            for pixel_y in range(height-1, 0, -1):
                pixel = src[pixel_y, line_x]
                if len(wall_points) > self.min_wall_length:
                    boundary_points.append(wall_points[0])
                    break
                elif self.isBlack(pixel):
                    wall_points.append([pixel_y, line_x])
                else:
                    wall_points = []
        return boundary_points

    def fieldLineDetection(self, src):
        height, width = src.shape[0], src.shape[1]
        field_line_points = []
        for line_x in range(self.vertical_lines_offset+5, width, self.vertical_lines_offset):
            field_line = False
            line_points = []
            for pixel_y in range(height-1, 0, -1):
                pixel = src[pixel_y, line_x]
                if not self.isBlack(pixel):
                    if not self.isGreen(pixel) and field_line == False:
                        field_line = True
                    elif self.isGreen(pixel) and field_line == True:
                        field_line = False
                        if len(line_points) > self.min_line_length and len(line_points) < self.max_line_length:
                            line_y = [point[0] for point in line_points]
                            point = int(np.mean(line_y)), line_x
                            field_line_points.append(point)
                        line_points = []
                    if field_line == True:
                        line_points.append([pixel_y, line_x])
        return field_line_points

    def detectFieldLinesAndBoundary(self, src):
        segmented_img = self.segmentField(src)
        return self.fieldWallDetection(segmented_img), self.fieldLineDetection(segmented_img)

# ---------- 随机场地图生成 ----------
def make_field(rng):
    h, w = 480, 640
    img = np.zeros((h, w, 3), dtype=np.uint8)
    # 绿色场地底色 + 噪声（部分像素越过判定阈值）
    g = np.clip(rng.normal(115, 30, (h, w)), 0, 255).astype(np.uint8)
    b = np.clip(rng.normal(35, 15, (h, w)), 0, 255).astype(np.uint8)
    r = np.clip(rng.normal(40, 18, (h, w)), 0, 255).astype(np.uint8)
    img[..., 0], img[..., 1], img[..., 2] = b, g, r
    # 底部黑色围墙带（随机厚度/缺口）
    wall_top = rng.integers(430, 460)
    img[wall_top:, :] = rng.integers(0, 60, (h - wall_top, w, 3), dtype=np.uint8)
    if rng.random() < 0.7:  # 围墙开洞：制造非黑断点重置
        y0 = rng.integers(wall_top + 5, h - 10)
        img[y0:y0 + rng.integers(2, 8), :] = 100
    # 白线带（厚度合格）+ 过厚白区（应被max过滤）
    for band_top, thick in [(rng.integers(250, 350), rng.integers(2, 7)),
                            (rng.integers(120, 180), rng.integers(30, 60))]:
        img[band_top:band_top + thick, :] = rng.integers(200, 255, (thick, w, 3), dtype=np.uint8)
        # 白线内随机黑点（测试跨黑点续段）
        holes = rng.integers(0, w, rng.integers(0, 5))
        img[band_top + thick // 2, holes] = 10
    # 顶部随机杂色区
    img[0:40, :] = rng.integers(0, 255, (40, w, 3), dtype=np.uint8)
    return img

# ---------- 对比 ----------
def norm(points):
    return [(int(p[0]), int(p[1])) for p in points]

fails = 0
for seed in range(60):
    rng = np.random.default_rng(seed)
    img = make_field(rng)
    for off, minl, maxl, minw in [(80, 1, 20, 10), (240, 1, 20, 10), (85, 2, 9, 5), (160, 1, 15, 3)]:
        old = OldFD(off, minl, maxl, minw)
        new = NewFD(off, minl, maxl, minw)
        ob, ol = old.detectFieldLinesAndBoundary(img.copy())
        nb, nl = new.detectFieldLinesAndBoundary(img.copy())
        if norm(ob) != norm(nb) or norm(ol) != norm(nl):
            fails += 1
            print(f"MISMATCH seed={seed} cfg=({off},{minl},{maxl},{minw})")
            print("  old boundary:", norm(ob)[:6], " new boundary:", norm(nb)[:6])
            print("  old line    :", norm(ol)[:6], " new line    :", norm(nl)[:6])

if fails == 0:
    print("EQUIVALENCE OK: 60 seeds x 4 configs, old == new on all outputs")
else:
    print(f"FAILED: {fails} mismatches")
    sys.exit(1)

# ---------- 性能粗测（本机CPU，相对值）----------
import time
rng = np.random.default_rng(999)
img = make_field(rng)
new = NewFD(80, 1, 20, 10)
t0 = time.perf_counter()
for _ in range(50):
    new.detectFieldLinesAndBoundary(img)
print(f"vectorized: {(time.perf_counter()-t0)/50*1000:.2f} ms/帧 (本机)")
