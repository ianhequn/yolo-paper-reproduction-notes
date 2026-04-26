from __future__ import annotations

"""
最小 NMS 演示

用法:
    python nms_demo.py

功能:
1. 手工构造几个预测框和分数
2. 先画 NMS 前结果
3. 做 IoU + NMS
4. 再画 NMS 后结果

输出:
- nms_before.png
- nms_after.png
"""

from pathlib import Path
from typing import List, Tuple

from PIL import Image, ImageDraw

IMG_SIZE = 448

# (x1, y1, x2, y2, score)
PRED_BOXES = [
    (80, 70, 220, 260, 0.95),
    (92, 82, 228, 270, 0.90),
    (250, 120, 380, 300, 0.88),
    (260, 130, 392, 312, 0.76),
    (40, 300, 130, 400, 0.30),
]


def iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union



def nms(boxes: List[Tuple[float, float, float, float, float]], iou_thresh: float = 0.5, score_thresh: float = 0.4):
    filtered = [b for b in boxes if b[4] >= score_thresh]
    filtered.sort(key=lambda x: x[4], reverse=True)

    keep = []
    while filtered:
        best = filtered.pop(0)
        keep.append(best)
        remain = []
        for b in filtered:
            ov = iou(best[:4], b[:4])
            if ov < iou_thresh:
                remain.append(b)
        filtered = remain
    return keep



def draw_boxes(boxes: List[Tuple[float, float, float, float, float]], output_path: str, title: str) -> None:
    img = Image.new("RGB", (IMG_SIZE, IMG_SIZE), color=(30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.text((10, 10), title, fill=(255, 255, 0))

    for x1, y1, x2, y2, score in boxes:
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)
        draw.text((x1 + 3, max(0, y1 - 15)), f"{score:.2f}", fill=(255, 255, 255))

    img.save(output_path)



def main() -> None:
    before_path = "nms_before.png"
    after_path = "nms_after.png"

    kept = nms(PRED_BOXES, iou_thresh=0.5, score_thresh=0.4)

    draw_boxes(PRED_BOXES, before_path, "Before NMS")
    draw_boxes(kept, after_path, "After NMS")

    print("=== 原始预测框 ===")
    for b in PRED_BOXES:
        print(b)

    print("\n=== NMS 保留下来的框 ===")
    for b in kept:
        print(b)

    print(f"\n已保存: {before_path}")
    print(f"已保存: {after_path}")
    print("\n你现在可以讲这几件事:")
    print("1. YOLO 会输出很多候选框")
    print("2. 低分框先被过滤")
    print("3. 重叠太高的框通过 NMS 被压掉, 只保留最好的框")


if __name__ == "__main__":
    main()
