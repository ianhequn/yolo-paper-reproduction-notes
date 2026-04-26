from __future__ import annotations

"""
最小 YOLOv1 网格 + 标签编码演示

用法:
    python grid_demo.py --image input.jpg

功能:
1. 读取一张图片并缩放到 448x448
2. 画出 7x7 网格
3. 使用一个手工真实框(gt box)
4. 计算目标中心落在哪个 cell
5. 生成一个最小 target tensor: [7, 7, 11]  (B=2, C=1)
6. 保存可视化图片并打印非零标签

说明:
- 默认做 1 类检测, 所以 C=1
- 每个 cell 输出: [x,y,w,h,conf, x2,y2,w2,h2,conf2, class]
- 为了简化演示, 只把第一个 box 槽位写入真实框
"""

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image, ImageDraw


IMG_SIZE = 448
S = 7
B = 2
C = 1
TARGET_DEPTH = B * 5 + C  # 11


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, required=True, help="输入图片路径")
    parser.add_argument(
        "--box",
        type=float,
        nargs=4,
        default=[120, 90, 320, 300],
        metavar=("X1", "Y1", "X2", "Y2"),
        help="真实框坐标，基于 448x448 尺寸，默认: 120 90 320 300",
    )
    parser.add_argument(
        "--class-id",
        type=int,
        default=0,
        help="类别 id，最小 demo 中只有 1 类，所以默认 0",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="grid_demo_output.png",
        help="输出图片路径",
    )
    return parser.parse_args()



def resize_image(image_path: Path, size: int = IMG_SIZE) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    return img.resize((size, size))



def clamp_box(box: Tuple[float, float, float, float], size: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(size - 1), x1))
    y1 = max(0.0, min(float(size - 1), y1))
    x2 = max(0.0, min(float(size - 1), x2))
    y2 = max(0.0, min(float(size - 1), y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("真实框无效，请保证 x2>x1 且 y2>y1")
    return x1, y1, x2, y2



def encode_single_box(box: Tuple[float, float, float, float], class_id: int = 0) -> np.ndarray:
    """
    把 1 个真实框编码成 [7,7,11]

    target[cell_y, cell_x] =
      [x, y, w, h, conf, x2, y2, w2, h2, conf2, class]

    这里只写第一个框槽位:
      x, y: 相对于 cell 左上角的偏移, 归一化到 [0,1)
      w, h: 相对于整张图宽高的归一化值
      conf: 1
      class: 1
    """
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1

    cell_size = IMG_SIZE / S
    cell_x = min(int(cx // cell_size), S - 1)
    cell_y = min(int(cy // cell_size), S - 1)

    x_offset = (cx - cell_x * cell_size) / cell_size
    y_offset = (cy - cell_y * cell_size) / cell_size
    w_norm = w / IMG_SIZE
    h_norm = h / IMG_SIZE

    target = np.zeros((S, S, TARGET_DEPTH), dtype=np.float32)
    target[cell_y, cell_x, 0:5] = np.array([x_offset, y_offset, w_norm, h_norm, 1.0], dtype=np.float32)
    target[cell_y, cell_x, 10] = 1.0 if class_id == 0 else 0.0

    return target



def draw_grid_and_box(img: Image.Image, box: Tuple[float, float, float, float]) -> Image.Image:
    draw = ImageDraw.Draw(img)
    cell_size = IMG_SIZE / S

    for i in range(1, S):
        p = int(i * cell_size)
        draw.line((p, 0, p, IMG_SIZE), fill=(0, 255, 0), width=1)
        draw.line((0, p, IMG_SIZE, p), fill=(0, 255, 0), width=1)

    x1, y1, x2, y2 = box
    draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=3)

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    r = 4
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(0, 0, 255))

    cell_x = min(int(cx // cell_size), S - 1)
    cell_y = min(int(cy // cell_size), S - 1)
    draw.text((10, 10), f"responsible cell = ({cell_y}, {cell_x})", fill=(255, 255, 0))
    return img



def print_nonzero_target(target: np.ndarray) -> None:
    idx = np.argwhere(np.abs(target) > 1e-8)
    print("\n=== target tensor shape ===")
    print(target.shape)
    print("\n=== non-zero entries ===")
    for y, x, k in idx:
        print(f"target[{y}, {x}, {k}] = {target[y, x, k]:.4f}")

    conf_positions = np.argwhere(target[:, :, 4] == 1.0)
    if len(conf_positions) > 0:
        cy, cx = conf_positions[0]
        print("\n=== responsible cell full vector ===")
        print(f"cell = ({cy}, {cx})")
        print(target[cy, cx])



def main() -> None:
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(f"找不到图片: {image_path}")

    box = clamp_box(tuple(args.box), IMG_SIZE)
    img = resize_image(image_path)
    target = encode_single_box(box=box, class_id=args.class_id)
    vis = draw_grid_and_box(img.copy(), box)
    vis.save(args.output)

    print_nonzero_target(target)
    print(f"\n已保存可视化图片: {args.output}")
    print("\n你现在可以讲这几件事:")
    print("1. 图像被划分成 7x7 网格")
    print("2. 目标中心点落在哪个 cell, 就由哪个 cell 负责")
    print("3. target 里写入了 x,y,w,h,confidence,class")


if __name__ == "__main__":
    main()
