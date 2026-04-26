# YOLO Paper Reproduction Notes

一个最小化 YOLO 原理复现实验，重点演示 YOLOv1 的网格划分、标签编码、IoU 和 NMS，而不是完整训练论文级模型。

## Demos

- `grid_demo.py`: visualize 7x7 grid assignment and target encoding
- `nms_demo.py`: demonstrate IoU calculation and non-maximum suppression
- `report.md`: experiment notes and learning summary

## Outputs

- `grid_demo_output.png`
- `nms_before.png`
- `nms_after.png`

## Run

```bash
pip install matplotlib pillow numpy
python grid_demo.py
python nms_demo.py
```

This repository is intended as a learning-oriented remake of key YOLO ideas.
