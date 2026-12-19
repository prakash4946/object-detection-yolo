# Object Detection — YOLO-style geometry from scratch

## Problem
Implement the core machinery of YOLO-style detection — grid/anchor
assignment, box decoding, IoU, non-max suppression and mAP — correctly
and verifiably, without hiding behind a pretrained model.

## Approach
- `src/yolo/boxes.py`: pairwise IoU, YOLO encode (centre cell +
  best-anchor matching, log-space size targets) and decode
  (sigmoid centre offsets, anchor×exp size), class-aware NMS, and
  all-point interpolated AP / mAP.
- `src/yolo/data.py`: **synthetic** 64×64 scenes of coloured rectangles
  (3 classes) with exact ground-truth boxes, plus an honest classical
  detector (nearest class colour + connected components). Jittered
  duplicate detections are injected so NMS does real work.
- `src/yolo/torch_model.py`: optional PyTorch YOLO head skeleton,
  guarded and **not run** (torch is not a dependency here).

## How to run
```bash
pip install -r requirements.txt
python demo.py            # writes results.json
python -m unittest discover -s tests -v
```

## Actual results (from `python demo.py`, synthetic data)
```json
{
  "dataset": "synthetic coloured rectangles, 64x64, 3 classes (not real imagery)",
  "n_images": 120,
  "classes": [
    "red",
    "green",
    "blue"
  ],
  "detector": "classical colour-threshold + connected components (not learned)",
  "detections_before_nms": 622,
  "detections_after_nms": 315,
  "mAP@0.5": 1.0,
  "mAP@0.75": 1.0,
  "AP_per_class@0.5": {
    "red": 1.0,
    "green": 1.0,
    "blue": 1.0
  },
  "encode_decode_roundtrip_mean_best_iou": 1.0
}
```
High mAP is expected and **not** evidence of real-world detection
skill: objects are solid-colour rectangles separable by construction.
What it validates is the geometry/evaluation code (also unit-tested,
including an encode→decode round-trip).

## Limitations
- No learned detector is trained; the predictor is colour thresholding.
- Synthetic scenes: no occlusion, texture, scale variation or clutter.
- Single-scale grid (8×8, 3 anchors); no feature pyramid.

## Scale-up requirements
A real YOLO needs PyTorch (or similar), a labelled detection dataset
(COCO/VOC format with boxes per image), a pretrained backbone, GPU
training with augmentation, and anchor estimation on the target data.
