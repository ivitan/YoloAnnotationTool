# -*- coding: utf-8 -*-
"""校验导出的 ONNX 与原始 YOLOv5 权重的一致性，并复刻 X-AnyLabeling 的后处理链路。

用法（路径全部参数化，不再写死模型）:
  # ONNX 与 .pt 不在同一目录时，显式给 --out
  python verify_onnx.py --ckpt D:/sanxia/jin.pt --out D:/sanxia/xanylabeling --imgsz 640 1280
  # ONNX 与 .pt 同目录时，只给 --ckpt 即可
  python verify_onnx.py --ckpt ./jin.pt

说明:
  - --imgsz 必须与导出时 export_xanylabeling.py --imgsz 保持一致，用来推导 ONNX 文件名
    （640 -> {stem}.onnx，其余 -> {stem}_{sz}.onnx）。
  - 权重加载与 export 一致：优先取 EMA 权重，否则取 model，确保验证的是「被导出的那份权重」。
"""
import argparse
import importlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "yolov5_pkg"))
for n in ["yolov5", "yolov5.models", "yolov5.models.common", "yolov5.models.experimental", "yolov5.models.yolo"]:
    importlib.import_module(n)
import yolov5.models as _m

sys.modules["models"] = _m
for sub in ["common", "experimental", "yolo"]:
    sys.modules[f"models.{sub}"] = importlib.import_module(f"yolov5.models.{sub}")
from yolov5.models.yolo import Detect  # noqa


def xanylabeling_postprocess(out, image_w, image_h, input_w, input_h, classes, conf_thr=0.25, score_thr=0.25, nms_thr=0.45):
    """逐行复刻 X-AnyLabeling services/auto_labeling/yolov5.py 的 post_process。"""
    class_ids, confidences, boxes = [], [], []
    rows = out.shape[1]
    x_factor, y_factor = image_w / input_w, image_h / input_h
    for r in range(rows):
        row = out[0][r]
        confidence = row[4]
        if confidence >= conf_thr:
            classes_scores = row[5:]
            class_id = np.argmax(classes_scores)
            if classes_scores[class_id] > score_thr:
                confidences.append(float(confidence))
                class_ids.append(int(class_id))
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                left = int((cx - w / 2) * x_factor)
                top = int((cy - h / 2) * y_factor)
                boxes.append(np.array([left, top, int(w * x_factor), int(h * y_factor)]))
    if not boxes:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_thr, nms_thr)
    res = []
    for i in np.array(indices).flatten():
        b = boxes[i]
        res.append({"label": classes[class_ids[i]], "score": round(confidences[i], 4),
                    "box": [int(b[0]), int(b[1]), int(b[0] + b[2]), int(b[1] + b[3])]})
    return res


def main():
    ap = argparse.ArgumentParser(description="校验 YOLOv5 导出的 ONNX 与原始权重一致性")
    ap.add_argument("--ckpt", required=True, help="YOLOv5 .pt 权重路径（与导出时 --weights 一致）")
    ap.add_argument("--out", default=None, help="ONNX 所在目录；默认与 --ckpt 同目录")
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640, 1280],
                    help="导出时的输入尺寸列表，需与 export_xanylabeling.py --imgsz 一致")
    args = ap.parse_args()

    CKPT = Path(args.ckpt).resolve()
    OUT = Path(args.out).resolve() if args.out else CKPT.parent
    OUT.mkdir(parents=True, exist_ok=True)
    stem = CKPT.stem

    # ---- 加载权重：与 export_xanylabeling.py 保持一致（优先 EMA）
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        model = ckpt["ema"] if ckpt.get("ema") is not None else ckpt["model"]
    else:
        model = ckpt
    model = model.float().eval().fuse()
    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True
    _n = model.names
    NAMES = [_n[i] for i in sorted(_n)] if isinstance(_n, dict) else list(_n)

    # ---- 推导 ONNX 文件名（与 export_xanylabeling.py 命名一致）
    onnx_specs = {}
    for sz in args.imgsz:
        tag = "" if sz == 640 else f"_{sz}"
        onnx_specs[f"{stem}{tag}.onnx"] = (sz, sz)

    report = {}
    for onnx_file, (iw, ih) in onnx_specs.items():
        p = OUT / onnx_file
        if not p.exists():
            print(f"[!] 跳过（文件不存在）: {p}")
            continue
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(7).random((1, 3, ih, iw)).astype(np.float32)
        got = sess.run(None, {sess.get_inputs()[0].name: rng})[0]
        with torch.no_grad():
            ref = model(torch.from_numpy(rng))[0].numpy()

        d = np.abs(ref - got)
        per_ch = {
            "xywh(px)": float(d[..., :4].max()),
            "obj_conf": float(d[..., 4].max()),
            "cls_conf": float(d[..., 5:].max()),
        }

        # 用同一张 3 通道图片模拟 X-AnyLabeling 的 cv2.dnn 前处理 → ONNX 推理
        img = (rng[0].transpose(1, 2, 0) * 255).astype(np.uint8)
        blob = cv2.dnn.blobFromImage(img, 1 / 255, (iw, ih), [0, 0, 0], swapRB=1, crop=False)
        out2 = sess.run(None, {sess.get_inputs()[0].name: np.ascontiguousarray(blob)})[0]
        dets = xanylabeling_postprocess(out2, img.shape[1], img.shape[0], iw, ih, NAMES)
        blob_match = float(np.abs(blob[0] - rng[0]).max())

        report[onnx_file] = {
            "input": [d.dim_value for d in onnx.load(str(p)).graph.input[0].type.tensor_type.shape.dim],
            "output": [d.dim_value for d in onnx.load(str(p)).graph.output[0].type.tensor_type.shape.dim],
            "rows": int(got.shape[1]),
            "max_abs_diff_per_channel": per_ch,
            "mean_abs_diff": float(d.mean()),
            "cv2_blob_vs_tensor_max_diff": blob_match,
            "postprocess_runs": True,
            "random_img_detections": len(dets),
            "opsets": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in onnx.load(str(p)).opset_import],
        }
        print(json.dumps({onnx_file: report[onnx_file]}, ensure_ascii=False, indent=2))

    (OUT / "_verify_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[done] ->", OUT / "_verify_report.json")


if __name__ == "__main__":
    main()
