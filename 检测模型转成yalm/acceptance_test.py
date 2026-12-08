# -*- coding: utf-8 -*-
"""X-AnyLabeling 交付物验收：
1) 校验 yaml 字段是否同时满足 AnyLabeling / X-AnyLabeling 两代适配器的 required 字段
2) 校验 model_path 相对解析、input_width/height 与 ONNX 图一致、classes 与模型 names 一致
3) 在真实照片上比对 PyTorch 与 ONNX 两条推理链的检测结果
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
import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--weights", required=True)
ap.add_argument("--outdir", required=True)
ap.add_argument("--yamls", nargs="+", required=True)
ap.add_argument("--report", default="_acceptance_report.json")
args = ap.parse_args()

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS / "yolov5_pkg"))
for n in ["yolov5", "yolov5.models", "yolov5.models.common", "yolov5.models.experimental", "yolov5.models.yolo"]:
    importlib.import_module(n)
import yolov5.models as _m  # noqa

sys.modules["models"] = _m
for sub in ["common", "experimental", "yolo"]:
    sys.modules[f"models.{sub}"] = importlib.import_module(f"yolov5.models.{sub}")
from yolov5.models.yolo import Detect  # noqa

DIR = Path(args.outdir)

# 两代适配器的 required_config_names（取自官方源码 / 官方文档）
REQ_ANYLABELING = ["type", "name", "display_name", "model_path", "input_width", "input_height",
                   "score_threshold", "nms_threshold", "confidence_threshold", "classes"]
REQ_XANYLABELING = ["type", "name", "display_name", "model_path", "iou_threshold",
                    "conf_threshold", "max_det", "classes"]

ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
model = (ckpt.get("ema") if isinstance(ckpt, dict) and ckpt.get("ema") is not None
         else ckpt["model"] if isinstance(ckpt, dict) else ckpt)
model = model.float().eval().fuse()
for m in model.modules():
    if isinstance(m, Detect):
        m.dynamic = False
        m.export = True


def postprocess(out, iw, ih, img_w, img_h, classes, conf_thr, score_thr, nms_thr):
    class_ids, confidences, boxes = [], [], []
    xf, yf = img_w / iw, img_h / ih
    for r in range(out.shape[1]):
        row = out[0][r]
        if row[4] >= conf_thr:
            cs = row[5:]
            cid = int(np.argmax(cs))
            if cs[cid] > score_thr:
                confidences.append(float(row[4]))
                class_ids.append(cid)
                cx, cy, w, h = row[0], row[1], row[2], row[3]
                boxes.append(np.array([int((cx - w / 2) * xf), int((cy - h / 2) * yf),
                                       int(w * xf), int(h * yf)]))
    if not boxes:
        return []
    idx = np.array(cv2.dnn.NMSBoxes(boxes, confidences, conf_thr, nms_thr)).flatten()
    return [{"label": classes[class_ids[i]], "score": round(confidences[i], 4),
             "box": [int(boxes[i][0]), int(boxes[i][1]), int(boxes[i][0] + boxes[i][2]), int(boxes[i][1] + boxes[i][3])]}
            for i in idx]


results = {}
for yml in args.yamls:
    cfg = yaml.safe_load((DIR / yml).read_text(encoding="utf-8"))
    missing_a = [k for k in REQ_ANYLABELING if k not in cfg]
    missing_x = [k for k in REQ_XANYLABELING if k not in cfg]
    onnx_path = DIR / cfg["model_path"]           # 模拟 get_model_abs_path 的相对解析
    g = onnx.load(str(onnx_path)).graph
    in_shape = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    out_shape = [d.dim_value for d in g.output[0].type.tensor_type.shape.dim]

    entry = {
        "yaml": yml,
        "type": cfg["type"],
        "model_path_resolved": str(onnx_path),
        "model_path_exists": onnx_path.is_file(),
        "missing_required_anylabeling": missing_a,
        "missing_required_xanylabeling": missing_x,
        "input_size_matches_graph": in_shape[2:] == [cfg["input_height"], cfg["input_width"]],
        "nc_matches_classes": out_shape[2] == 5 + len(cfg["classes"]),
        "classes": cfg["classes"],
        "thresholds_consistent": cfg["conf_threshold"] == cfg["confidence_threshold"] == cfg["score_threshold"]
                               and cfg["iou_threshold"] == cfg["nms_threshold"],
    }

    # --- 真实照片上比对 PyTorch vs ONNX ---
    img_path = TOOLS / "yolov5_pkg" / "yolov5" / "data" / "images" / "bus.jpg"
    im0 = cv2.imread(str(img_path))
    iw = ih = cfg["input_width"]
    blob = cv2.dnn.blobFromImage(im0, 1 / 255, (iw, ih), [0, 0, 0], swapRB=1, crop=False)
    arr = np.ascontiguousarray(blob)

    with torch.no_grad():
        y_pt = model(torch.from_numpy(arr))[0].numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y_onnx = sess.run(None, {sess.get_inputs()[0].name: arr})[0]

    det_pt = postprocess(y_pt, iw, ih, im0.shape[1], im0.shape[0], cfg["classes"], 0.01, 0.01, 0.45)
    det_onnx = postprocess(y_onnx, iw, ih, im0.shape[1], im0.shape[0], cfg["classes"], 0.01, 0.01, 0.45)
    entry["real_image_test"] = {
        "image": img_path.name,
        "pt_raw_max_abs_diff": float(np.max(np.abs(y_pt - y_onnx))),
        "pt_detections": len(det_pt),
        "onnx_detections": len(det_onnx),
        "detections_identical": det_pt == det_onnx,
        "sample": det_onnx[:3],
    }
    results[yml] = entry
    print(json.dumps({yml: entry}, ensure_ascii=False, indent=2))

(DIR / args.report).write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
ok = all(not v["missing_required_anylabeling"] and not v["missing_required_xanylabeling"]
         and v["model_path_exists"] and v["input_size_matches_graph"] and v["nc_matches_classes"]
         and v["real_image_test"]["detections_identical"] for v in results.values())
print("\n=== ACCEPTANCE:", "PASS" if ok else "FAIL", "===")
