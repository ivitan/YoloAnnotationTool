# -*- coding: utf-8 -*-
r"""用 ONNX 模型对切片图片批量预标注（无需人工、无需 cv2，自动兼容 YOLOv5/v8）。

用法（单行，--dirs 多个目录用英文逗号分隔）:
  python auto_label.py --onnx "xxx.onnx" --dirs "E:\data\dir1,E:\data\dir2"
  python auto_label.py --onnx "xxx.onnx" --dirs "E:\data\dir1" --conf 0.30 --json --overwrite

输出:
  - 每张图旁生成同名 .txt（YOLO 格式: 类别id 归一化cx cy w h），无检出则写空 txt
  - 加 --json 时额外生成同名 .json（X-AnyLabeling 格式，便于日后人工修正）
  - 默认已有 txt 的图会跳过（断点续跑），加 --overwrite 才覆盖

模型格式按 ONNX 输出形状自动识别:
  (1, N, 5+nc)  -> YOLOv5（前处理与 X-AnyLabeling 一致：直接拉伸到输入尺寸）
  (1, 4+nc, N)  -> YOLOv8（letterbox + 补灰边）
依赖: python -m pip install onnxruntime numpy pillow
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image


def letterbox(im, w, h):
    """等比缩放并补灰边到 w×h，返回 (画布, gain, padw, padh)。"""
    iw, ih = im.size
    gain = min(w / iw, h / ih)
    nw, nh = max(1, round(iw * gain)), max(1, round(ih * gain))
    im_r = im.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (w, h), (114, 114, 114))
    padw, padh = (w - nw) // 2, (h - nh) // 2
    canvas.paste(im_r, (padw, padh))
    return canvas, gain, padw, padh


def nms(boxes, scores, iou_thr):
    """纯 numpy NMS。boxes: (N,4) x1y1x2y2。返回保留索引列表。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / np.maximum(areas[i] + areas[order[1:]] - inter, 1e-9)
        order = order[1:][iou <= iou_thr]
    return keep


def postprocess_v5(out, conf_thr, iou_thr, iw, ih, input_w, input_h):
    """解析 YOLOv5 输出 (1, N, 5+nc)。行 = [cx,cy,w,h,obj,cls...]，已解码、已 sigmoid。

    坐标为输入像素尺度；X-AnyLabeling 前处理是直接拉伸（非 letterbox），
    因此还原 = 乘 image/input 比例。
    """
    xf, yf = iw / input_w, ih / input_h
    rows = out[0]
    confs = rows[:, 4]
    cls_ids = rows[:, 5:].argmax(axis=1)
    cls_scores = rows[np.arange(len(rows)), 5 + cls_ids]
    mask = (confs >= conf_thr) & (cls_scores > conf_thr)
    rows, confs, cls_ids = rows[mask], confs[mask], cls_ids[mask]
    if len(rows) == 0:
        return []

    cx = rows[:, 0] * xf
    cy = rows[:, 1] * yf
    bw = rows[:, 2] * xf
    bh = rows[:, 3] * yf
    x1 = np.clip(cx - bw / 2, 0, iw)
    y1 = np.clip(cy - bh / 2, 0, ih)
    x2 = np.clip(cx + bw / 2, 0, iw)
    y2 = np.clip(cy + bh / 2, 0, ih)
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    results = []
    for cid in np.unique(cls_ids):
        idx = np.where(cls_ids == cid)[0]
        keep = nms(boxes[idx], confs[idx], iou_thr)
        for k in keep:
            b = boxes[idx][k]
            results.append((int(cid), float(confs[idx][k]), float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    results.sort(key=lambda r: -r[1])
    return results


def postprocess_v8(output, gain, padw, padh, conf_thr, iou_thr, iw, ih):
    """解析 YOLOv8 输出 (1, 4+nc, N)，返回原图坐标检出列表。"""
    pred = output[0].T  # (N, 4+nc)
    boxes_c = pred[:, :4]
    scores_all = pred[:, 4:]
    cls_ids = scores_all.argmax(axis=1)
    confs = scores_all[np.arange(len(scores_all)), cls_ids]
    mask = confs > conf_thr
    boxes_c, cls_ids, confs = boxes_c[mask], cls_ids[mask], confs[mask]
    if len(boxes_c) == 0:
        return []

    # letterbox 坐标 -> 原图坐标
    cx = (boxes_c[:, 0] - padw) / gain
    cy = (boxes_c[:, 1] - padh) / gain
    bw = boxes_c[:, 2] / gain
    bh = boxes_c[:, 3] / gain
    x1 = np.clip(cx - bw / 2, 0, iw)
    y1 = np.clip(cy - bh / 2, 0, ih)
    x2 = np.clip(cx + bw / 2, 0, iw)
    y2 = np.clip(cy + bh / 2, 0, ih)
    boxes = np.stack([x1, y1, x2, y2], axis=1)

    # 按类别分别 NMS
    results = []
    for cid in np.unique(cls_ids):
        idx = np.where(cls_ids == cid)[0]
        keep = nms(boxes[idx], confs[idx], iou_thr)
        for k in keep:
            b = boxes[idx][k]
            results.append((int(cid), float(confs[idx][k]), float(b[0]), float(b[1]), float(b[2]), float(b[3])))
    results.sort(key=lambda r: -r[1])
    return results


def load_model(onnx_path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    width, height = int(inp[3]), int(inp[2])
    # 输出形状判型：(1,N,5+nc)=v5；(1,4+nc,N)=v8。nc 未知时先按维度特征判断
    if isinstance(out_shape, list) and len(out_shape) == 3 and out_shape[2] and out_shape[1] == 1:
        mtype = "v5"
    elif isinstance(out_shape, list) and len(out_shape) == 3 and out_shape[1] and out_shape[2] == 1:
        mtype = "v8"
    else:
        # 兜底：v8 的 dim2 是 anchor 数（8400 量级），v5 的 dim1 是 anchor 数
        mtype = "v5" if (out_shape[1] or 0) > (out_shape[2] or 1) else "v8"
    return sess, width, height, mtype


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="ONNX 模型路径（相对路径按当前目录解析）")
    ap.add_argument("--dirs", required=True, help="图片目录，多个用英文逗号分隔")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值（默认 0.45）")
    ap.add_argument("--json", action="store_true", help="同时输出 X-AnyLabeling json（便于日后人工修正）")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的 txt/json（默认跳过，断点续跑）")
    args = ap.parse_args()

    onnx_path = os.path.abspath(args.onnx)
    if not os.path.isfile(onnx_path):
        print(f"[错误] 找不到 onnx: {onnx_path}")
        sys.exit(1)

    dirs = [d.strip().strip('"') for d in args.dirs.split(",") if d.strip()]
    for d in dirs:
        if not os.path.isdir(d):
            print(f"[错误] 目录不存在: {d}")
            sys.exit(1)

    print(f"[1/2] 加载模型: {onnx_path}")
    sess, width, height, mtype = load_model(onnx_path)
    inp_name = sess.get_inputs()[0].name
    print(f"      判定为 YOLO{mtype.upper()}  输入 {width}x{height}  conf={args.conf}  iou={args.iou}")

    jpgs = []
    for d in dirs:
        for cur, _sub, files in os.walk(d):  # 递归扫描所有层级的子目录
            for name in files:
                if name.lower().endswith(".jpg"):
                    jpgs.append(os.path.join(cur, name))
    jpgs.sort()
    print(f"[2/2] 共 {len(jpgs)} 张图，开始预标 ...")

    n_done = n_skip = n_empty = n_box = 0
    t0 = time.time()
    for i, jp in enumerate(jpgs, 1):
        stem = os.path.splitext(jp)[0]
        txt_path = stem + ".txt"
        json_path = stem + ".json"
        if not args.overwrite and os.path.isfile(txt_path):
            n_skip += 1
            continue

        im = Image.open(jp).convert("RGB")
        iw, ih = im.size
        if mtype == "v5":
            # 与 X-AnyLabeling 一致：直接拉伸到输入尺寸
            canvas = im.resize((width, height), Image.BILINEAR)
            blob = np.asarray(canvas, dtype=np.float32) / 255.0
            blob = blob.transpose(2, 0, 1)[None]  # 1,3,H,W
            output = sess.run(None, {inp_name: np.ascontiguousarray(blob)})[0]
            dets = postprocess_v5(output, args.conf, args.iou, iw, ih, width, height)
        else:
            canvas, gain, padw, padh = letterbox(im, width, height)
            blob = np.asarray(canvas, dtype=np.float32) / 255.0
            blob = blob.transpose(2, 0, 1)[None]  # 1,3,H,W
            output = sess.run(None, {inp_name: np.ascontiguousarray(blob)})[0]
            dets = postprocess_v8(output, gain, padw, padh, args.conf, args.iou, iw, ih)

        lines = []
        for cid, cf, x1, y1, x2, y2 in dets:
            bcx, bcy = (x1 + x2) / 2 / iw, (y1 + y2) / 2 / ih
            bw, bh = (x2 - x1) / iw, (y2 - y1) / ih
            lines.append(f"{cid} {bcx:.6f} {bcy:.6f} {bw:.6f} {bh:.6f}")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))

        if args.json:
            shapes = []
            for cid, cf, x1, y1, x2, y2 in dets:
                shapes.append({
                    "label": str(cid),
                    "points": [[round(x1, 1), round(y1, 1)], [round(x2, 1), round(y2, 1)]],
                    "group_id": None,
                    "description": f"conf={cf:.3f}",
                    "shape_type": "rectangle",
                    "flags": {},
                })
            doc = {
                "version": "5.3.1",
                "flags": {},
                "shapes": shapes,
                "imagePath": os.path.basename(jp),
                "imageData": None,
                "imageHeight": ih,
                "imageWidth": iw,
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(doc, f, ensure_ascii=False, indent=2)

        n_done += 1
        n_empty += 1 if not dets else 0
        n_box += len(dets)
        if i % 50 == 0 or i == len(jpgs):
            speed = n_done / max(time.time() - t0, 1e-6)
            print(f"  进度 {i}/{len(jpgs)}  已标 {n_done}  跳过 {n_skip}  空结果 {n_empty}  框数 {n_box}  {speed:.1f} 张/秒")

    print("\n===== 预标完成 =====")
    print(f"处理 {n_done} 张（跳过已有 {n_skip} 张），检出框 {n_box} 个")
    print("下一步: 用 分类脚本/batch_split.py 划分训练/验证集")


if __name__ == "__main__":
    main()
