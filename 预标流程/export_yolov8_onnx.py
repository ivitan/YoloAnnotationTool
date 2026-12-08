# -*- coding: utf-8 -*-
r"""YOLOv8 .pt 模型导出为 ONNX（供 X-AnyLabeling 与 auto_label.py 预标使用）。

用法（单行）:
  python export_yolov8_onnx.py --pt "xxx.pt"
  python export_yolov8_onnx.py --pt "xxx.pt" --imgsz 1280 --out "输出目录"

说明:
  - 仅适用 YOLOv8（ultralytics 保存的 pt）；原 export_xanylabeling.py 只支持 YOLOv5，勿混用。
  - 导出结果默认生成在 pt 同目录，文件名 xxx.onnx。
  - imgsz 决定 ONNX 的输入分辨率，之后预标会自动读取该尺寸，无需手动传。
"""
import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True, help="YOLOv8 pt 模型路径")
    ap.add_argument("--imgsz", type=int, default=640, help="导出输入分辨率（默认 640）")
    ap.add_argument("--out", default=None, help="输出目录（默认 pt 所在目录）")
    ap.add_argument("--opset", type=int, default=12, help="ONNX opset（默认 12）")
    args = ap.parse_args()

    pt = os.path.abspath(args.pt)
    if not os.path.isfile(pt):
        print(f"[错误] 找不到 pt 文件: {pt}")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[错误] 未安装 ultralytics，请先执行:")
        print('       python -m pip install ultralytics onnxruntime')
        sys.exit(1)

    print(f"[1/2] 加载模型: {pt}")
    model = YOLO(pt)

    if args.out:
        out_dir = os.path.abspath(args.out)
        os.makedirs(out_dir, exist_ok=True)
        os.chdir(out_dir)

    print(f"[2/2] 导出 ONNX (imgsz={args.imgsz}, opset={args.opset}) ...")
    onnx_path = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=True,
        dynamic=False,
        half=False,
        device="cpu",
    )
    onnx_path = os.path.abspath(onnx_path)
    if not os.path.isfile(onnx_path):
        print(f"[错误] 导出失败，未找到 {onnx_path}")
        sys.exit(1)

    # 用 onnxruntime 校验输入输出形状
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        out = sess.get_outputs()[0]
        size_mb = os.path.getsize(onnx_path) / 1048576
        print("\n===== 导出完成 =====")
        print(f"ONNX 路径 : {onnx_path}")
        print(f"大小      : {size_mb:.1f} MB")
        print(f"输入      : {inp.name} {inp.shape}")
        print(f"输出      : {out.name} {out.shape}")
        print("下一步    : 用 make_model_yaml.py 生成 X-AnyLabeling 配置")
    except ImportError:
        print(f"导出完成: {onnx_path}（未装 onnxruntime，跳过形状校验）")


if __name__ == "__main__":
    main()
