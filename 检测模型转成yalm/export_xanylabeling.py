# -*- coding: utf-8 -*-
"""
jin.pt (YOLOv5s, 7 classes) -> X-AnyLabeling 可用的 ONNX 模型

为什么要这么绕：
  jin.pt 是用 YOLOv5 官方仓库训练并保存的（pickle 里引用 models.common / models.yolo），
  ultralytics 8.x 会直接拒绝加载（"appears to be an Ultralytics YOLOv5 model"）。
  因此这里把官方 yolov5 包的 models 模块注册成 `models.*` 别名后再反序列化。

用法:
  python export_xanylabeling.py --weights D:/sanxia/jin.pt --outdir D:/sanxia/xanylabeling --imgsz 640 1280
"""
import argparse
import importlib
import json
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------- yolov5 加载桥接
YOLOV5_PKG = Path(__file__).resolve().parent / "yolov5_pkg"


def register_yolov5_modules():
    """把 yolov5 包内的 models.* 注册到 sys.modules，使 YOLOv5 权重可以反序列化。"""
    sys.path.insert(0, str(YOLOV5_PKG))
    names = [
        "yolov5",
        "yolov5.models",
        "yolov5.models.common",
        "yolov5.models.experimental",
        "yolov5.models.yolo",
    ]
    mods = {n: importlib.import_module(n) for n in names}
    # pickle 里记录的是 models.xxx，而不是 yolov5.models.xxx
    sys.modules["models"] = mods["yolov5.models"]
    sys.modules["models.common"] = mods["yolov5.models.common"]
    sys.modules["models.experimental"] = mods["yolov5.models.experimental"]
    sys.modules["models.yolo"] = mods["yolov5.models.yolo"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[640])
    ap.add_argument("--opset", type=int, default=12)
    ap.add_argument("--simplify", action="store_true")
    ap.add_argument("--fuse", action="store_true", default=True)
    ap.add_argument(
        "--exporter",
        choices=["legacy", "dynamo"],
        default="legacy",
        help="legacy=TorchScript 导出器（YOLOv5 官方默认，图结构与 X-AnyLabeling 适配一致）；dynamo=torch2.13 新导出器",
    )
    args = ap.parse_args()

    register_yolov5_modules()

    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from yolov5.export import export_onnx
    from yolov5.models.yolo import Detect

    if args.exporter == "legacy":
        # torch>=2.9 起 torch.onnx.export 默认 dynamo=True（需要 onnxscript，且图结构不同）。
        # yolov5 的 export_onnx 未暴露该参数，这里强制回退到传统导出器。
        _orig_export = torch.onnx.export

        def _legacy_export(*a, **kw):
            kw["dynamo"] = False
            return _orig_export(*a, **kw)

        torch.onnx.export = _legacy_export

    weights = Path(args.weights)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    report = {"weights": str(weights), "opset": args.opset, "models": []}

    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    # 完整训练 checkpoint（带 optimizer/ema）时，官方 strip_optimizer 会用 EMA 覆盖 model，
    # EMA 权重通常泛化更好，因此优先取 ema。
    used_ema = False
    if isinstance(ckpt, dict):
        if ckpt.get("ema") is not None:
            model, used_ema = ckpt["ema"], True
        else:
            model = ckpt["model"]
    else:
        model = ckpt
    names = model.names
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    model = model.float().eval()
    if args.fuse:
        model = model.fuse()
    # 关键：export 模式标记必须打在 Detect 子模块上（官方 export.py 的做法），
    # 输出才会合并成单张量 (1, N, 5+nc)；打在顶层 model 上是无效的。
    for m in model.modules():
        if isinstance(m, Detect):
            m.dynamic = False
            m.export = True

    report["arch"] = {
        "yaml": getattr(model, "yaml_file", None),
        "nc": int(model.nc),
        "names": list(names),
        "params": int(sum(p.numel() for p in model.parameters())),
        "stride": int(max(model.stride)),
        "ckpt_date": ckpt.get("date") if isinstance(ckpt, dict) else None,
        "epoch": ckpt.get("epoch") if isinstance(ckpt, dict) else None,
        "ckpt_keys": sorted(ckpt.keys()) if isinstance(ckpt, dict) else [],
        "weights_source": "ema" if used_ema else "model",
    }
    print("[i] arch:", json.dumps(report["arch"], ensure_ascii=False))
    print(f"[i] weights source: {'EMA' if used_ema else 'model (last epoch)'}")

    for imgsz in args.imgsz:
        tag = "" if imgsz == 640 else f"_{imgsz}"
        onnx_path = outdir / f"{weights.stem}{tag}.onnx"
        im = torch.zeros(1, 3, imgsz, imgsz)

        f, model_onnx = export_onnx(
            model, im, onnx_path, args.opset, False, False, prefix="X-AnyLabeling:"
        )
        if args.simplify:
            try:
                import onnxslim

                model_onnx = onnxslim.slim(model_onnx)
                # 简化后重新校验
                onnx.checker.check_model(model_onnx)
                onnx.save(model_onnx, onnx_path)
                print(f"[i] simplified with onnxslim {onnxslim.__version__}")
            except Exception as e:  # noqa
                print(f"[!] simplifier skipped: {e}")

        onnx.checker.check_model(onnx.load(onnx_path))
        graph = onnx.load(onnx_path).graph
        inp = graph.input[0]
        out = graph.output[0]
        in_shape = [d.dim_value if d.dim_value else d.dim_param for d in inp.type.tensor_type.shape.dim]
        out_shape = [d.dim_value if d.dim_value else d.dim_param for d in out.type.tensor_type.shape.dim]

        # ---- 数值一致性：ONNX Runtime vs PyTorch
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0).random((1, 3, imgsz, imgsz)).astype(np.float32)
        with torch.no_grad():
            ref = model(torch.from_numpy(rng))
            ref = (ref[0] if isinstance(ref, (tuple, list)) else ref).numpy()
        got = sess.run(None, {sess.get_inputs()[0].name: rng})[0]
        max_abs = float(np.max(np.abs(ref - got)))
        out_ok = list(got.shape) == list(ref.shape)

        # ---- 复刻 X-AnyLabeling 的 post_process 读取方式，确认契约匹配
        rows = got.shape[1]
        row = got[0][0]
        contract_ok = got.ndim == 3 and got.shape[0] == 1 and got.shape[2] == 5 + int(model.nc)

        entry = {
            "file": onnx_path.name,
            "size_mb": round(onnx_path.stat().st_size / 1024 / 1024, 2),
            "input": {"name": inp.name, "shape": in_shape},
            "output": {"name": out.name, "shape": out_shape},
            "onnx_rows": int(rows),
            "pt_vs_onnx_max_abs_diff": max_abs,
            "shape_match": out_ok,
            "xanylabeling_contract_ok": bool(contract_ok),
            "metadata": {p.key: p.value for p in onnx.load(onnx_path).metadata_props},
        }
        report["models"].append(entry)
        print(
            f"[+] {onnx_path.name}  {entry['size_mb']}MB  in={in_shape} out={out_shape} "
            f"max_diff={max_abs:.3e}  contract_ok={contract_ok}"
        )

    (outdir / "_export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[done] report ->", outdir / "_export_report.json")


if __name__ == "__main__":
    main()
