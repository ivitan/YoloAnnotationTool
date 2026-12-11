# -*- coding: utf-8 -*-
r"""为 X-AnyLabeling 生成 ONNX 模型配置 yaml（自动识别 YOLOv5 / YOLOv8）。

用法（单行，onnx 放本文件夹时直接写文件名）:
  python make_model_yaml.py --onnx "xxx.onnx"
  python make_model_yaml.py --onnx "xxx.onnx" --classes "class_id.txt" --conf 0.25 --out "模型onnx"

说明:
  - --classes 类别清单 txt，每行一个类名，行号即类别 id（从 0 开始），必须与训练顺序一致。
    不传时自动在脚本上级目录找 class_id.txt（本项目 7 类）。
  - 模型类型按 ONNX 输出形状自动判定：
      (1, N, 5+nc)  -> type: yolov5
      (1, 4+nc, N)  -> type: yolov8
  - 生成的 yaml 与 onnx 同目录，X-AnyLabeling "加载自定义模型" 选择它即可。
"""
import argparse
import os
import sys


def find_default_classes():
    """默认类别文件：脚本上级目录的 class_id.txt（本项目 7 类）。"""
    here = os.path.dirname(os.path.abspath(__file__))
    cand = os.path.join(os.path.dirname(here), "class_id.txt")
    return cand if os.path.isfile(cand) else None


def names_from_onnx(onnx_path):
    """读 onnx metadata 里导出时写进去的 names（形如 {0: 'a', 1: 'b'}）。
    有这份就用它——它一定与模型输出通道一一对应，不会像 class_id.txt 那样张冠李戴。"""
    try:
        from ast import literal_eval
        import onnx
        m = onnx.load(onnx_path, load_external_data=False)
        for p in m.metadata_props:
            if p.key == "names":
                d = literal_eval(p.value)
                if isinstance(d, dict) and d:
                    return [str(d[k]) for k in sorted(d, key=lambda x: int(x))]
    except Exception:
        pass
    return []


def read_classes(path):
    with open(path, "r", encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True, help="ONNX 模型路径（相对路径按当前目录解析）")
    ap.add_argument("--classes", default=None,
                    help="类别清单 txt；不传则先用 onnx 内嵌 names，再退回上级目录 class_id.txt")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    ap.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值（默认 0.45）")
    ap.add_argument("--out", default=None, help="yaml 输出目录（默认 onnx 所在目录）")
    args = ap.parse_args()

    onnx_path = os.path.abspath(args.onnx)
    if not os.path.isfile(onnx_path):
        print(f"[错误] 找不到 onnx: {onnx_path}")
        sys.exit(1)

    try:
        import onnxruntime as ort
    except ImportError:
        print("[错误] 未安装 onnxruntime，请先执行:")
        print('       python -m pip install onnxruntime numpy')
        sys.exit(1)

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0].shape
    out_shape = sess.get_outputs()[0].shape
    if not (isinstance(inp, list) and len(inp) == 4 and inp[2] and inp[3]):
        print(f"[错误] 无法从 ONNX 读取输入尺寸: {inp}")
        sys.exit(1)
    height, width = int(inp[2]), int(inp[3])

    # ---- 类别来源：显式 --classes > onnx 内嵌 names > class_id.txt
    onnx_names = names_from_onnx(onnx_path)
    if args.classes:
        cls_file = os.path.abspath(args.classes)
        if not os.path.isfile(cls_file):
            print(f"[错误] 找不到类别文件: {cls_file}")
            sys.exit(1)
        classes, src = read_classes(cls_file), cls_file
        if onnx_names and len(onnx_names) != len(classes):
            print(f"[错误] 类别数对不上：--classes 给了 {len(classes)} 类，"
                  f"onnx 自带 {len(onnx_names)} 类")
            print("       onnx 自带：" + "，".join(f"{i}={n}" for i, n in enumerate(onnx_names)))
            print("       类数不同必然 id 错位，先核对再生成")
            sys.exit(1)
        if onnx_names and onnx_names != classes:
            print("[提示] 这份清单与 onnx 内嵌 names 名字不同：只改显示名没问题，"
                  "顺序不同则会 id 错位")
    elif onnx_names:
        classes, src = onnx_names, "onnx 内嵌 names（导出时写入）"
    else:
        cls_file = find_default_classes()
        if not cls_file:
            print("[错误] onnx 里没有 names，也没找到默认 class_id.txt，请用 --classes 指定（每行一个类名）")
            sys.exit(1)
        classes, src = read_classes(cls_file), cls_file
    print(f"类别来源: {src}  类别数: {len(classes)} -> {classes}")

    # 按输出形状自动判定模型类型
    if isinstance(out_shape, list) and len(out_shape) == 3 and out_shape[2] == 5 + len(classes):
        mtype = "yolov5"
        print(f"输出 {out_shape} -> 判定为 YOLOv5（每行 5+nc）")
    elif isinstance(out_shape, list) and len(out_shape) == 3 and out_shape[1] == 4 + len(classes):
        mtype = "yolov8"
        print(f"输出 {out_shape} -> 判定为 YOLOv8（通道 4+nc）")
    else:
        print(f"[错误] 输出形状 {out_shape} 与类别数 {len(classes)} 不匹配，"
              f"请确认 --classes 与训练该模型的类别一致")
        sys.exit(1)

    out_dir = os.path.abspath(args.out) if args.out else os.path.dirname(onnx_path)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(onnx_path))[0]
    yaml_path = os.path.join(out_dir, stem + ".yaml")

    lines = []
    lines.append(f"type: {mtype}")
    lines.append(f"name: {stem}")
    lines.append(f"display_name: {stem}")
    lines.append(f"model_path: {os.path.basename(onnx_path)}")
    lines.append(f"input_width: {width}")
    lines.append(f"input_height: {height}")
    lines.append(f"score_threshold: {args.conf}")
    lines.append(f"nms_threshold: {args.iou}")
    lines.append(f"confidence_threshold: {args.conf}")
    lines.append("classes:")
    for c in classes:
        lines.append(f"  - {c}")
    lines.append(f"iou_threshold: {args.iou}")
    lines.append(f"conf_threshold: {args.conf}")
    lines.append("max_det: 300")
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    # 配套类别表：跟着模型走（一套模型 = onnx + yaml + id.txt），
    # 换模型不会拿错；2.4 转 txt 时脚本会扫模型目录，自动认这一份
    id_path = os.path.join(out_dir, stem + "_id.txt")
    with open(id_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(classes) + "\n")

    print("\n===== 生成完成 =====")
    print(f"yaml : {yaml_path}")
    print(f"类别 : {id_path}（与模型配套，2.4 转 txt 时会自动认这份）")
    print("使用 : X-AnyLabeling -> AI -> 加载自定义模型 -> 选择该 yaml")


if __name__ == "__main__":
    main()
