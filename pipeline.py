# -*- coding: utf-8 -*-
r"""数据集预标流水线 · 菜单式（按文件夹分组，每个文件夹内的细分功能都能单独选）

用法:
  python pipeline.py                  # 交互菜单：选文件夹 -> 选细分功能
  python pipeline.py --list           # 只打印功能表，不执行
  python pipeline.py --step 2.2       # 非交互：只跑 2.2 批量预标
  python pipeline.py --step 4         # 非交互：跑「分类脚本」整组（4.1 -> 4.2）
  python pipeline.py --step all       # 全流程 1.1 -> 2.1 -> 2.2 -> 4.1 -> 5.1
  python pipeline.py --step 2.2 --dirs "E:\data" --conf 0.3   # 临时覆盖参数

功能表（分组 = 工程里的文件夹）:
  [1] 检测模型转成yalm
        1.1 导出 ONNX（YOLOv5 pt -> onnx，可多尺寸）
        1.2 校验 ONNX 与 pt 一致性（随机张量级比对）
        1.3 交付物验收（yaml 字段 + pt/onnx 双链推理比对）
  [2] 预标流程
        2.1 生成 X-AnyLabeling 模型 yaml
        2.2 批量预标（YOLO txt，可同时出 json）
        2.3 导出 ONNX（YOLOv8 pt -> onnx）
        2.4 json 转 YOLO txt（备选；常规在标注工具里导出 txt）
  [3] 图片变换（1920x1080）
        3.1 扫描目录批量拉伸（只给父目录，自动挑需要拉的）
        3.2 单目录拉伸
  [4] 分类脚本
        4.1 划分 train/test（演练 -> 一次确认全部）
        4.2 校验划分结果（组数/比例/交集/残留）
  [5] 打包
        5.1 整理 YOLO 目录 + 7z + jpg/txt 对账
  [A] 全流程   [S] 查看/修改配置   [V] 启动视频抽帧工具   [Q] 退出

旧命令兼容: --step export|yaml|label|resize|split|verify|pack 仍可用
            （分别等于 1.1 / 2.1 / 2.2 / 3.1 / 4.1 / 4.2 / 5.1）
配置保存在本脚本同目录 config.yaml（YAML，行尾 # 就是注释）。
"""
import argparse
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(HERE, "config.yaml")          # 当前配置（YAML，支持 # 注释）
CONFIG_JSON = os.path.join(HERE, "config.json")     # 旧格式，自动迁移后改名 .bak
DISK_CFG = {}                                       # config.yaml 里的原始值（不含命令行临时覆盖）

SPLIT_CONFIRM = True        # 4.1 是否真的移动文件（命令行 --apply 才置 True）
SPLIT_ALL = False           # 4.1 全部目录直接执行，不再逐目录确认（--yes / -y 或交互输 a）
CF_FROM_CLI = False         # classes_file 是命令行明确指定的（对不上就报错，不降级自动匹配）

EXTS = (".jpg", ".json", ".txt")
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# ---------------------------------------------------------------- 说明文字
DESC = {
    # 1 检测模型转成yalm
    "model_pt":        "1.x/2.3｜pt 模型路径（放本文件夹写文件名即可，也可写完整路径）",
    "outdir_onnx":     "1.x/2.3｜ONNX 输出目录（导出/校验/验收都用它）",
    "imgsz":           "1.x｜主输入尺寸，须为 32 的倍数",
    "imgsz_extra":     "1.x｜额外尺寸，如 [1280] 一次导两个；空列表=只导 imgsz",
    "opset":           "1.x/2.3｜ONNX opset 版本",
    "simplify":        "1.x｜是否用 onnxslim 图优化（YOLOv5 导出）",
    "exporter":        "1.1｜legacy=TorchScript（X-AnyLabeling 适配）/ dynamo=torch2 新导出器",
    # 2 预标流程
    "model_onnx":      "2.x｜ONNX 模型路径（1.1/2.3 导出成功后会自动指向产物）",
    "classes_file":    "2.1/2.4｜类别清单 txt（每行一个类名，顺序即 id）；2.1 留空=用 onnx 内嵌 names，2.4 留空=按标注标签自动挑",
    "yaml_out":        "2.1｜yaml 输出目录；留空=与 onnx 同目录",
    "conf":            "2.x｜置信度阈值，宁多勿漏可降到 0.15",
    "iou":             "2.x｜NMS IoU 阈值",
    "json_out":        "2.2｜是否同时输出 X-AnyLabeling json（True/False）",
    "overwrite":       "2.2/2.4｜True=覆盖已有 txt；False=跳过（断点续跑）",
    "label_names":     "2.4｜手填类别顺序（优先于任何 txt；没有 class id txt 才用）",
    # 3 图片变换
    "resize_root":     "3.1｜扫描目录（视频抽帧所在父目录），自动挑出需要拉伸的子目录",
    "resize_auto":     "3.1｜True=直接扫描上面的目录（不用清单）；False=按清单文件跑",
    "resize_list":     "3.1｜清单文件（仅 resize_auto=False 时用；每行一个目录名，# 开头为注释）",
    "resize_depth":    "3.1｜自动扫描层数，1=只看扫描目录的直接子目录（2=再往下钻一层）",
    "resize_dry":      "3.1｜True=只扫描并列出待拉伸目录，不实际执行",
    "resize_src":      "3.2｜单目录拉伸的源目录（留空则执行时再问）",
    "resize_w":        "3.x｜目标宽度",
    "resize_h":        "3.x｜目标高度",
    "resize_quality":  "3.x｜jpg 保存质量 1~100",
    "resize_workers":  "3.x｜并发线程数",
    # 4 分类脚本
    "data_dirs":       "2.2/4.x/5.x｜数据目录，可多个（填父目录也行，脚本自动展开一级子目录）",
    "train_ratio":     "4.1｜训练集比例，0.8 即 8:2",
    "seed":            "4.1｜随机种子，固定后重跑划分结果一致",
    # 5 打包
    "pack_out":        "5.1｜打包输出目录；留空=放在各数据目录旁边",
    "pack_prefix":     "5.1｜目标目录/zip 名前缀",
    "pack_val_names":  "5.1｜哪些源子目录当 val，按顺序取第一个存在的",
    "pack_workers":    "5.1｜复制并发线程数，硬盘快可加大",
    "zip_enable":      "5.1｜是否打 zip（False=只整理 YOLO 目录）",
    "zip_exe":         "5.1｜7z 可执行文件路径，装在别处时改这里",
    "zip_level":       "5.1｜0=仅存储（jpg 推荐最快），1~9=压缩",
    "pack_clean":      "5.1｜True=打出 zip 后删除中间生成的前缀-xxx 目录（只留 zip；副本是复制的，不碰源数据）",
    "pack_need_labels": "5.1｜True=labels 为空视为异常；False=只出图片包，不检查标签",
}

DEFAULTS = {
    # ---- 1 检测模型转成yalm ----
    "model_pt": "",
    "outdir_onnx": "模型onnx",
    "imgsz": 640,
    "imgsz_extra": [],
    "opset": 12,
    "simplify": True,
    "exporter": "legacy",
    # ---- 2 预标流程 ----
    "model_onnx": "",
    "classes_file": "",
    "yaml_out": "",
    "conf": 0.25,
    "iou": 0.45,
    "json_out": True,
    "overwrite": False,
    "label_names": [],
    # ---- 3 图片变换 ----
    "resize_root": "",
    "resize_auto": True,
    "resize_list": "",
    "resize_depth": 1,
    "resize_dry": False,
    "resize_src": "",
    "resize_w": 1920,
    "resize_h": 1080,
    "resize_quality": 95,
    "resize_workers": 8,
    # ---- 4 分类脚本 ----
    "data_dirs": [],
    "train_ratio": 0.8,
    "seed": 42,
    # ---- 5 打包 ----
    "pack_out": "",
    "pack_prefix": "dataset-",
    "pack_val_names": ["test", "valid"],
    "pack_workers": 16,
    "zip_enable": True,
    "zip_exe": "C:\\Program Files\\7-Zip\\7z.exe",
    "zip_level": 0,
    "pack_clean": False,
    "pack_need_labels": True,
}

# 配置分块：写 config.yaml 和 --show-config 都按这个顺序分组，块内顺序即显示/编号顺序
# (块标题, [配置项...])；没列到的键会落到最后的「其他」块
SECTIONS = [
    # (块标题, [配置项...], 附加提示行)
    ("0. 数据目录（先填这里：2.2 预标、4.x 划分、5.x 打包共用）", ["data_dirs"],
     "下面阶段2 / 4 / 5 读的都是这一项，不用重复填"),
    ("阶段1　模型转 ONNX（1.1 导出 / 1.2 校验 / 1.3 验收）",
     ["model_pt", "outdir_onnx", "imgsz", "imgsz_extra", "opset", "simplify", "exporter"],
     ""),
    ("阶段2　预标与标注转换（2.1 yaml / 2.2 预标 / 2.3 导出 / 2.4 json→txt）",
     ["model_onnx", "classes_file", "yaml_out", "conf", "iou", "json_out", "overwrite",
      "label_names"],
     "2.2 / 2.4 要处理哪些目录：见最上方「0. 数据目录」的 data_dirs\n"
     "classes_file：不同场景各有一份 class id txt，跑 2.4 时会列出几份让你选编号；留空=按标注标签自动挑"),
    ("阶段3　拉伸 1920x1080（3.1 批量 / 3.2 单目录）",
     ["resize_root", "resize_auto", "resize_list", "resize_depth", "resize_dry",
      "resize_src", "resize_w", "resize_h", "resize_quality", "resize_workers"],
     ""),
    ("阶段4　划分 train/test（4.1 划分 / 4.2 校验）",
     ["train_ratio", "seed"],
     "要划分哪些目录：见最上方「0. 数据目录」的 data_dirs（4.1 / 4.2 共用）"),
    ("阶段5　打包 zip（5.1 整理目录 / 打 zip / 对账）",
     ["pack_out", "pack_prefix", "pack_val_names", "pack_workers",
      "zip_enable", "zip_exe", "zip_level", "pack_clean", "pack_need_labels"],
     "打包哪些目录：见最上方「0. 数据目录」的 data_dirs"),
]


def save_changed(cfg, before):
    """只把 cfg 相对 before 的改动合并进 config.yaml；命令行临时传入的值不落盘。
    返回被写入的键列表（空列表=没有改动）。"""
    changed = {k: v for k, v in cfg.items() if v != before.get(k)}
    if not changed:
        return []
    base = copy.deepcopy(DISK_CFG) if DISK_CFG else copy.deepcopy(before)
    base.update(copy.deepcopy(changed))
    save_cfg(base)
    return list(changed)


def ordered_keys(cfg):
    """按 SECTIONS 分组顺序返回所有配置键（未归类的排最后）。show_cfg / edit_cfg 共用。"""
    out = []
    for sec in SECTIONS:
        for k in sec[1]:
            if k in cfg and k not in out:
                out.append(k)
    for k in cfg:
        if k not in out:
            out.append(k)
    return out


# ---------------------------------------------------------------- 配置读写

_PATHY_KEYS = {"data_dirs", "model_pt", "model_onnx", "resize_root", "resize_src",
               "pack_out", "classes_file", "yaml_out"}


def _rebuild_path_line(line):
    """把一行路径配置重新序列化成 JSON 风格（同时是合法 YAML），
    顺手去掉路径末尾多余的反斜杠、把裸反斜杠正确转义。"""
    m = re.match(r'^(\s*)([A-Za-z_]\w*)(\s*:\s*)(.*)$', line)
    if not m:
        return None
    indent, key, colon, rest = m.groups()
    cut = rest
    for sep in ("  #", "\t#"):
        i = cut.rfind(sep)
        if i > 0:
            cut = cut[:i]
    cut = cut.strip()
    if key == "data_dirs":
        inner = cut[1:] if cut.startswith("[") else cut
        inner = inner[:-1] if inner.endswith("]") else inner
        parts = re.findall(r'"([^"]*)"', inner) or inner.split(",")
        vals = []
        for p in parts:
            p = trim_path(p.strip().strip("'\" ").replace("\\\\", "\\"))
            if p:
                vals.append(p)
        val = json.dumps(vals, ensure_ascii=False)
    else:
        v = cut.replace('\\"', '"').strip('"').strip("'")
        val = json.dumps(trim_path(v), ensure_ascii=False)
    return f"{indent}{key}: {val}"


def repair_cfg_text(text):
    """尽量修好手改 config.yaml 最常见的两类坏法：
       ① 路径里反斜杠写错（单反斜杠 / 末尾多一个把收尾引号吃掉）
       ② 多行说明忘了打 #
    返回 (修好的文本, 改动说明列表)；没把握修就返回 (None, [])。"""
    out, notes = [], []
    for ln in text.splitlines():
        s = ln
        m = re.match(r'^(\s*)([A-Za-z_]\w*)\s*:', s)
        if m and m.group(2) in _PATHY_KEYS:
            new = _rebuild_path_line(s)
            if new and new != s:
                notes.append(f"第 {len(out) + 1} 行 {m.group(2)}：路径里的反斜杠")
                s = new
        elif (not m and s[:1] in (" ", "\t") and s.strip()
              and not s.lstrip().startswith(("#", "-"))):
            notes.append(f"第 {len(out) + 1} 行 说明行补上 #")
            s = "#" + s
        out.append(s)
    if not notes:
        return None, []
    return "\n".join(out) + "\n", notes


def _config_broken(text, e):
    """config.yaml 语法坏了：定位行号、备份、给出修法，然后退出。
    宁可停下来，也不用默认值静默覆盖掉用户的配置。"""
    lines = text.splitlines()
    mark = getattr(e, "problem_mark", None)
    ln = getattr(mark, "line", None)
    print("\n[错误] config.yaml 读不了：YAML 语法有错（通常是手改时漏了个符号）")
    if isinstance(ln, int) and 0 <= ln < len(lines):
        for i in (ln - 1, ln):
            if 0 <= i < len(lines):
                tag = "出问题" if i == ln else "上一行"
                print(f"        {tag} 第 {i + 1} 行：")
                print(f"          {lines[i][:120]}")
    msg = str(e).split("\n")[0].strip()
    if msg:
        print(f"        解析器说：{msg}")
    print("\n        常见三种：")
    print(r'          · 路径末尾多了反斜杠   "D:\data\x\"   改成   "D:\data\x"')
    print(r'          · 字符串少了一半引号   "D:\data     改成   "D:\data"')
    print("          · 多行说明忘了打 #    每行开头都要有 #")
    bak = CONFIG + ".bad"
    try:
        shutil.copyfile(CONFIG, bak)
        print(f"\n        原件已备份为 {os.path.basename(bak)}；改好 config.yaml 再跑即可")
    except OSError:
        pass
    print("        或者删掉 config.yaml，下次启动用默认配置重新生成")
    sys.exit(2)


def load_cfg():
    cfg = dict(DEFAULTS)
    try:
        import yaml
        loader = None
    except ImportError:
        yaml = None
        loader = "_mini"          # 没装 pyyaml 也能读本脚本自己写的 config.yaml

    if os.path.isfile(CONFIG):
        with open(CONFIG, "r", encoding="utf-8") as f:
            text = f.read()
        try:
            disk = yaml.safe_load(text) if yaml else _mini_load(text)
        except Exception as e:                 # 手改 YAML 出错时别再抛一大堆 traceback
            disk = None
            fixed, notes = repair_cfg_text(text)
            if fixed:
                try:
                    disk = yaml.safe_load(fixed) if yaml else _mini_load(fixed)
                except Exception:
                    disk = None
            if isinstance(disk, dict) and disk:
                print("[i] config.yaml 有语法问题，已自动修好：")
                for n in notes[:6]:
                    print(f"      · {n}")
                try:
                    shutil.copyfile(CONFIG, CONFIG + ".bad")
                except OSError:
                    pass
                with open(CONFIG, "w", encoding="utf-8", newline="\n") as f:
                    f.write(fixed)
                print(f"      原件备份为 {os.path.basename(CONFIG)}.bad，已按修好的内容继续")
            else:
                _config_broken(text, e)
        disk = disk or {}
        if not isinstance(disk, dict):
            print("[错误] config.yaml 顶层应该是「键: 值」的形式，现在不是，已忽略文件内容")
            disk = {}
        real = _strip_comments(disk)
        cfg.update(real)
        if set(real) != set(DEFAULTS):      # 配置项有增减 -> 补全回写
            print("[i] 配置项有变化，已自动补全并回写 config.yaml")
            save_cfg(cfg)
    elif os.path.isfile(CONFIG_JSON):        # 旧的 json 配置 -> 迁移为 yaml，原文件留 .bak
        with open(CONFIG_JSON, "r", encoding="utf-8") as f:
            disk = json.loads(strip_comments(f.read()))
        cfg.update(_strip_comments(disk))
        save_cfg(cfg)
        try:
            os.replace(CONFIG_JSON, CONFIG_JSON + ".bak")
            print("[i] 已将 config.json 迁移为 config.yaml，旧文件保存为 config.json.bak")
        except OSError:
            pass
    DISK_CFG.clear()
    DISK_CFG.update(copy.deepcopy(cfg))
    return cfg


def _cut_comment(v):
    """去掉行尾 # 注释（双引号内部的 # 不算）。"""
    in_str = esc = False
    for i, ch in enumerate(v):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str and ch == "#":
            return v[:i].rstrip()
    return v.strip()


def _mini_load(text):
    """极简 YAML 读取（仅支持 save_cfg 写出的 `key: <json 标量>` 形式），无 pyyaml 时兜底。"""
    data = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or ":" not in s:
            continue
        k, _, v = s.partition(":")
        k, v = k.strip(), _cut_comment(v.strip())
        if not v:
            data[k] = None
            continue
        try:
            data[k] = json.loads(v)
        except ValueError:
            data[k] = v.strip('"')
    return data


def strip_comments(text):
    """剥掉行尾 // 注释（字符串内部的 // 不受影响），返回合法 JSON 文本。"""
    out = []
    for line in text.splitlines():
        in_str = False
        esc = False
        cut = None
        for i, ch in enumerate(line):
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if not in_str and ch == "/" and i + 1 < len(line) and line[i + 1] == "/":
                cut = i
                break
        out.append(line if cut is None else line[:cut].rstrip())
    return "\n".join(out)


def _strip_comments(disk):
    """剔除注释类键（顶层 _说明 / 兼容旧版 xxx_说明），只留真实配置。"""
    return {k: v for k, v in disk.items()
            if not k.startswith("_") and not k.endswith("_说明")}


def save_cfg(cfg):
    """写 config.yaml：按执行步骤分块，每行行尾用 # 写该项说明（YAML 原生注释）。"""
    bar = "# " + "=" * 68
    lines = ["# 数据集预标流水线配置（YAML）",
             "# 按执行步骤分块，只改你要跑的那一块即可；# 后面是说明，不生效",
             "# 也可以用 pipeline.py 选 S 修改，或命令行参数临时覆盖",
             "# 注意：脚本保存配置时会整体重写本文件，手写的注释不保留",
             ""]
    used = set()
    for title, keys, note in SECTIONS:
        block = [k for k in keys if k in cfg]
        if not block:
            continue
        lines += [bar, f"# {title}", bar]
        if note:
            head, *more = note.split("\n")      # note 可能是多行，每一行都得带 #，否则 YAML 会当内容解析
            lines.append(f"#   → {head}")
            for extra in more:
                lines.append(f"#     {extra.strip()}" if extra.strip() else "#")
        for k in block:
            val = json.dumps(cfg[k], ensure_ascii=False)   # JSON 标量同时是合法 YAML 标量
            line = f"{k}: {val}"
            if k in DESC:
                line += f"  # {DESC[k]}"
            lines.append(line)
            used.add(k)
        lines.append("")
    rest = [k for k in cfg if k not in used]
    if rest:
        lines += [bar, "# 其他（新增但未归类的配置项）", bar]
        for k in rest:
            val = json.dumps(cfg[k], ensure_ascii=False)
            line = f"{k}: {val}"
            if k in DESC:
                line += f"  # {DESC[k]}"
            lines.append(line)
        lines.append("")
    text = "\n".join(lines) + "\n"
    try:                                   # 写盘前自检：宁可这次不写，也不产出读不回来的配置
        import yaml as _yaml
        _yaml.safe_load(text)
    except ImportError:
        pass
    except Exception as e:
        print("[错误] 这次生成的 config.yaml 不是合法 YAML，已放弃写盘（原文件保持不动）")
        print("       " + str(e).split("\n")[0])
        return
    with open(CONFIG, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    DISK_CFG.clear()
    DISK_CFG.update(copy.deepcopy(cfg))


# ---------------------------------------------------------------- 小工具

def abspath(p):
    return p if os.path.isabs(p) else os.path.join(HERE, p)


def need_file(p, label):
    """返回绝对路径；不存在则打印错误并返回 None。"""
    if not p:
        print(f"[错误] 未设置{label}")
        return None
    q = abspath(p)
    if not os.path.isfile(q):
        print(f"[错误] 找不到{label}: {p}")
        return None
    return q


def resolve_onnx(cfg):
    """取可用的 onnx：配置有效就用配置；失效则在 outdir 里按 pt 同名/唯一文件兜底。"""
    q = abspath(cfg["model_onnx"]) if cfg.get("model_onnx") else ""
    if q and os.path.isfile(q):
        return q
    out = abspath(cfg["outdir_onnx"])
    cands = ([f for f in sorted(os.listdir(out)) if f.lower().endswith(".onnx")]
             if os.path.isdir(out) else [])
    stem = os.path.splitext(os.path.basename(cfg.get("model_pt") or ""))[0]
    pick = None
    if stem:
        same = [f for f in cands if f.startswith(stem)]
        if len(same) == 1:
            pick = same[0]
        elif len(same) > 1:
            want = onnx_name(stem, cfg["imgsz"])
            pick = want if want in same else same[0]
    elif len(cands) == 1:
        pick = cands[0]
    if pick:
        cfg["model_onnx"] = os.path.join(cfg["outdir_onnx"], pick)
        save_cfg(cfg)
        print(f"[i] 配置里的 model_onnx 不可用，已自动改用: {cfg['model_onnx']}")
        return abspath(cfg["model_onnx"])
    print(f"[错误] 找不到 onnx 模型: {cfg['model_onnx']}（先跑 1.1 / 2.3 导出，或改配置）")
    if cands:
        print(f"  {out} 里有: {', '.join(cands)}")
    return None


def sizes_of(cfg):
    """导出尺寸列表：主尺寸 + 额外尺寸。"""
    return [int(cfg["imgsz"])] + [int(s) for s in (cfg.get("imgsz_extra") or [])]


def onnx_name(stem, sz):
    """与 export_xanylabeling.py 一致的命名：640 -> stem.onnx，其余 -> stem_1280.onnx。"""
    return f"{stem}.onnx" if int(sz) == 640 else f"{stem}_{int(sz)}.onnx"


def py(*args):
    """用当前解释器运行子命令，实时回显输出；返回是否成功。"""
    cmd = [sys.executable, *args]
    print("  > " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=HERE)
    if r.returncode != 0:
        print(f"[错误] 命令失败（code={r.returncode}）")
        return False
    return True


PATH_KEYS = {"model_pt", "model_onnx", "outdir_onnx", "yaml_out", "resize_root",
             "resize_src", "pack_out", "classes_file", "zip_exe"}


def trim_path(p):
    """去掉末尾的 \\ 或 /（粘贴资源管理器路径时常带一个），根目录不动。"""
    p = p.strip().strip('"').strip("'")
    while len(p) > 3 and p[-1] in "\\/":
        p = p[:-1]
    return p


def ask_val(label, cur, key=None):
    """交互输入一个值：回车=保持当前值；类型随当前值自动转换；输错不崩，重问。"""
    tip = f"（- = 清空）" if isinstance(cur, list) else ""
    while True:
        raw = input(f"  {label} [回车={cur}]{tip}: ").strip().strip('"')
        if not raw:
            return cur
        if raw == "-" and isinstance(cur, list):
            return []
        if isinstance(cur, bool):
            return raw.lower() in ("1", "y", "true", "是")
        if isinstance(cur, int):
            try:
                return int(float(raw))
            except ValueError:
                print("    [i] 需要数字，请重新输入（回车=保持不变）")
                continue
        if isinstance(cur, float):
            try:
                return float(raw)
            except ValueError:
                print("    [i] 需要数字，请重新输入（回车=保持不变）")
                continue
        if key in PATH_KEYS and raw != trim_path(raw):
            raw = trim_path(raw)
            print(f"    [i] 已去掉末尾的斜杠 -> {raw}")
        return raw


def ask_dirs(cur):
    raw = input(f"  数据目录（多个用英文逗号分隔，填父目录也行）"
                f"[回车={'; '.join(cur) if cur else '未设置'}]: ").strip().strip('"')
    if not raw:
        return cur
    out = []
    for d in raw.split(","):
        d = d.strip()
        if not d:
            continue
        if d != trim_path(d):
            d = trim_path(d)
            print(f"    [i] 已去掉末尾的斜杠 -> {d}")
        out.append(d)
    return out or cur


def ask_class_file(cfg, cur):
    """类别清单 txt：把附近找到的几份列出来，输编号选（不同场景用不同那份）。"""
    cands = scan_class_txt(cfg)
    n_show = min(len(cands), 10)
    print(f"  类别清单 txt（每行一个类名，行序=class id）[回车={cur or '自动匹配'}]")
    if cands:
        print("    附近找到这些（不同场景各一份，选对得上的）：")
        for i, (p, ls) in enumerate(cands[:n_show], 1):
            mark = ""
            if cur and os.path.normcase(abspath(cur)) == os.path.normcase(p):
                mark = "  ←当前"
            print(f"    [{i:2d}] {len(ls):3d} 类  {p}{mark}")
            print(f"         {', '.join(ls[:8])}{' ...' if len(ls) > 8 else ''}")
        print("    [ 0] 留空 -> 2.4 按标注标签自动挑一份")
    raw = input("  选编号 / 填路径 / 0=自动: ").strip().strip('"')
    if not raw:
        return cur
    if raw == "0":
        return ""
    if raw.isdigit() and 1 <= int(raw) <= n_show:
        return cands[int(raw) - 1][0]
    return raw


def has_images(d):
    try:
        return any(f.lower().endswith(IMG_EXTS) and os.path.isfile(os.path.join(d, f))
                   for f in os.listdir(d))
    except OSError:
        return False


def has_splits(d):
    """已划分过的数据集目录：里面已经有 train/ 或 test/valid。"""
    return any(os.path.isdir(os.path.join(d, n)) for n in ("train", "test", "valid", "val"))


def is_dataset(d):
    return has_images(d) or has_splits(d)


def expand_dirs(dirs, skip_train=False):
    """把「填父目录」变成「真正含 jpg（或已划分过）的目录」：目录内直接有图/有
    train-test 就用它，否则看它的一级子目录（跳过 train/test/valid/labels/images 等固定名）。"""
    out, seen, bad = [], set(), False
    for d in dirs:
        p = abspath(d)
        if not os.path.isdir(p):
            print(f"[错误] 目录不存在: {d}")
            bad = True
            continue
        if is_dataset(p):
            cand = [p]
        else:
            cand = []
            for n in sorted(os.listdir(p)):
                sub = os.path.join(p, n)
                if (os.path.isdir(sub) and not n.startswith(".")
                        and n.lower() not in ("train", "test", "valid", "val", "labels", "images")
                        and is_dataset(sub)):
                    cand.append(sub)
            if not cand:
                print(f"[跳过] {p} 内没有 jpg（一级子目录里也没有）")
                continue
            # 同名目录存在「拉伸后」版本（xxx_1920x1080）时，优先用拉伸后的，避免同一批图算两遍
            resized = {}
            for c in cand:
                m = re.search(r"_\d+x\d+$", os.path.basename(c))
                if m:
                    resized.setdefault(os.path.basename(c)[:m.start()], c)
            if resized:
                keep = []
                for c in cand:
                    b = os.path.basename(c)
                    if b in resized and resized[b] != c:
                        print(f"[替代] 原目录 {b} 已有拉伸版 {os.path.basename(resized[b])}，用它")
                        continue
                    keep.append(c)
                cand = keep
            print(f"[展开] {p} -> {len(cand)} 个子目录")
        for c in cand:
            if skip_train and has_splits(c):
                print(f"[跳过] {c} 已有 train/test，不再划分")
                continue
            if c not in seen:
                seen.add(c)
                out.append(c)
    return None if bad else out


# ---------------------------------------------------------------- 1 检测模型转成yalm

def t_export_v5(cfg):
    """1.1 YOLOv5 pt -> ONNX（可多尺寸）。"""
    pt = need_file(cfg["model_pt"], " pt 模型（阶段1）")
    if not pt:
        return False
    out = cfg["outdir_onnx"]
    os.makedirs(abspath(out), exist_ok=True)
    cmd = ["检测模型转成yalm\\export_xanylabeling.py", "--weights", pt,
           "--outdir", out, "--imgsz", *[str(s) for s in sizes_of(cfg)],
           "--opset", str(cfg["opset"]), "--exporter", cfg.get("exporter", "legacy")]
    if cfg.get("simplify", True):
        cmd.append("--simplify")
    if not py(*cmd):
        return False
    # 自动把 model_onnx 指向刚导出的主尺寸产物，后续 2.1/2.2 不用再手填
    stem = os.path.splitext(os.path.basename(pt))[0]
    first = onnx_name(stem, cfg["imgsz"])
    if os.path.isfile(os.path.join(abspath(out), first)):
        cfg["model_onnx"] = os.path.join(out, first)
        save_cfg(cfg)
        print(f"  [i] 已把 model_onnx 指向 {cfg['model_onnx']}")
    return True


def t_verify_onnx(cfg):
    """1.2 校验 ONNX 与 pt 权重的一致性（仅 YOLOv5）。"""
    pt = need_file(cfg["model_pt"], " pt 模型（阶段1）")
    if not pt:
        return False
    out = cfg["outdir_onnx"]
    if not os.path.isdir(abspath(out)):
        print(f"[错误] ONNX 目录不存在: {out}（先跑 1.1）")
        return False
    return py("检测模型转成yalm\\verify_onnx.py", "--ckpt", pt, "--out", out,
              "--imgsz", *[str(s) for s in sizes_of(cfg)])


def _yaml_candidates(cfg):
    """在 outdir 里找与模型同名的 yaml（1.3 验收用）。"""
    out = abspath(cfg["outdir_onnx"])
    stem = os.path.splitext(os.path.basename(cfg["model_pt"] or ""))[0]
    names = []
    for s in sizes_of(cfg):
        n = onnx_name(stem, s).rsplit(".", 1)[0] + ".yaml"
        if stem and os.path.isfile(os.path.join(out, n)):
            names.append(n)
    if not names and os.path.isdir(out):
        names = sorted(f for f in os.listdir(out) if f.lower().endswith(".yaml"))
    return names


def t_accept(cfg):
    """1.3 交付物验收：yaml 字段 + pt/onnx 双链推理比对。"""
    pt = need_file(cfg["model_pt"], " pt 模型（阶段1）")
    if not pt:
        return False
    out = cfg["outdir_onnx"]
    if not os.path.isdir(abspath(out)):
        print(f"[错误] ONNX 目录不存在: {out}（先跑 1.1）")
        return False
    yamls = _yaml_candidates(cfg)
    if not yamls:
        print(f"[错误] {out} 里没有 yaml（先跑 2.1 生成模型配置）")
        return False
    print(f"  验收 yaml: {', '.join(yamls)}")
    return py("检测模型转成yalm\\acceptance_test.py", "--weights", pt,
              "--outdir", out, "--yamls", *yamls)


# ---------------------------------------------------------------- 2 预标流程

def t_make_yaml(cfg):
    """2.1 生成 X-AnyLabeling 模型 yaml。"""
    onnx = resolve_onnx(cfg)
    if not onnx:
        return False
    cmd = ["预标流程\\make_model_yaml.py", "--onnx", onnx,
           "--conf", str(cfg["conf"]), "--iou", str(cfg["iou"])]
    if cfg.get("classes_file"):
        cmd += ["--classes", cfg["classes_file"]]
    if cfg.get("yaml_out"):
        cmd += ["--out", cfg["yaml_out"]]
    return py(*cmd)


def t_auto_label(cfg):
    """2.2 批量预标（YOLO txt，可同时出 json）。"""
    onnx = resolve_onnx(cfg)
    if not onnx:
        return False
    if not cfg["data_dirs"]:
        print("[错误] 未设置数据目录（data_dirs），请先在 S 配置里填")
        return False
    dirs = expand_dirs(cfg["data_dirs"])       # 允许直接填父目录
    if not dirs:
        return False
    cmd = ["预标流程\\auto_label.py", "--onnx", onnx, "--dirs", ",".join(dirs),
           "--conf", str(cfg["conf"]), "--iou", str(cfg["iou"])]
    if cfg["json_out"]:
        cmd.append("--json")
    if cfg["overwrite"]:
        cmd.append("--overwrite")
    return py(*cmd)


SPLIT_DIRS = ("train", "test", "valid", "val")


def collect_label_dirs(dirs_cfg):
    """收集要处理的目录：直接含 jpg 的目录，或已划分（含 train/test）的目录。"""
    out = []
    for d in dirs_cfg:
        p = abspath(d)
        if not os.path.isdir(p):
            print(f"[错误] 目录不存在: {d}")
            continue
        splittable = any(os.path.isdir(os.path.join(p, s)) for s in SPLIT_DIRS)
        if has_images(p) or splittable:
            out.append(p)
            continue
        subs = [os.path.join(p, n) for n in sorted(os.listdir(p))
                if os.path.isdir(os.path.join(p, n)) and not n.startswith(".")
                and (has_images(os.path.join(p, n))
                     or any(os.path.isdir(os.path.join(p, n, s)) for s in SPLIT_DIRS))]
        if subs:
            print(f"[展开] {p} -> {len(subs)} 个子目录")
            out.extend(subs)
    return out


def _subdirs_of_boxes(root):
    """一个数据集目录下的图片所在层：自身 或 train/test/valid/val。"""
    subs = [root] if has_images(root) else []
    for s in SPLIT_DIRS:
        q = os.path.join(root, s)
        if os.path.isdir(q):
            subs.append(q)
    return subs


CLASS_TXT_MAX = 300          # 类别清单最多这么多行，超过就当普通文本忽略


def _load_class_lines(p):
    """读一份候选类别清单 txt；不像「每行一个类名」就返回 []。"""
    try:
        with open(p, encoding="utf-8", errors="ignore") as f:
            raw = [ln.strip() for ln in f]
    except OSError:
        return []
    lines = [ln for ln in raw if ln and not ln.startswith("#")]
    if not lines or len(lines) > CLASS_TXT_MAX:
        return []
    for ln in lines:
        if "\t" in ln or len(ln) > 40:
            return []                       # 多列文本/说明，不是类名表
        t = ln.replace(",", " ").split()
        if len(t) >= 5 and t[0].replace(".", "", 1).isdigit():
            return []                       # YOLO 标签行（id cx cy w h）
    return lines


def scan_class_txt(cfg, roots=None):
    """找附近所有候选类别清单：工具目录 + 数据目录及其上级 + 标注目录。

    不同场景常各留一份（cabin_id.txt / door_id.txt ...），这里都收进来让用户挑。
    """
    dirs = []
    cf = (cfg.get("classes_file") or "").strip()
    if cf:
        dirs.append(os.path.dirname(abspath(cf)))
    dirs.append(HERE)
    mo = (cfg.get("model_onnx") or "").strip()      # 模型目录：一套模型配一份 <模型名>_id.txt
    if mo:
        dirs.append(os.path.dirname(abspath(mo)))
    for d in (cfg.get("data_dirs") or []):
        p = abspath(d)
        if p:
            dirs += [p, os.path.dirname(p)]
    for r in (roots or [])[:60]:
        dirs += [r, os.path.dirname(r)]
    seen_dirs, seen_files, out = set(), set(), []
    for d in dirs:
        d = os.path.normpath(d) if d else ""
        if not d or d in seen_dirs or not os.path.isdir(d):
            continue
        seen_dirs.add(d)
        try:
            names = sorted(os.listdir(d))
        except OSError:
            continue
        for n in names:
            if not n.lower().endswith(".txt"):
                continue
            p = os.path.normpath(os.path.join(d, n))
            if p in seen_files or not os.path.isfile(p):
                continue
            seen_files.add(p)
            lines = _load_class_lines(p)
            if lines:
                out.append((p, lines))
    return out


def _model_names(cfg):
    """当前模型目录里的配套类别表 <onnx名>_id.txt（2.1 生成 yaml 时一并产出）。"""
    mo = (cfg.get("model_onnx") or "").strip()
    if not mo:
        return None, []
    p = os.path.splitext(abspath(mo))[0] + "_id.txt"
    if os.path.isfile(p):
        return p, _load_class_lines(p)
    return None, []


def match_class_txt(cands, labels):
    """按「能覆盖多少标注标签」给候选排序：[(命中数, 缺的标签, 路径, 类名表)]"""
    want = {k for k in labels if k}
    scored = [(len(want) - len(want - set(ls)), want - set(ls), p, ls) for p, ls in cands]
    scored.sort(key=lambda x: (x[0], -len(x[3])), reverse=True)
    return scored


def _names_of(idx):
    return [n for n, _ in sorted(idx.items(), key=lambda x: x[1])]


def _resolve_names(cfg, labels, roots):
    """定类别顺序，返回 (idx, 来源, 候选, 缺的标签, 原因)；idx=None 表示没定下来。

    原因："" 成功；"spec"=指定的那份对不上；"conflict"=多份顺序不一致；"none"=没找到。
    优先级：label_names > classes_file > 自动匹配（覆盖面最大、类数最少）。
    自动匹配的好处：换场景只要把对应那份 class id txt 放在数据目录/工具目录里，
    脚本按标注标签自己认，不用每次改配置。
    """
    names = [str(x).strip() for x in (cfg.get("label_names") or []) if str(x).strip()]
    if names:
        return {n: i for i, n in enumerate(names)}, "配置 label_names", [], set(), ""
    want = {k for k in labels if k}
    cands = scan_class_txt(cfg, roots)
    cf = (cfg.get("classes_file") or "").strip()
    if cf:
        p = abspath(cf)
        if os.path.isfile(p):
            names = _load_class_lines(p) or []
            if names:
                miss = want - set(names)
                if not miss:
                    return {n: i for i, n in enumerate(names)}, os.path.basename(p), cands, set(), ""
                if CF_FROM_CLI:
                    return None, os.path.basename(p), cands, miss, "spec"
                # 配置里留着的是上个场景那份 -> 提示后改按标签自动挑，不打断流程
                print(f"[提示] 配置里的 {os.path.basename(p)}（{len(names)} 类）对不上这批标签，"
                      f"缺 {len(miss)} 个 -> {'、'.join(sorted(miss))}")
                print("       改为按标签自动挑；想固定用哪份就在 2.4 里选编号")
        else:
            print(f"[提示] classes_file 指向的 txt 不存在：{p}，改为自动匹配")
    scored = match_class_txt(cands, labels)
    full = [s for s in scored if want and not s[1]]
    if full:
        names, p = full[0][3], full[0][2]
        clash = [s for s in full[1:]
                 if s[3] != names and s[3][:len(names)] != names]   # 顺序不同/中间插了别的类
        if clash:
            return None, "", cands, set(), "conflict"
        mp, mnames = _model_names(cfg)          # 当前模型自带的配套类别表
        if mp and [str(x) for x in mnames] != [str(x) for x in names]:
            print(f"[提示] 自动选中的是 {os.path.basename(p)}，"
                  f"但当前模型的配套类别表是 {os.path.basename(mp)}：")
            print("       模型：" + "，".join(f"{i}={n}" for i, n in enumerate(mnames[:8]))
                  + (" ..." if len(mnames) > 8 else ""))
            print("       选中：" + "，".join(f"{i}={n}" for i, n in enumerate(names[:8]))
                  + (" ..." if len(names) > 8 else ""))
            print("       这批标注如果是为该模型做的，就该用模型这份：")
            print(f'       python pipeline.py --step 2.4 --classes-file "{mp}"')
        return ({n: i for i, n in enumerate(names)},
                os.path.basename(p) + "（自动匹配）", cands, set(), "")
    return None, "", cands, want, "none"


def _shape_to_line(sp, idx, W, H):
    """单个 shape -> YOLO 行（矩形/多边形取外接框）；不支持的类型返回 None。"""
    label = str(sp.get("label") or "").strip()
    if label not in idx:
        return None, label
    pts = sp.get("points") or []
    xs = [float(p[0]) for p in pts if len(p) >= 2]
    ys = [float(p[1]) for p in pts if len(p) >= 2]
    if not xs or not ys or W <= 0 or H <= 0:
        return None, label
    x1, x2 = max(0.0, min(xs)), min(float(W), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(H), max(ys))
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        return None, label
    cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
    return f"{idx[label]} {cx:.6f} {cy:.6f} {w / W:.6f} {h / H:.6f}", label


def t_json2txt(cfg):
    """2.4 X-AnyLabeling json -> YOLO txt（矩形/多边形取外接框，写同名 txt）。"""
    import json as _json
    if not cfg["data_dirs"]:
        print("[错误] 未设置数据目录（data_dirs）")
        return False
    names, src = [], ""
    roots = collect_label_dirs(cfg["data_dirs"])
    if not roots:
        print("[提示] 没有可处理的目录")
        return False

    # ---- 第一遍：收集 json + 统计类别
    jobs, labels, bad = [], defaultdict(int), []
    for root in roots:
        for sub in _subdirs_of_boxes(root):
            for f in sorted(os.listdir(sub)):
                if not f.lower().endswith(".json"):
                    continue
                p = os.path.join(sub, f)
                try:
                    with open(p, encoding="utf-8") as fp:
                        rec = _json.load(fp)
                except Exception as e:
                    bad.append((p, repr(e)[:80]))
                    continue
                for sp in rec.get("shapes") or []:
                    labels[str(sp.get("label") or "").strip()] += 1
                jobs.append((sub, f, rec))
    if not jobs:
        print("[提示] 没有找到 json（X-AnyLabeling 标注文件）")
        return False
    print(f"[扫描] json {len(jobs)} 个，标注标签："
          + "，".join(f"{k or '(空)'}×{v}" for k, v in sorted(labels.items(), key=lambda x: -x[1])))

    # ---- 类别对齐（附近可能有好几份 class id txt，按这批数据的标签自动认一份）
    idx, src, cands, miss, why = _resolve_names(cfg, labels, roots)
    if idx is None:
        total = len([k for k in labels if k])
        if why == "spec":
            print(f"[错误] 指定的这份对不上这批标签（{src}）：缺 {len(miss)} 个 -> "
                  + "、".join(sorted(miss)))
        elif why == "conflict":
            print("[错误] 有好几份都能覆盖这批标签，但类名顺序不一样（id 会错位）：")
        elif miss:
            print(f"[错误] 有 {len(miss)} 个标注标签没在任何类别清单里找到："
                  + "、".join(sorted(miss)))
        else:
            print("[错误] 没找到可用的类别清单 txt")
        if cands:
            print("\n        附近找到的类别清单（按与这批标签的吻合度排）：")
            for i, (hit, m, p, ls) in enumerate(match_class_txt(cands, labels)[:10], 1):
                tag = "全覆盖" if not m else f"命中 {hit}/{total}"
                print(f"        [{i:2d}] {tag:8s} {len(ls):3d} 类  {p}")
                print(f"             {', '.join(ls[:10])}{' ...' if len(ls) > 10 else ''}")
        print("\n        两种做法：")
        print('        1) 交互跑 2.4，在「类别清单 txt」那步直接选编号（推荐）')
        print('        2) 命令行指定那份：python pipeline.py --step 2.4 --classes-file "<路径>"')
        print("        顺带确认这份 txt 的类名顺序与导出/训练时一致（顺序即 class id）")
        return False
    names = _names_of(idx)
    print(f"[类别] {src}：" + "，".join(f"{n}={i}" for i, n in enumerate(names)))

    # ---- 第二遍：写 txt
    overwrite = bool(cfg.get("overwrite"))
    written = skipped = empty = boxed = 0
    for sub, jf, rec in jobs:
        stem = os.path.splitext(jf)[0]
        out = os.path.join(sub, stem + ".txt")
        if os.path.isfile(out) and not overwrite:
            skipped += 1
            continue
        W = rec.get("imageWidth") or 0
        H = rec.get("imageHeight") or 0
        if not W or not H:
            print(f"[跳过] {jf} 缺 imageWidth/imageHeight（无法归一化）")
            skipped += 1
            continue
        lines = []
        for sp in rec.get("shapes") or []:
            line, lb = _shape_to_line(sp, idx, W, H)
            if line:
                lines.append(line)
            elif lb and lb not in idx:
                print(f"[跳过框] {jf}: 类别 {lb} 不在表里")
        with open(out, "w", encoding="utf-8") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))
        written += 1
        boxed += len(lines)
        if not lines:
            empty += 1

    print(f"\n[完成] 写出 txt {written} 个（框 {boxed} 个，其中空标注 {empty} 个），"
          f"跳过 {skipped} 个，坏 json {len(bad)} 个")
    for p, e in bad[:5]:
        print("  坏 json:", p, e)
    return True


def t_export_v8(cfg):
    """2.3 YOLOv8 pt -> ONNX（另一项目用，和 1.1 的 v5 导出器不通用）。"""
    pt = need_file(cfg["model_pt"], " YOLOv8 pt 模型")
    if not pt:
        return False
    out = cfg["outdir_onnx"]
    os.makedirs(abspath(out), exist_ok=True)
    if not py("预标流程\\export_yolov8_onnx.py", "--pt", pt, "--imgsz", str(cfg["imgsz"]),
              "--opset", str(cfg["opset"]), "--out", out):
        return False
    stem = os.path.splitext(os.path.basename(pt))[0]
    cfg["model_onnx"] = os.path.join(out, f"{stem}.onnx")
    save_cfg(cfg)
    print(f"  [i] 已把 model_onnx 指向 {cfg['model_onnx']}")
    return True


# ---------------------------------------------------------------- 3 图片变换

def _resize_args(cfg):
    return ["--w", str(cfg["resize_w"]), "--h", str(cfg["resize_h"]),
            "--quality", str(cfg["resize_quality"]),
            "--workers", str(cfg["resize_workers"])]


def t_resize_batch(cfg):
    """3.1 批量拉伸：默认只给一个父目录，自动扫描出需要拉的子目录；也可按清单跑。"""
    root_raw = (cfg.get("resize_root") or "").strip()
    depth = int(cfg.get("resize_depth") or 1)
    lst = (cfg.get("resize_list") or "").strip()
    use_list = bool(lst) and not cfg.get("resize_auto", True)
    if not root_raw:
        print("[错误] 未设置扫描目录（resize_root）")
        print("       填法是「视频抽帧目录的上一级」，例如 D:\\数据\\本批；")
        print("       改 config.yaml，或菜单 S 改 resize_root，或临时 --resize-root \"你的目录\"")
        return False
    root = abspath(root_raw)
    args = ["--root", root, "--depth", str(depth), *_resize_args(cfg)]
    if cfg.get("resize_dry"):
        args.append("--dry-run")
        print("  [演练模式] 只扫描列出待拉伸目录，不动文件")
    if use_list:
        p = abspath(lst)
        if not os.path.isfile(p):
            print(f"[错误] 清单文件不存在: {lst}")
            print("       想省掉清单就把 resize_auto 设回 True（直接扫描目录）")
            return False
        print(f"  按清单拉伸：{p}（基准目录 {root}）")
        return py("图片变换脚本（19201080）\\resize_batch.py", p, *args)
    if not os.path.isdir(root):
        print(f"[错误] 目录不存在: {root}")
        return False
    print(f"  自动扫描：{root}（深度 {depth}，目标 {cfg['resize_w']}x{cfg['resize_h']}）")
    return py("图片变换脚本（19201080）\\resize_batch.py", *args)


def t_resize_one(cfg):
    """3.2 单目录拉伸：输出到 <src>_WxH，源目录不动。"""
    src = (cfg.get("resize_src") or "").strip()
    if not src:
        try:
            src = input("  源目录（含 jpg，直接回车放弃）: ").strip().strip('"')
        except EOFError:
            src = ""
    if not src:
        print("[已取消] 没有输入源目录")
        return False
    p = abspath(src)
    if not os.path.isdir(p):
        print(f"[错误] 目录不存在: {src}")
        return False
    dst = p.rstrip("\\/") + f"_{cfg['resize_w']}x{cfg['resize_h']}"
    print(f"  {p}  ->  {dst}")
    return py("图片变换脚本（19201080）\\resize_strict.py", p, dst, *_resize_args(cfg))


# ---------------------------------------------------------------- 4 分类脚本

def scan_groups(root):
    """按同名文件组收集（有 jpg 的组才算样本组）。"""
    groups = defaultdict(dict)
    for name in os.listdir(root):
        p = os.path.join(root, name)
        if os.path.isfile(p):
            stem, ext = os.path.splitext(name)
            if ext.lower() in EXTS:
                groups[stem][ext.lower()] = name
    stems = sorted(s for s, v in groups.items() if ".jpg" in v)
    return {s: groups[s] for s in stems}, stems


def t_split(cfg):
    """4.1 划分 train/test：先算好全部目录的划分方案并打印总表，
    再一次性确认执行（--yes 或输 a 全局执行，不用逐目录敲 y）。"""
    global SPLIT_ALL
    import random
    if not cfg["data_dirs"]:
        print("[错误] 未设置数据目录（data_dirs）")
        return False
    dirs = expand_dirs(cfg["data_dirs"], skip_train=True)
    if dirs is None:
        return False
    if not dirs:
        print("[提示] 没有可划分的目录（都已是 train/test 结构，或目录里没有 jpg）")
        return True

    # ---- 阶段1：算出每个目录的划分方案
    plans = []
    for root in dirs:
        groups, stems = scan_groups(root)
        if not stems:
            print(f"[跳过] {os.path.basename(root)} 无 jpg 文件")
            continue
        random.seed(cfg["seed"])
        shuffled = stems[:]
        random.shuffle(shuffled)
        n = int(round(len(shuffled) * cfg["train_ratio"]))
        plans.append((root, groups, sorted(shuffled[:n]), sorted(shuffled[n:])))
    if not plans:
        print("[提示] 没有可划分的目录")
        return True

    # ---- 阶段2：打印总表
    hdr = (_pad("目录", 54) + _pad("组数", 7, True) + _pad("train", 7, True)
           + _pad("test", 7, True) + _pad("train占比", 10, True))
    print(f"\n本次划分 {len(plans)} 个目录（seed {cfg['seed']}，比例 {cfg['train_ratio']}）：")
    print(hdr)
    print("-" * _dwidth(hdr))
    for root, groups, train_g, test_g in plans:
        total = len(train_g) + len(test_g)
        print(_pad(os.path.basename(root), 54) + _pad(total, 7, True)
              + _pad(len(train_g), 7, True) + _pad(len(test_g), 7, True)
              + _pad(f"{len(train_g) / total:.4f}" if total else "-", 10, True))
    print("-" * _dwidth(hdr))
    t_all = sum(len(p[2]) + len(p[3]) for p in plans)
    print(_pad("合计", 54) + _pad(t_all, 7, True)
          + _pad(sum(len(p[2]) for p in plans), 7, True)
          + _pad(sum(len(p[3]) for p in plans), 7, True)
          + _pad("", 10, True))

    if not SPLIT_CONFIRM:
        print("\n[演练] 未移动任何文件（加 --apply 才执行）。")
        return True

    # ---- 阶段3：确认方式
    if not SPLIT_ALL:
        print("\n执行方式： [a] 全部执行（推荐，不再逐目录问）   [y] 逐个目录确认   [回车] 只演练不动")
        ans = input("请选择: ").strip().lower()
        if ans == "a":
            SPLIT_ALL = True
        elif ans != "y":
            print("[演练] 未移动任何文件。")
            return True

    # ---- 阶段4：执行
    ok_n = skip_n = 0
    for i, (root, groups, train_g, test_g) in enumerate(plans, 1):
        name = os.path.basename(root)
        if not SPLIT_ALL:
            ans = input(f"  [{i}/{len(plans)}] {name}（{len(train_g)}+{len(test_g)} 组）"
                        f" 确认移动? (y=执行 / a=后面全部执行 / 其他=跳过): ").strip().lower()
            if ans == "a":
                SPLIT_ALL = True
            elif ans != "y":
                print("      [跳过]")
                skip_n += 1
                continue
        t_dir, e_dir = os.path.join(root, "train"), os.path.join(root, "test")
        os.makedirs(t_dir, exist_ok=True)
        os.makedirs(e_dir, exist_ok=True)
        moved = 0
        for split, subset in (("train", train_g), ("test", test_g)):
            out = t_dir if split == "train" else e_dir
            for stem in subset:
                for fname in groups[stem].values():
                    shutil.move(os.path.join(root, fname), os.path.join(out, fname))
                    moved += 1
        print(f"  [{i}/{len(plans)}] {name}: 已移动 {moved} 个文件 -> train/ test/")
        ok_n += 1

    print(f"\n[完成] 已划分 {ok_n} 个目录" + (f"，跳过 {skip_n} 个" if skip_n else ""))
    return True


def _dwidth(s):
    """显示宽度：中日韩全角字符按 2 计，用于对齐中文表格。"""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in str(s))


def _pad(s, n, right=False):
    s = str(s)
    gap = max(0, n - _dwidth(s))
    return (" " * gap + s) if right else (s + " " * gap)


def _stems_and_counts(d):
    c, g = defaultdict(int), defaultdict(set)
    for n in os.listdir(d):
        if os.path.isfile(os.path.join(d, n)):
            s, e = os.path.splitext(n)
            c[e.lower()] += 1
            g[s].add(e.lower())
    return g, c


def t_verify_split(cfg):
    """4.2 校验划分结果：组数/比例/主名交集/组内完整性/根目录残留。"""
    if not cfg["data_dirs"]:
        print("[错误] 未设置数据目录（data_dirs）")
        return False
    dirs = expand_dirs(cfg["data_dirs"])
    if not dirs:
        return False
    rows, errs = [], []
    for root in dirs:
        tr = os.path.join(root, "train")
        te = ""
        for name in ("test", "valid", "val"):
            if os.path.isdir(os.path.join(root, name)):
                te = os.path.join(root, name)
                break
        if not (os.path.isdir(tr) and te):
            print(f"[跳过] {os.path.basename(root)} 没有 train/ + test(valid)，未划分过")
            continue
        gtr, ctr = _stems_and_counts(tr)
        gte, cte = _stems_and_counts(te)
        inter = set(gtr) & set(gte)
        leftovers = [n for n in os.listdir(root)
                     if os.path.isfile(os.path.join(root, n)) and n != "class_id.txt"]
        total = len(gtr) + len(gte)
        ratio = len(gtr) / total if total else 0
        rows.append((os.path.basename(root), len(gtr), len(gte), total, ratio,
                     sum(ctr.values()), sum(cte.values()), len(inter), len(leftovers)))
        if inter:
            errs.append(f"{os.path.basename(root)}: train/test 主名交集 {len(inter)} 个")
        if leftovers:
            errs.append(f"{os.path.basename(root)}: 根目录残留 {len(leftovers)} 个文件")
        for tag, g in (("train", gtr), ("test", gte)):
            bad = [s for s, e in g.items() if ".jpg" not in e or len(e) < 2]
            if bad:
                errs.append(f"{os.path.basename(root)}/{tag}: 异常组 {len(bad)} 个 (如 {bad[:2]})")

    if not rows:
        print("[结果] 没有任何已划分的目录")
        return True

    def fmt(r):
        cells = [_pad(r[0], 50), _pad(r[1], 8, True), _pad(r[2], 7, True),
                 _pad(r[3], 7, True), _pad(f"{r[4]:.4f}", 9, True),
                 _pad(r[5], 10, True), _pad(r[6], 9, True),
                 _pad(r[7], 5, True), _pad(r[8], 5, True)]
        return " " + " ".join(cells)

    hdr = " " + " ".join([_pad("文件夹", 50), _pad("train组", 8, True), _pad("test组", 7, True),
                          _pad("总组", 7, True), _pad("train占比", 9, True),
                          _pad("train文件", 10, True), _pad("test文件", 9, True),
                          _pad("交集", 5, True), _pad("残留", 5, True)])
    line = "-" * _dwidth(hdr)
    print("\n" + hdr)
    print(line)
    for r in rows:
        print(fmt(r))
    print(line)
    t_sum = sum(r[3] for r in rows)
    tr_sum = sum(r[1] for r in rows)
    print(fmt((f"合计 {len(rows)} 个目录", tr_sum, sum(r[2] for r in rows), t_sum,
               (tr_sum / t_sum if t_sum else 0), sum(r[5] for r in rows),
               sum(r[6] for r in rows), sum(r[7] for r in rows), sum(r[8] for r in rows))))
    print()
    print("校验异常:" if errs else "校验通过：无交集、无残留、组内均含 jpg。")
    for e in errs:
        print("  -", e)

    import csv
    out_csv = os.path.join(HERE, "split_summary.csv")
    with open(out_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["文件夹", "train组数", "test组数", "总组数", "train占比",
                    "train文件数", "test文件数", "主名交集", "根目录残留"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.4f}", r[5], r[6], r[7], r[8]])
    print(f"\n清单已写入: {out_csv}")
    return True


# ---------------------------------------------------------------- 5 打包

def t_pack(cfg):
    """5.1 整理成 YOLO 目录（images/labels × train/val）+ 7z + jpg/txt 对账。"""
    if not cfg["data_dirs"]:
        print("[错误] 未设置数据目录（data_dirs）")
        return False
    zip_exe = cfg["zip_exe"]
    zip_on = bool(cfg.get("zip_enable", True))
    have_zip = zip_on and os.path.isfile(zip_exe)
    if zip_on and not have_zip:
        print(f"[警告] 找不到 7z（{zip_exe}），只整理目录不打 zip；"
              f"可在配置里改 zip_exe 或关掉 zip_enable")
    dirs = expand_dirs(cfg["data_dirs"])
    if not dirs:
        return False

    total = {"jpg": 0, "txt": 0}
    bad_dirs = []
    for root in dirs:
        tr = os.path.join(root, "train")
        if not os.path.isdir(tr):
            print(f"[跳过] {root} 没有 train（先跑 4.1 划分）")
            continue
        te = ""
        for name in cfg.get("pack_val_names", ["test", "valid"]):
            if os.path.isdir(os.path.join(root, name)):
                te = os.path.join(root, name)
                break
        if not te:
            print(f"[警告] {os.path.basename(root)} 没找到 val 源目录"
                  f"（{cfg.get('pack_val_names')}），只有 train 会进包")
        stamp = time.strftime("%Y%m%d-%H%M%S")
        name_prefix = cfg.get("pack_prefix", "dataset-")
        target = (os.path.join(cfg["pack_out"], f"{name_prefix}{stamp}") if cfg["pack_out"]
                  else os.path.join(root, f"{name_prefix}{stamp}"))
        for sub in ("images\\train", "images\\val", "labels\\train", "labels\\val"):
            os.makedirs(os.path.join(target, sub.replace("\\", os.sep)), exist_ok=True)

        jobs = []
        for src, split in ((tr, "train"), (te, "val")):
            if not src or not os.path.isdir(src):
                continue
            for name in os.listdir(src):
                p = os.path.join(src, name)
                if not os.path.isfile(p):
                    continue
                low = name.lower()
                if low.endswith(".jpg"):
                    jobs.append((p, os.path.join(target, "images", split, name)))
                elif low.endswith(".txt"):
                    jobs.append((p, os.path.join(target, "labels", split, name)))

        with ThreadPoolExecutor(max_workers=int(cfg.get("pack_workers", 16))) as ex:
            list(ex.map(lambda j: shutil.copy2(j[0], j[1]), jobs))

        need_labels = bool(cfg.get("pack_need_labels", True))
        miss = 0
        for split in ("train", "val"):
            imgs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(target, "images", split))}
            labs = {os.path.splitext(f)[0] for f in os.listdir(os.path.join(target, "labels", split))}
            if not labs and not need_labels:      # 只出图片包：labels 空是预期，不算异常
                continue
            miss += len(imgs - labs) + len(labs - imgs)
        n_jpg = sum(len(files) for _, _, files in os.walk(os.path.join(target, "images")))
        n_txt = sum(len(files) for _, _, files in os.walk(os.path.join(target, "labels")))
        total["jpg"] += n_jpg
        total["txt"] += n_txt
        print(f"\n[{os.path.basename(root)}] -> {target}")
        print(f"    jpg {n_jpg}  txt {n_txt}  一一对应{'OK' if miss == 0 else f'异常（差 {miss}）'}")
        if n_jpg and n_txt == 0:
            if need_labels:
                bad_dirs.append(os.path.basename(root))
                print("    [注意] labels 是空的：这个目录只有 jpg（和 json），没有 txt")
                print("           json 是 X-AnyLabeling 的工程文件，不进 yolo 包（打包只复制 jpg + txt），")
                print("           先按你的习惯在标注工具里导出 YOLO txt，再回来打包。")
                print("           导出时注意：txt 要和 jpg 同名、且和 jpg 在同一个目录（或都落在 train/ test/ 里），")
                print("           导出到单独的 labels\\ 目录的话，打包找不到，需要先拷回图片旁边。")
                print('           没界面/要批量补转 → python pipeline.py --step 2.4 --labels "类1,类2"')
                print("           本批只要图片包 → python pipeline.py --step 5.1 --allow-empty-labels")
            else:
                print("    [跳过检查] pack_need_labels=false：本批只出图片包，labels 允许为空")
        elif miss:
            bad_dirs.append(os.path.basename(root))

        if have_zip:
            zn = target + ".zip"
            if os.path.isfile(zn):
                os.remove(zn)
            r = subprocess.run([zip_exe, "a", "-tzip", f"-mx{cfg['zip_level']}", "-mmt=on",
                                "-bso0", "-bsp0", zn, os.path.basename(target) + "\\*"],
                               cwd=os.path.dirname(target))
            size = os.path.getsize(zn) / 1048576 if os.path.isfile(zn) else 0
            print(f"    zip: {zn}  {size:.1f} MB  (code={r.returncode})")
            if cfg.get("pack_clean") and r.returncode == 0 and os.path.isfile(zn):
                shutil.rmtree(target)
                print("    已清理中间目录（只留 zip）")
        elif cfg.get("pack_clean"):
            print("    [提示] zip_enable=False 时无 zip 产物，跳过清理目录（否则成果会丢）")
    print(f"\n===== 打包完成：共 jpg {total['jpg']} / txt {total['txt']} =====")
    if bad_dirs:
        print(f"[警告] {len(bad_dirs)} 个目录标签对不上（jpg/txt 不匹配或 labels 为空），"
              f"这些包不能直接用于训练；若本批只要图片包，重跑时加 --allow-empty-labels：")
        for n in bad_dirs[:10]:
            print("   ", n)
        if len(bad_dirs) > 10:
            print(f"    ...共 {len(bad_dirs)} 个")
        return False
    return True


# ---------------------------------------------------------------- 任务表

TASKS = {
    # ---- 1 检测模型转成yalm ----
    "1.1": {"name": "导出 ONNX（YOLOv5 pt -> onnx）", "fn": t_export_v5},
    "1.2": {"name": "校验 ONNX 与 pt 一致性", "fn": t_verify_onnx},
    "1.3": {"name": "交付物验收（yaml + 双链比对）", "fn": t_accept},
    # ---- 2 预标流程 ----
    "2.1": {"name": "生成 X-AnyLabeling 模型 yaml", "fn": t_make_yaml},
    "2.2": {"name": "批量预标（YOLO txt / +json）", "fn": t_auto_label},
    "2.3": {"name": "导出 ONNX（YOLOv8 pt -> onnx）", "fn": t_export_v8},
    "2.4": {"name": "json 转 YOLO txt（备选，常规用标注工具导出）", "fn": t_json2txt},
    # ---- 3 图片变换 ----
    "3.1": {"name": "扫描目录批量拉伸（自动挑非目标尺寸）", "fn": t_resize_batch},
    "3.2": {"name": "单目录拉伸", "fn": t_resize_one},
    # ---- 4 分类脚本 ----
    "4.1": {"name": "划分 train/test（先演练）", "fn": t_split},
    "4.2": {"name": "校验划分结果", "fn": t_verify_split},
    # ---- 5 打包 ----
    "5.1": {"name": "整理 YOLO 目录 + zip + 对账", "fn": t_pack},
}

GROUPS = [
    ("1", "检测模型转成yalm", ["1.1", "1.2", "1.3"]),
    ("2", "预标流程", ["2.1", "2.2", "2.3", "2.4"]),
    ("3", "图片变换（1920x1080）", ["3.1", "3.2"]),
    ("4", "分类脚本", ["4.1", "4.2"]),
    ("5", "打包", ["5.1"]),
]
# 组内「整组执行」时跑的项（跳过需要额外条件/另一个项目的功能）
GROUP_RUN = {
    "1": ["1.1", "1.2", "1.3"],
    "2": ["2.1", "2.2"],
    "3": ["3.1"],
    "4": ["4.1", "4.2"],
    "5": ["5.1"],
}
FLOW_ALL = ["1.1", "2.1", "2.2", "4.1", "5.1"]

LEGACY = {"export": "1.1", "yaml": "2.1", "label": "2.2", "v8": "2.3",
          "resize": "3.1", "split": "4.1", "verify": "4.2", "pack": "5.1"}

# 每个细分功能执行前要问的参数（回车沿用配置）
ASK = {
    "1.1": [("model_pt", "YOLOv5 pt 模型路径"), ("outdir_onnx", "ONNX 输出目录"),
            ("imgsz", "导出尺寸"), ("imgsz_extra", "额外尺寸（逗号分隔）"),
            ("simplify", "onnx 图优化"), ("exporter", "导出器 legacy/dynamo")],
    "1.2": [("model_pt", "YOLOv5 pt 模型路径"), ("outdir_onnx", "ONNX 所在目录")],
    "1.3": [("model_pt", "YOLOv5 pt 模型路径"), ("outdir_onnx", "ONNX 所在目录")],
    "2.1": [("model_onnx", "onnx 模型路径"), ("conf", "置信度阈值"),
            ("iou", "NMS IoU"), ("classes_file", "类别清单 txt（空=自动）"),
            ("yaml_out", "yaml 输出目录（空=onnx 同目录）")],
    "2.2": [("model_onnx", "onnx 模型路径"), ("data_dirs", "数据目录"),
            ("conf", "置信度阈值"), ("json_out", "同时输出 json"),
            ("overwrite", "覆盖已有 txt（断点续跑=False）")],
    "2.3": [("model_pt", "YOLOv8 pt 模型路径"), ("outdir_onnx", "ONNX 输出目录"),
            ("imgsz", "导出尺寸")],
    "2.4": [("data_dirs", "数据目录"),
            ("classes_file", "类别清单 txt（列附近几份让你选编号；0/留空=按标签自动挑）"),
            ("label_names", "手填类别顺序（优先于上面的 txt，一般不用填）"),
            ("overwrite", "覆盖已有 txt")],
    "3.1": [("resize_root", "扫描目录（视频抽帧所在父目录）"),
            ("resize_auto", "自动扫描 True / 按清单 False"),
            ("resize_list", "清单文件（auto=False 才用，可留空）"),
            ("resize_depth", "扫描层数"), ("resize_dry", "只扫描不执行"),
            ("resize_w", "目标宽"), ("resize_h", "目标高"),
            ("resize_quality", "jpg 质量"), ("resize_workers", "并发线程")],
    "3.2": [("resize_src", "源目录"), ("resize_w", "目标宽"), ("resize_h", "目标高"),
            ("resize_quality", "jpg 质量"), ("resize_workers", "并发线程")],
    "4.1": [("data_dirs", "数据目录"), ("train_ratio", "训练集比例"), ("seed", "随机种子")],
    "4.2": [("data_dirs", "数据目录")],
    "5.1": [("data_dirs", "数据目录"), ("pack_out", "打包输出目录（空=数据目录旁边）"),
            ("pack_prefix", "目录/zip 前缀"), ("zip_enable", "是否打 zip"),
            ("zip_level", "zip 等级 0=仅存储"), ("pack_clean", "打完删中间目录")],
}


def ask_task(cfg, tid):
    """执行某个细分功能前，只问它自己用到的参数。"""
    keys = ASK.get(tid) or []
    if not keys:
        return cfg
    print(f"  -- [{tid}] 参数（回车=沿用配置，- = 清空列表）--")
    before = dict(cfg)          # 用来区分：这次有没有真的改配置
    for key, label in keys:
        if key == "resize_list" and cfg.get("resize_auto", True):
            print("  [i] 自动扫描模式，跳过清单（想按清单跑就把上一项设成 False）")
            continue
        cur = cfg.get(key)
        if key == "data_dirs":
            cfg[key] = ask_dirs(cur)
        elif key == "classes_file":
            cfg[key] = ask_class_file(cfg, cur)
        elif isinstance(cur, list):
            raw = input(f"  {label}（逗号分隔）[回车={cur}]（- = 清空）: ").strip().strip('"')
            if raw == "-":
                cfg[key] = []
            elif raw:
                items = [x.strip() for x in raw.split(",") if x.strip()]
                cfg[key] = [int(float(x)) for x in items] if key == "imgsz_extra" else items
        else:
            cfg[key] = ask_val(label, cur, key)
    saved = save_changed(cfg, before)
    if saved:
        print(f"  [i] 已存入 config.yaml：{', '.join(saved)}"
              f"（命令行临时传入的其他值不写回）")
    return cfg


def run_tasks(cfg, ids, prompt=False):
    """按顺序跑一组功能；任一失败即停。返回是否全部成功。"""
    for tid in ids:
        t = TASKS[tid]
        print(f"\n>>> [{tid}] {t['name']}")
        if prompt:
            cfg = ask_task(cfg, tid)
        ok = t["fn"](cfg)
        print(f"<<< [{tid}] {'完成' if ok else '失败/中止'}")
        if not ok:
            return False
    return True


# ---------------------------------------------------------------- 交互

def show_cfg(cfg):
    print("\n----- 当前配置（config.yaml，按执行步骤分组）-----")
    order = ordered_keys(cfg)
    idx = {k: i for i, k in enumerate(order, 1)}
    listed = {k for sec in SECTIONS for k in sec[1]}

    def dump(block):
        for k in block:
            print(f"  [{idx[k]:2d}] {k:16s} = {cfg[k]}")
            d = DESC.get(k)
            if d:
                print(f"       {'':16s}   {d}")

    for title, keys, note in SECTIONS:
        block = [k for k in keys if k in cfg]
        if not block:
            continue
        print(f"\n  ── {title} ──")
        if note:
            first, *more = note.split("\n")
            print(f"     ({first})")
            if "data_dirs" not in block:
                print(f"     当前 data_dirs = {cfg.get('data_dirs')}")
            for line in more:
                if line.strip():
                    print(f"     {line.strip()}")
        dump(block)
    rest = [k for k in order if k not in listed]
    if rest:
        print("\n  ── 其他（未归类）──")
        dump(rest)
    print("\n" + "-" * 62)


def edit_cfg(cfg):
    show_cfg(cfg)
    before = copy.deepcopy(cfg)
    keys = ordered_keys(cfg)
    v = input("  要改哪一项？输入上方编号（直接回车=不改）: ").strip()
    if not v or not v.isdigit() or not (1 <= int(v) <= len(keys)):
        return cfg
    k = keys[int(v) - 1]
    cur = cfg[k]
    if k == "data_dirs":
        cfg[k] = ask_dirs(cur)
    elif isinstance(cur, list):
        tip = "（- = 清空）"
        raw = input(f"  {k}（逗号分隔）{tip}[回车={cur}]: ").strip().strip('"')
        if raw == "-":
            cfg[k] = []
        elif raw:
            items = [x.strip() for x in raw.split(",") if x.strip()]
            cfg[k] = [int(float(x)) for x in items] if k == "imgsz_extra" else items
    else:
        cfg[k] = ask_val(k, cur, k)
    saved = save_changed(cfg, before)
    print(f"  已保存到 config.yaml：{', '.join(saved)}" if saved else "  没有改动")
    return cfg


def print_menu():
    print("\n=============== 数据集预标流水线 ===============")
    for gid, gname, ids in GROUPS:
        print(f"[{gid}] {gname}")
        for tid in ids:
            print(f"       {tid}  {TASKS[tid]['name']}")
        run_ids = GROUP_RUN[gid]
        extra = "（跳过 " + "/".join(i for i in ids if i not in run_ids) + "）" \
            if len(run_ids) < len(ids) else ""
        print(f"       {gid}.0  本组全部（{' -> '.join(run_ids)}）{extra}")
    print(f"[A] 全流程（{' -> '.join(FLOW_ALL)}）")
    print("[S] 查看/修改配置    [V] 启动视频抽帧工具    [Q] 退出")
    print("提示：直接输入 2.2 / 4.1 也可选单项。")


def launch_gui():
    exe = os.path.join(HERE, "视频抽帧工具.exe")
    if not os.path.isfile(exe):
        print(f"[错误] 找不到 {exe}")
        return
    subprocess.Popen([exe], cwd=HERE, shell=False)
    print("已启动视频抽帧工具（人工切片，界面里操作）。")


def interactive(cfg):
    global SPLIT_CONFIRM
    while True:
        print_menu()
        choice = input("选择: ").strip().lower()
        try:
            if choice == "q":
                break
            elif choice == "s":
                cfg = edit_cfg(cfg)
            elif choice == "v":
                launch_gui()
            elif choice in ("a", "all"):
                run_tasks(cfg, FLOW_ALL, prompt=True)
            elif choice in [g[0] for g in GROUPS]:
                run_tasks(cfg, GROUP_RUN[choice], prompt=True)
            elif choice.endswith(".0") and choice[:-2] in GROUP_RUN:
                run_tasks(cfg, GROUP_RUN[choice[:-2]], prompt=True)
            elif choice in TASKS:
                run_tasks(cfg, [choice], prompt=True)
            elif choice in LEGACY:
                run_tasks(cfg, [LEGACY[choice]], prompt=True)
            else:
                print("无效选择")
        except KeyboardInterrupt:
            print("\n[中断] 返回菜单")
    print("再见")


# ---------------------------------------------------------------- 入口

def main():
    global SPLIT_CONFIRM, SPLIT_ALL
    # 输出被重定向/管道时也按行刷新，保证自己的提示和子脚本输出不乱序
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    # 双击/任意位置调用时，都把工作目录切到本脚本所在文件夹（工具目录），
    # 之后所有相对路径（模型 onnx、数据目录、子脚本）都以工具文件夹为基准。
    os.chdir(HERE)
    cfg = load_cfg()
    if not os.path.isfile(CONFIG):     # 首次运行：生成完整 config.yaml
        save_cfg(cfg)

    ap = argparse.ArgumentParser(
        description="数据集预标流水线（分组菜单 + 细分功能可单跑）",
        epilog="功能号: 1.1导出 1.2校验ONNX 1.3验收 2.1yaml 2.2预标 2.3v8导出 "
               "3.1扫描拉伸 3.2单目录拉伸 4.1划分 4.2校验划分 5.1打包；"
               "组号 1~5 跑该组全部；all 跑全流程。")
    ap.add_argument("--step", help="功能号(2.2)/组号(4)/all；也支持 export|yaml|label|split|pack 等旧名")
    ap.add_argument("--list", action="store_true", help="只打印功能表")
    ap.add_argument("--show-config", action="store_true")
    # 1/2 模型相关
    ap.add_argument("--model-pt")
    ap.add_argument("--model-onnx")
    ap.add_argument("--outdir-onnx")
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--imgsz-extra", help="额外尺寸，逗号分隔，如 1280")
    ap.add_argument("--opset", type=int)
    ap.add_argument("--no-simplify", action="store_true")
    ap.add_argument("--exporter", choices=["legacy", "dynamo"])
    ap.add_argument("--classes-file",
                    help="2.1/2.4 类别清单 txt（每行一个类名，行序=类别 id）；"
                         "多场景各存一份时传对应那份，留空=按标注标签自动挑")
    ap.add_argument("--labels", help="2.4 类别顺序，英文逗号分隔，如 \"open,close\"（没有 class id txt 才用）")
    ap.add_argument("--yaml-out")
    # 2.2 预标
    ap.add_argument("--dirs", help="数据目录，英文逗号分隔")
    ap.add_argument("--conf", type=float)
    ap.add_argument("--iou", type=float)
    ap.add_argument("--no-json", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    # 3 图片变换
    ap.add_argument("--resize-list")
    ap.add_argument("--resize-root", help="3.1 扫描目录（视频抽帧父目录）")
    ap.add_argument("--resize-auto", dest="resize_auto", action="store_true", default=None,
                    help="3.1 自动扫描目录（默认）")
    ap.add_argument("--no-resize-auto", dest="resize_auto", action="store_false",
                    help="3.1 改为按 --resize-list 清单执行")
    ap.add_argument("--resize-depth", type=int, help="3.1 自动扫描层数，默认 1")
    ap.add_argument("--resize-dry", action="store_true", help="3.1 只扫描列出待拉伸目录，不执行")
    ap.add_argument("--src", dest="resize_src", help="3.2 单目录拉伸的源目录")
    ap.add_argument("--resize-size", help="宽x高，如 1920x1080")
    ap.add_argument("--resize-quality", type=int)
    ap.add_argument("--resize-workers", type=int)
    # 4 分类
    ap.add_argument("--train-ratio", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--apply", action="store_true", help="4.1 真正执行划分（默认演练；执行前会打印总表，可一次确认全部）")
    ap.add_argument("-y", "--yes", action="store_true",
                    help="4.1 全部目录直接执行，不再逐目录确认（配合 --apply 用，或单独用即等于 --apply）")
    # 5 打包
    ap.add_argument("--pack-out")
    ap.add_argument("--pack-prefix")
    ap.add_argument("--pack-val-names", help="视为 val 的目录名，逗号分隔")
    ap.add_argument("--pack-workers", type=int)
    ap.add_argument("--no-zip", action="store_true")
    ap.add_argument("--allow-empty-labels", action="store_true",
                    help="5.1 只出图片包，labels 为空不算异常")
    ap.add_argument("--zip-exe")
    ap.add_argument("--clean", action="store_true", help="5.1 打出 zip 后删除中间生成的目录（只留 zip）")
    a = ap.parse_args()

    # ---- 命令行临时覆盖 ----
    if a.model_pt: cfg["model_pt"] = a.model_pt
    if a.model_onnx: cfg["model_onnx"] = a.model_onnx
    if a.outdir_onnx: cfg["outdir_onnx"] = a.outdir_onnx
    if a.imgsz: cfg["imgsz"] = a.imgsz
    if a.imgsz_extra is not None:
        cfg["imgsz_extra"] = [int(float(x)) for x in a.imgsz_extra.split(",") if x.strip()]
    if a.opset: cfg["opset"] = a.opset
    if a.no_simplify: cfg["simplify"] = False
    if a.exporter: cfg["exporter"] = a.exporter
    if a.classes_file is not None:
        cfg["classes_file"] = a.classes_file
        globals()["CF_FROM_CLI"] = True     # 明确指定的那份对不上就报错，不静默换别的
    if a.labels:
        cfg["label_names"] = [x.strip() for x in a.labels.split(",") if x.strip()]
    if a.yaml_out is not None: cfg["yaml_out"] = a.yaml_out
    if a.dirs: cfg["data_dirs"] = [d.strip() for d in a.dirs.split(",") if d.strip()]
    if a.conf is not None: cfg["conf"] = a.conf
    if a.iou is not None: cfg["iou"] = a.iou
    if a.no_json: cfg["json_out"] = False
    if a.overwrite: cfg["overwrite"] = True
    if a.resize_list: cfg["resize_list"] = a.resize_list
    if a.resize_root: cfg["resize_root"] = a.resize_root
    if a.resize_auto is not None: cfg["resize_auto"] = a.resize_auto
    if a.resize_depth is not None: cfg["resize_depth"] = a.resize_depth
    if a.resize_dry: cfg["resize_dry"] = True
    if a.resize_src: cfg["resize_src"] = a.resize_src
    if a.resize_size:
        w, _, h = a.resize_size.lower().partition("x")
        cfg["resize_w"], cfg["resize_h"] = int(w), int(h)
    if a.resize_quality: cfg["resize_quality"] = a.resize_quality
    if a.resize_workers: cfg["resize_workers"] = a.resize_workers
    if a.train_ratio: cfg["train_ratio"] = a.train_ratio
    if a.seed is not None: cfg["seed"] = a.seed
    if a.pack_out: cfg["pack_out"] = a.pack_out
    if a.pack_prefix: cfg["pack_prefix"] = a.pack_prefix
    if a.pack_val_names:
        cfg["pack_val_names"] = [x.strip() for x in a.pack_val_names.split(",") if x.strip()]
    if a.pack_workers: cfg["pack_workers"] = a.pack_workers
    if a.no_zip: cfg["zip_enable"] = False
    if a.zip_exe: cfg["zip_exe"] = a.zip_exe
    if a.clean: cfg["pack_clean"] = True
    if a.allow_empty_labels: cfg["pack_need_labels"] = False

    if a.list:
        print_menu()
        return
    if a.show_config:
        show_cfg(cfg)
        return
    if not a.step:
        interactive(cfg)
        return

    # ---- 非交互执行 ----
    spec = a.step.strip().lower()
    if spec in ("all", "a"):
        ids = FLOW_ALL
    elif spec in LEGACY:
        ids = [LEGACY[spec]]
    elif spec in TASKS:
        ids = [spec]
    elif spec.endswith(".0") and spec[:-2] in GROUP_RUN:
        ids = GROUP_RUN[spec[:-2]]
    elif spec in [g[0] for g in GROUPS]:
        ids = GROUP_RUN[spec]
    else:
        print(f"[错误] 无效功能号: {a.step}（用 --list 看功能表）")
        sys.exit(1)

    SPLIT_CONFIRM = bool(a.apply or a.yes)
    SPLIT_ALL = bool(a.yes)
    if "4.1" in ids and not SPLIT_CONFIRM:
        print("[i] 4.1 默认只演练（打印统计、不动文件）；确认后加 --apply 执行，加 --yes 则不逐目录确认。")
    elif "4.1" in ids and not a.yes:
        print("[i] 4.1 会先打印划分总表，再让你选 [a] 全部执行 / [y] 逐个确认；加 --yes 可完全跳过确认。")
    if not run_tasks(cfg, ids, prompt=False):
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except (EOFError, KeyboardInterrupt):
        # 管道输入结束（如脚本化调用）或 Ctrl+C：安静退出，不当成崩溃
        print("\n[已退出]")
    except Exception:
        import traceback
        traceback.print_exc()
        # 双击运行时窗口可能一闪而过，出错时暂停让人看到原因
        try:
            input("\n[出错了] 按回车关闭窗口 ...")
        except EOFError:
            pass
