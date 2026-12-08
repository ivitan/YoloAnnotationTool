# -*- coding: utf-8 -*-
"""批量按“同名文件组”随机切分多个 frames 目录为 train/test（8:2）。

用法:
  python batch_split.py            # 演练：只统计，不动文件
  python batch_split.py --apply    # 实际执行
"""
import os
import random
import shutil
import sys
from collections import defaultdict

BASE = r"E:\三峡远机位切片"
# 自动发现子目录：只处理尚未生成 train/ 的目录，跳过隐藏目录
FOLDERS = sorted(
    d for d in os.listdir(BASE)
    if os.path.isdir(os.path.join(BASE, d))
    and not d.startswith(".")
    and not os.path.isdir(os.path.join(BASE, d, "train"))
)
EXTS = (".jpg", ".json", ".txt")
SEED = 42
TRAIN_RATIO = 0.8
APPLY = "--apply" in sys.argv


def scan(root):
    groups = defaultdict(dict)
    extras = []  # 非样本文件（如 class_id.txt 类别表），保持原位
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isfile(path):
            continue
        stem, ext = os.path.splitext(name)
        if ext.lower() in EXTS:
            groups[stem][ext.lower()] = name
    # 只把“含 jpg 的组”视为样本组
    sample_stems = sorted(s for s, v in groups.items() if ".jpg" in v)
    extras = sorted(f for s, v in groups.items() if ".jpg" not in v for f in v.values())
    groups = {s: groups[s] for s in sample_stems}
    incomplete = {k: sorted(v) for k, v in groups.items() if len(v) != len(EXTS)}
    return groups, sample_stems, incomplete, extras


summary = []
problems = []

for idx, folder in enumerate(FOLDERS, 1):
    root = os.path.join(BASE, folder)
    if not os.path.isdir(root):
        problems.append((folder, "目录不存在"))
        print(f"[{idx}/{len(FOLDERS)}] 缺失目录: {folder}")
        continue

    groups, stems, incomplete, extras = scan(root)
    total_files = sum(len(v) for v in groups.values())
    if extras:
        print(f"    [非样本文件 {len(extras)} 个，保持原位] 示例: {extras[:5]}")

    if not stems:
        problems.append((folder, "无 jpg/json/txt 文件（可能已切分或格式不同）"))
        print(f"[{idx}/{len(FOLDERS)}] 无有效文件: {folder}")
        continue

    random.seed(SEED)
    shuffled = stems[:]
    random.shuffle(shuffled)
    n_train = int(round(len(shuffled) * TRAIN_RATIO))
    train_g, test_g = sorted(shuffled[:n_train]), sorted(shuffled[n_train:])

    print(f"[{idx}/{len(FOLDERS)}] {folder}")
    print(f"    组数 {len(stems)}  文件 {total_files}  (jpg {sum(1 for v in groups.values() if '.jpg' in v)}"
          f" / json {sum(1 for v in groups.values() if '.json' in v)}"
          f" / txt {sum(1 for v in groups.values() if '.txt' in v)})"
          f"  不完整组 {len(incomplete)}")
    print(f"    -> train {len(train_g)} 组 / test {len(test_g)} 组"
          f"  ({len(train_g)/len(stems):.4f} : {len(test_g)/len(stems):.4f})")
    if incomplete:
        problems.append((folder, f"不完整组 {len(incomplete)} 个: {list(incomplete)[:5]}"))
        for k, v in list(incomplete.items())[:5]:
            print(f"    缺文件: {k} -> {v}")

    if APPLY:
        train_dir, test_dir = os.path.join(root, "train"), os.path.join(root, "test")
        os.makedirs(train_dir, exist_ok=True)
        os.makedirs(test_dir, exist_ok=True)
        moved = {"train": 0, "test": 0}
        for split, subset, out in (("train", train_g, train_dir), ("test", test_g, test_dir)):
            for stem in subset:
                for fname in groups[stem].values():
                    shutil.move(os.path.join(root, fname), os.path.join(out, fname))
                    moved[split] += 1
        print(f"    已移动: train {moved['train']} / test {moved['test']} 个文件")
        # 非样本文件（类别表/孤立标注等）一律保持原位，不做复制

    summary.append({
        "folder": folder, "total_groups": len(stems), "total_files": total_files,
        "train_groups": len(train_g), "test_groups": len(test_g),
        "train_files": sum(len(groups[s]) for s in train_g),
        "test_files": sum(len(groups[s]) for s in test_g),
        "incomplete": len(incomplete),
    })

print("\n===== 汇总 =====")
print(f"处理目录数: {len(summary)}  总组数: {sum(s['total_groups'] for s in summary)}"
      f"  总文件: {sum(s['total_files'] for s in summary)}")
print(f"train 组数: {sum(s['train_groups'] for s in summary)}"
      f"   test 组数: {sum(s['test_groups'] for s in summary)}")
if problems:
    print("异常:")
    for p in problems:
        print("  -", p[0], "|", p[1])
if not APPLY:
    print("\n[演练模式] 未移动任何文件。加 --apply 执行。")
