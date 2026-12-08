# -*- coding: utf-8 -*-
"""按“同名文件组”随机切分数据集为 train / test（8:2），不拆分同组文件。"""
import os
import random
import shutil
import sys
from collections import defaultdict

ROOT = r"E:\三峡远机位切片"
EXTS = (".jpg", ".json", ".txt")
SEED = 42
TRAIN_RATIO = 0.8
DRY_RUN = "--apply" not in sys.argv

# 1. 按主文件名分组
groups = defaultdict(dict)
for name in os.listdir(ROOT):
    path = os.path.join(ROOT, name)
    if not os.path.isfile(path):
        continue
    stem, ext = os.path.splitext(name)
    if ext.lower() in EXTS:
        groups[stem][ext.lower()] = name

# 2. 完整性检查
incomplete = {k: sorted(v.keys()) for k, v in groups.items() if len(v) != len(EXTS)}
stems = sorted(groups.keys())
print(f"同名文件组总数: {len(stems)}")
print(f"不完整组数量: {len(incomplete)}")
for k, v in list(incomplete.items())[:10]:
    print("  缺文件:", k, v)

# 3. 随机抽样（按组打乱）
random.seed(SEED)
shuffled = stems[:]
random.shuffle(shuffled)
n_train = int(round(len(shuffled) * TRAIN_RATIO))
train_groups = sorted(shuffled[:n_train])
test_groups = sorted(shuffled[n_train:])
print(f"训练组: {len(train_groups)}  测试组: {len(test_groups)}  "
      f"比例: {len(train_groups)/len(stems):.4f} / {len(test_groups)/len(stems):.4f}")
print(f"训练文件数: {len(train_groups)*3}  测试文件数: {len(test_groups)*3}")

if DRY_RUN:
    print("\n[演练模式] 未移动任何文件。加 --apply 实际执行。")
    sys.exit(0)

# 4. 建目录并移动（整组迁移，保证不分散）
train_dir = os.path.join(ROOT, "train")
test_dir = os.path.join(ROOT, "test")
for d in (train_dir, test_dir):
    os.makedirs(d, exist_ok=True)

moved = {"train": 0, "test": 0}
for split, subset, out_dir in (("train", train_groups, train_dir), ("test", test_groups, test_dir)):
    for stem in subset:
        for fname in groups[stem].values():
            shutil.move(os.path.join(ROOT, fname), os.path.join(out_dir, fname))
            moved[split] += 1

print(f"已移动: train {moved['train']} 个文件, test {moved['test']} 个文件")
