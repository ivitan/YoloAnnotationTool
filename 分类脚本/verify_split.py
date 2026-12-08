# -*- coding: utf-8 -*-
"""校验切分结果：组数、文件数、比例、train/test 主名交集、组内完整性、根目录残留。"""
import os
from collections import Counter, defaultdict

BASE = r"E:\三峡远机位切片"
EXTS = (".jpg", ".json", ".txt")

rows, errs = [], []
for folder in sorted(os.listdir(BASE)):
    root = os.path.join(BASE, folder)
    if not os.path.isdir(root):
        continue
    tr, te = os.path.join(root, "train"), os.path.join(root, "test")
    if not (os.path.isdir(tr) and os.path.isdir(te)):
        continue

    def stems_and_counts(d):
        c = Counter()
        g = defaultdict(set)
        for n in os.listdir(d):
            p = os.path.join(d, n)
            if os.path.isfile(p):
                s, e = os.path.splitext(n)
                c[e.lower()] += 1
                g[s].add(e.lower())
        return g, c

    gtr, ctr = stems_and_counts(tr)
    gte, cte = stems_and_counts(te)
    inter = set(gtr) & set(gte)

    # 根目录残留（排除 train/test 目录本身与类别表）
    leftovers = [n for n in os.listdir(root)
                 if os.path.isfile(os.path.join(root, n)) and n != "class_id.txt"]

    total = len(gtr) + len(gte)
    ratio = len(gtr) / total if total else 0
    rows.append((folder, len(gtr), len(gte), total, ratio,
                 sum(ctr.values()), sum(cte.values()), len(inter), len(leftovers)))

    if inter:
        errs.append(f"{folder}: train/test 主名交集 {len(inter)} 个")
    if leftovers:
        errs.append(f"{folder}: 根目录残留 {len(leftovers)} 个文件")
    for tag, g in (("train", gtr), ("test", gte)):
        bad = [s for s, e in g.items() if ".jpg" not in e or len(e) < 2]
        if bad:
            errs.append(f"{folder}/{tag}: 异常组 {len(bad)} 个 (如 {bad[:2]})")

hdr = f"{'文件夹':<62}{'train组':>8}{'test组':>7}{'总组':>7}{'比例':>9}{'train文件':>10}{'test文件':>9}{'交集':>5}{'残留':>5}"
print(hdr)
print("-" * len(hdr))
for r in rows:
    print(f"{r[0]:<62}{r[1]:>8}{r[2]:>7}{r[3]:>7}{r[4]:>9.4f}{r[5]:>10}{r[6]:>9}{r[7]:>5}{r[8]:>5}")

print("-" * len(hdr))
print(f"{'合计 ' + str(len(rows)) + ' 个文件夹':<62}"
      f"{sum(r[1] for r in rows):>8}{sum(r[2] for r in rows):>7}{sum(r[3] for r in rows):>7}"
      f"{sum(r[1] for r in rows)/sum(r[3] for r in rows):>9.4f}"
      f"{sum(r[5] for r in rows):>10}{sum(r[6] for r in rows):>9}"
      f"{sum(r[7] for r in rows):>5}{sum(r[8] for r in rows):>5}")
print()
print("校验异常:" if errs else "校验通过：无交集、无残留、组内均含 jpg。")
for e in errs:
    print("  -", e)

# 输出 CSV 清单
import csv
out = os.path.join(BASE, "split_summary.csv")
with open(out, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["文件夹", "train组数", "test组数", "总组数", "train占比",
                "train文件数", "test文件数", "主名交集", "根目录残留"])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.4f}", r[5], r[6], r[7], r[8]])
    w.writerow(["合计", sum(r[1] for r in rows), sum(r[2] for r in rows),
                sum(r[3] for r in rows),
                f"{sum(r[1] for r in rows)/sum(r[3] for r in rows):.4f}",
                sum(r[5] for r in rows), sum(r[6] for r in rows),
                sum(r[7] for r in rows), sum(r[8] for r in rows)])
print(f"\n清单已写入: {out}")
