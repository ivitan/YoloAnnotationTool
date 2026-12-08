# -*- coding: utf-8 -*-
"""批量把抽帧目录拉伸到目标尺寸（默认 1920x1080，拉伸不加黑边）。

两种用法：
  1) 自动扫描（推荐，不用维护清单）：
     python resize_batch.py --root "D:\\WorkSpace\\sanxia"
     python resize_batch.py --root "D:\\WorkSpace\\sanxia" --dry-run   # 只看哪些要拉
  2) 按清单：
     python resize_batch.py folders.txt --root "D:\\WorkSpace\\sanxia"

自动扫描规则（--root 下按 --depth 层找"直接含图片"的目录）：
  · 首张图尺寸已是目标尺寸            -> SKIP 已是目标尺寸
  · 目录名已以 _1920x1080 结尾        -> SKIP 拉伸版目录
  · 同级存在 <原名>_1920x1080 且数量齐 -> SKIP 原目录（已拉过，避免重复）
  · 目标目录已存在但数量不齐          -> REDO 重拉补齐
  · 其余                              -> 拉伸

特性: 逐目录调用 resize_strict.py；已完成目录自动 SKIP，可断点续跑。
"""
import argparse
import os
import struct
import subprocess
import sys
import time

PY = sys.executable
HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "resize_strict.py")
ROOT = r"D:\WorkSpace\sanxia"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


def count_images(p):
    if not os.path.isdir(p):
        return 0
    return sum(1 for f in os.listdir(p) if f.lower().endswith(IMG_EXTS))


def list_images(p):
    try:
        return [f for f in os.listdir(p) if f.lower().endswith(IMG_EXTS)]
    except OSError:
        return []


def img_size(path):
    """读一张图的宽高（纯文件头解析，不依赖 PIL）；失败返回 None（按"需要拉伸"处理）。"""
    try:
        with open(path, "rb") as f:
            data = f.read(128 * 1024)
    except OSError:
        return None
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        return struct.unpack(">II", data[16:24])
    if data[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(data)
    while i + 9 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        m = data[i + 1]
        if m == 0xD9:
            break
        if m == 0x01 or 0xD0 <= m <= 0xD7:
            i += 2
            continue
        ln = struct.unpack(">H", data[i + 2:i + 4])[0]
        if m in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
                 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            h, w = struct.unpack(">HH", data[i + 5:i + 9])
            return (w, h)
        i += 2 + ln
    return None


def find_image_dirs(root, depth):
    """在 root 下找"直接含图片"的目录（找到就不再往下钻）。"""
    out = []

    def walk(d, lvl):
        if list_images(d):
            out.append(d)
            return
        if lvl >= depth:
            return
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return
        for n in names:
            sub = os.path.join(d, n)
            if os.path.isdir(sub) and not n.startswith("."):
                walk(sub, lvl + 1)

    walk(os.path.abspath(root), 0)
    return sorted(out)


def scan_targets(root, depth, w, h):
    """返回 [(rel_name, src, dst, status, n_src)]，status ∈ todo/done/target。"""
    suffix = "_%dx%d" % (w, h)
    rows = []
    for src in find_image_dirs(root, depth):
        name = os.path.basename(src)
        rel = os.path.relpath(src, root)
        dst = src.rstrip("\\/") + suffix
        n_src = count_images(src)
        if not n_src:
            continue
        if name.endswith(suffix):                      # 自己就是拉伸产物
            rows.append((rel, src, dst, "done", n_src))
            continue
        n_dst = count_images(dst)
        if n_dst == n_src:                             # 已经拉完
            rows.append((rel, src, dst, "done", n_src))
            continue
        size = img_size(os.path.join(src, sorted(list_images(src))[0]))
        if size == (w, h) and n_dst == 0:              # 本来就是目标尺寸
            rows.append((rel, src, dst, "target", n_src))
            continue
        rows.append((rel, src, dst, "todo", n_src))
    return rows


def read_listfile(path):
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("listfile", nargs="?",
                    help="目录清单（每行一个，相对名按 --root 解析）；不传则自动扫描 --root")
    ap.add_argument("--root", default=ROOT, help="基准目录 / 自动扫描的起始目录（默认 %s）" % ROOT)
    ap.add_argument("--depth", type=int, default=1,
                    help="自动扫描时向下查找的层数（默认 1，即只看 --root 的直接子目录）")
    ap.add_argument("--w", type=int, default=1920)
    ap.add_argument("--h", type=int, default=1080)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="只扫描并打印清单，不实际拉伸")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    suffix = "_%dx%d" % (a.w, a.h)

    if not os.path.isdir(root):
        print("ERROR 目录不存在: %s" % root)
        return 1

    # ---------------- 收集待处理目录
    plan = []   # (name, src, dst, n_src)
    if a.listfile:
        if not os.path.isfile(a.listfile):
            print("ERROR 清单文件不存在: %s" % a.listfile)
            return 1
        folders = read_listfile(a.listfile)
        print("[清单] %s 共 %d 条；基准目录 %s" % (a.listfile, len(folders), root))
        for name in folders:
            src = name if os.path.isabs(name) else os.path.join(root, name)
            plan.append((name, src, src.rstrip("\\/") + suffix, count_images(src)))
        if a.dry_run:
            todo = [(n, s, d, c) for n, s, d, c in plan
                    if os.path.isdir(s) and count_images(d) != count_images(s)]
            if todo:
                print("\n%-8s %s" % ("图片数", "待拉伸目录"))
                print("-" * 74)
                for n, s, d, c in todo:
                    print("%-8d %s" % (count_images(s), n))
                print("-" * 74)
            else:
                print("\n清单内没有需要拉伸的目录")
            print("合计待拉伸 %d 个目录 / %d 张图（--dry-run，未实际执行）"
                  % (len(todo), sum(count_images(s) for n, s, d, c in todo)))
            return 0
    else:
        print("[扫描] %s（深度 %d），目标 %dx%d" % (root, a.depth, a.w, a.h))
        rows = scan_targets(root, a.depth, a.w, a.h)
        if not rows:
            hints = []
            for d in sorted(os.listdir(root)):
                p = os.path.join(root, d)
                if not os.path.isdir(p):
                    continue
                for sub in ("train", "test", "valid", "val"):
                    q = os.path.join(p, sub)
                    if os.path.isdir(q) and list_images(q):
                        hints.append("%s\\%s" % (d, sub))
                        break
            if hints:
                print("没找到「直接含图片」的目录，但有 %d 个目录已划分（图片在 train/test 下）：" % len(hints))
                for h in hints[:8]:
                    print("   ", h)
                if len(hints) > 8:
                    print("    ...共 %d 个" % len(hints))
                print("拉伸应在划分之前的原始抽帧目录上做；已划分的数据要拉伸，需先把它合回平铺结构。")
            else:
                print("没有找到含图片的目录（检查 --root 是否指向抽帧目录的上一级）")
            return 0
        todo = [r for r in rows if r[3] == "todo"]
        print("[扫描] 含图目录 %d 个：待拉伸 %d / 已拉过 %d / 本来就是目标尺寸 %d"
              % (len(rows), len(todo), sum(1 for r in rows if r[3] == "done"),
                 sum(1 for r in rows if r[3] == "target")))
        if a.dry_run:
            if todo:
                hdr = "%-8s %s" % ("图片数", "待拉伸目录")
                print("\n" + hdr)
                print("-" * 74)
                for rel, src, dst, st, n in todo:
                    print("%-8d %s" % (n, rel))
                print("-" * 74)
            else:
                print("\n没有需要拉伸的目录（全部已是目标尺寸或已有拉伸版）")
            if len(rows) - len(todo):
                print("另有 %d 个含图目录无需处理：已拉过 %d（含 _%dx%d 产物）/ 本来就是目标尺寸 %d"
                      % (len(rows) - len(todo),
                         sum(1 for r in rows if r[3] == "done"),
                         a.w, a.h,
                         sum(1 for r in rows if r[3] == "target")))
            print("合计待拉伸 %d 个目录 / %d 张图（--dry-run，未实际执行）"
                  % (len(todo), sum(r[4] for r in todo)))
            return 0
        for rel, src, dst, st, n in todo:
            plan.append((rel, src, dst, n))

    if not plan:
        print("没有需要拉伸的目录")
        return 0

    # ---------------- 逐个拉伸
    t_all = time.time()
    results = []
    for i, (name, src, dst, n_src) in enumerate(plan, 1):
        print("\n=== [%d/%d] %s ===" % (i, len(plan), name), flush=True)
        if not os.path.isdir(src):
            print("SKIP missing:", src, flush=True)
            results.append((name, "missing", 0, 0))
            continue
        n_src = count_images(src)
        n_dst = count_images(dst)
        if n_src == 0:
            print("SKIP empty dir", flush=True)
            results.append((name, "empty", 0, 0))
            continue
        if n_dst == n_src:
            print("SKIP already done: %d files" % n_src, flush=True)
            results.append((name, "skipped", n_src, 0))
            continue
        if n_dst:
            print("REDO 目标已有 %d / %d，重拉补齐" % (n_dst, n_src), flush=True)
        t0 = time.time()
        r = subprocess.run([PY, WORKER, src, dst,
                            "--w", str(a.w), "--h", str(a.h),
                            "--quality", str(a.quality),
                            "--workers", str(a.workers)],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        tail = [ln for ln in (r.stdout or "").splitlines() if ln.strip()][-3:]
        for ln in tail:
            print(ln, flush=True)
        if r.returncode != 0:
            print("FAILED rc=%s\n%s" % (r.returncode, (r.stderr or "")[-800:]), flush=True)
            results.append((name, "failed", n_src, time.time() - t0))
        else:
            results.append((name, "ok", n_src, time.time() - t0))

    print("\n================ SUMMARY ================", flush=True)
    ok_n = skip_n = fail_n = 0
    for name, st, n, el in results:
        print("%-10s %-52s n=%-5d %.1fs" % (st, name, n, el), flush=True)
        if st == "ok":
            ok_n += 1
        elif st in ("skipped", "empty"):
            skip_n += 1
        else:
            fail_n += 1
    print("folders ok=%d skipped=%d failed=%d  total %.1f min"
          % (ok_n, skip_n, fail_n, (time.time() - t_all) / 60), flush=True)

    # ---------------- 对账
    bad = []
    for name, src, dst, n_src in plan:
        if not os.path.isdir(src):
            continue
        a_n, b_n = count_images(src), count_images(dst)
        if a_n != b_n:
            bad.append((name, a_n, b_n))
    if bad:
        print("\n[对账] %d 个目录数量不一致：" % len(bad))
        for name, a_n, b_n in bad:
            print("  源 %-6d 目标 %-6d %s" % (a_n, b_n, name))
        return 1
    print("\n[对账] 全部一致：%d 个目录，源/目标图片数相等" % len(plan))
    return 0


if __name__ == "__main__":
    sys.exit(main())
