# -*- coding: utf-8 -*-
"""严格缩放到指定尺寸（直接拉伸，不加黑边/不裁剪），保留原目录不动。"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

Image.MAX_IMAGE_PIXELS = None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst", nargs="?")
    p.add_argument("--w", type=int, default=1920)
    p.add_argument("--h", type=int, default=1080)
    p.add_argument("--quality", type=int, default=95)
    p.add_argument("--workers", type=int, default=8)
    return p.parse_args()


def main():
    a = parse_args()
    src = os.path.abspath(a.src)
    dst = os.path.abspath(a.dst) if a.dst else src.rstrip("\\/") + "_%dx%d" % (a.w, a.h)
    os.makedirs(dst, exist_ok=True)

    files = [f for f in sorted(os.listdir(src))
             if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))]
    total = len(files)
    if total == 0:
        print("no image found"); return 1

    done, failed, log = [0], [], []
    t0 = time.time()

    def work(name):
        sp = os.path.join(src, name)
        dp = os.path.join(dst, name)
        try:
            with Image.open(sp) as im:
                if im.size != (a.w, a.h):
                    im = im.resize((a.w, a.h), Image.LANCZOS)
                elif im.mode not in ("RGB", "L"):
                    im = im.convert("RGB")
                if name.lower().endswith((".jpg", ".jpeg")):
                    if im.mode != "RGB":
                        im = im.convert("RGB")
                    im.save(dp, "JPEG", quality=a.quality, subsampling=0, optimize=True)
                else:
                    im.save(dp)
            done[0] += 1
            if done[0] % 100 == 0 or done[0] == total:
                el = time.time() - t0
                print("%d/%d  %.1fs" % (done[0], total, el), flush=True)
        except Exception as e:
            failed.append((name, repr(e)))

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(work, files))

    print("DONE total=%d ok=%d fail=%d  %.1fs" % (total, done[0], len(failed), time.time() - t0))
    for n, e in failed[:20]:
        print("FAIL", n, e)
    print("OUT:", dst)
    return 0


if __name__ == "__main__":
    sys.exit(main())
