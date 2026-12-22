#!/usr/bin/env python3
"""Crop + zoom a region of a table image so text can be read clearly.

Usage: crop.py IMAGE X Y W H OUT.png [SCALE]   (SCALE defaults to 2.0)
"""
import sys

from PIL import Image


def main():
    a = sys.argv[1:]
    img_path, x, y, w, h, out = a[0], *map(int, a[1:5]), a[5]
    scale = float(a[6]) if len(a) > 6 else 2.0
    im = Image.open(img_path).convert("RGB")
    c = im.crop((x, y, x + w, y + h))
    if scale != 1.0:
        c = c.resize((max(1, int(c.width * scale)), max(1, int(c.height * scale))), Image.LANCZOS)
    c.save(out)
    print(f"cropped ({x},{y},{w},{h}) scale={scale} -> {out} ({c.width}x{c.height})")


if __name__ == "__main__":
    main()