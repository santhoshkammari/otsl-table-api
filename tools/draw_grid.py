#!/usr/bin/env python3
"""Draw candidate row/col boundary lines on a table image so the grid can be
verified visually. Red = horizontal row lines, blue = vertical col lines.

Usage: draw_grid.py IMAGE "y1,y2,..." "x1,x2,..." OUT.png
"""
import sys

from PIL import Image, ImageDraw


def main():
    img_path, y_arg, x_arg, out = sys.argv[1:5]
    im = Image.open(img_path).convert("RGB")
    d = ImageDraw.Draw(im)
    ys = [int(v) for v in y_arg.split(",") if v.strip()]
    xs = [int(v) for v in x_arg.split(",") if v.strip()]
    for y in ys:
        d.line([(0, y), (im.width, y)], fill=(255, 0, 0), width=2)
    for x in xs:
        d.line([(x, 0), (x, im.height)], fill=(0, 0, 255), width=2)
    im.save(out)
    print(f"drew {len(ys)} row lines + {len(xs)} col lines on {im.width}x{im.height} -> {out}")


if __name__ == "__main__":
    main()