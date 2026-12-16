#!/usr/bin/env python3
"""
Remove a white/near-white studio background from a product photo and
export a transparent PNG.

Unlike a naive "flood fill from the corners" pass, this also finds white
regions that are fully enclosed by the subject (e.g. holes, gaps between
legs/spokes) and clears those too, by connected-component analysis over
all near-white pixels rather than just the ones touching the image border.

Any region you pass via --protect is treated as foreground even if it is
white and not border-connected -- use this for white logo text/lettering
printed on the subject, which would otherwise look like just another
enclosed background pocket.

Usage:
    python3 remove_white_background.py input.jpg output.png
    python3 remove_white_background.py input.jpg output.png --threshold 215
    python3 remove_white_background.py input.jpg output.png \
        --protect 280,375,670,448 --protect 900,900,950,950

Notes:
    - --protect boxes are x0,y0,x1,y1 in source pixel coordinates.
    - Tune --threshold (0-255, default 215) if the backdrop is off-white/gray
      or if edges are being left semi-opaque.
    - --min-size drops tiny stray components (default 4px) that are usually
      JPEG noise, not real gaps.
"""
import argparse
from collections import deque

import numpy as np
from PIL import Image


def find_components(white, min_size):
    h, w = white.shape
    visited = np.zeros((h, w), dtype=bool)
    components = []

    for y0 in range(h):
        if not white[y0].any():
            continue
        for x0 in range(w):
            if white[y0, x0] and not visited[y0, x0]:
                q = deque([(y0, x0)])
                visited[y0, x0] = True
                pixels = []
                touches_border = False
                while q:
                    y, x = q.popleft()
                    pixels.append((y, x))
                    if y == 0 or y == h - 1 or x == 0 or x == w - 1:
                        touches_border = True
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and white[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if len(pixels) < min_size:
                    continue
                ys = [p[0] for p in pixels]
                xs = [p[1] for p in pixels]
                components.append({
                    "pixels": pixels,
                    "size": len(pixels),
                    "touches_border": touches_border,
                    "bbox": (min(xs), min(ys), max(xs), max(ys)),
                })
    return components


def boxes_overlap(bbox, box):
    x0, y0, x1, y1 = bbox
    bx0, by0, bx1, by1 = box
    return not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--threshold", type=int, default=215, help="min R/G/B value to count as background-white (0-255)")
    ap.add_argument("--min-size", type=int, default=4, help="ignore white components smaller than this many pixels")
    ap.add_argument("--protect", action="append", default=[], metavar="x0,y0,x1,y1",
                     help="bounding box to keep opaque even if white/enclosed (e.g. logo text); repeatable")
    args = ap.parse_args()

    protect_boxes = [tuple(int(v) for v in p.split(",")) for p in args.protect]

    img = Image.open(args.input).convert("RGB")
    arr = np.array(img)
    white = (arr[:, :, 0] > args.threshold) & (arr[:, :, 1] > args.threshold) & (arr[:, :, 2] > args.threshold)

    components = find_components(white, args.min_size)

    alpha = np.full(white.shape, 255, dtype=np.uint8)
    removed = 0
    for c in components:
        if c["touches_border"] or not any(boxes_overlap(c["bbox"], box) for box in protect_boxes):
            removed += 1
            ys = [p[0] for p in c["pixels"]]
            xs = [p[1] for p in c["pixels"]]
            alpha[ys, xs] = 0

    print(f"{len(components)} white components found, {removed} treated as background")

    rgba = np.dstack([arr, alpha])
    Image.fromarray(rgba, "RGBA").save(args.output)
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
