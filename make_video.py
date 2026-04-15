#!/usr/bin/env python3
"""Generate side-by-side video (original | segmentation | legend) from SegFormer output frames."""
import argparse
import os
import glob
import cv2
import numpy as np

LEGEND_CLASSES = [
    ("flat-road",                   ( 80,  80,  80)),
    ("flat-sidewalk",               (200, 200, 200)),
    ("flat-crosswalk",              (255, 255, 255)),
    ("flat-cyclinglane",            (  0, 200,  80)),
    ("flat-parkingdriveway",        (120, 120,  60)),
    ("flat-curb",                   (160,  80,   0)),
    ("vehicle-car",                 (  0, 100, 255)),
    ("construction-building",       (180, 120,  60)),
    ("construction-door",           (255, 140,   0)),
    ("construction-wall",           (100,  60,  20)),
    ("construction-fenceguardrail", (255, 220,   0)),
    ("construction-stairs",         (160,   0, 160)),
    ("object-pole",                 (  0, 220, 220)),
    ("object-trafficsign",          (255,   0,   0)),
    ("nature-vegetation",           (  0, 180,   0)),
    ("sky",                         (135, 206, 235)),
    ("void-static",                 (  0,   0,   0)),
]

LEGEND_W   = 260
SWATCH_H   = 30
SWATCH_PAD = 8
FONT       = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 0.55
FONT_THICK = 1


def make_legend(frame_h):
    legend = np.zeros((frame_h, LEGEND_W, 3), dtype=np.uint8)
    legend[:] = (40, 40, 40)

    total_h = len(LEGEND_CLASSES) * (SWATCH_H + SWATCH_PAD) + SWATCH_PAD
    y0 = max(SWATCH_PAD, (frame_h - total_h) // 2)

    for label, rgb in LEGEND_CLASSES:
        bgr = (rgb[2], rgb[1], rgb[0])
        y1 = y0 + SWATCH_H
        cv2.rectangle(legend, (SWATCH_PAD, y0), (SWATCH_PAD + SWATCH_H, y1), bgr, -1)
        cv2.putText(legend, label, (SWATCH_PAD + SWATCH_H + 8, y0 + 20),
                    FONT, FONT_SCALE, (220, 220, 220), FONT_THICK, cv2.LINE_AA)
        y0 = y1 + SWATCH_PAD

    return legend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('frames_dir', help='directory of segmentation output frames')
    parser.add_argument('orig_dir',   help='directory of original RGB images')
    parser.add_argument('output_video', help='output video path (e.g. out.mp4)')
    parser.add_argument('--fps', type=float, default=30.0)
    args = parser.parse_args()

    seg_frames = sorted(glob.glob(os.path.join(args.frames_dir, '*.png')))
    if not seg_frames:
        raise RuntimeError(f'No PNG frames found in {args.frames_dir}')

    orig_names = {os.path.basename(p)
                  for p in glob.glob(os.path.join(args.orig_dir.strip(), '*.png'))}
    seg_frames = [p for p in seg_frames if os.path.basename(p) in orig_names]
    if not seg_frames:
        raise RuntimeError('No matching frames between seg and orig dirs')

    print(f'Found {len(seg_frames)} matching frames')

    sample = cv2.imread(seg_frames[0])
    h, w = sample.shape[:2]
    legend = make_legend(h)
    out_w = w * 2 + LEGEND_W

    os.makedirs(os.path.dirname(os.path.abspath(args.output_video)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(args.output_video, fourcc, args.fps, (out_w, h))

    for i, seg_path in enumerate(seg_frames):
        seg = cv2.imread(seg_path)
        orig_path = os.path.join(args.orig_dir.strip(), os.path.basename(seg_path))
        orig = cv2.imread(orig_path)
        if orig is None:
            orig = np.zeros_like(seg)
        if seg.shape[:2]  != (h, w): seg  = cv2.resize(seg,  (w, h))
        if orig.shape[:2] != (h, w): orig = cv2.resize(orig, (w, h))

        writer.write(np.hstack([orig, seg, legend]))
        if (i + 1) % 100 == 0:
            print(f'  {i+1}/{len(seg_frames)}')

    writer.release()
    print(f'Saved to {args.output_video}')


if __name__ == '__main__':
    main()
