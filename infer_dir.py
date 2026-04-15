#!/usr/bin/env python3
"""Full-directory inference with Segments-Sidewalk-SegFormer-B0."""
import argparse
import os
import glob
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation

FIXED_COLORS = {
    'flat-road':                   ( 80,  80,  80),
    'flat-sidewalk':               (200, 200, 200),
    'flat-crosswalk':              (255, 255, 255),
    'flat-cyclinglane':            (  0, 200,  80),
    'flat-parkingdriveway':        (120, 120,  60),
    'flat-curb':                   (160,  80,   0),
    'vehicle-car':                 (  0, 100, 255),
    'construction-building':       (180, 120,  60),
    'construction-door':           (255, 140,   0),
    'construction-wall':           (100,  60,  20),
    'construction-fenceguardrail': (255, 220,   0),
    'construction-stairs':         (160,   0, 160),
    'object-pole':                 (  0, 220, 220),
    'object-trafficsign':          (255,   0,   0),
    'nature-vegetation':           (  0, 180,   0),
    'sky':                         (135, 206, 235),
    'void-static':                 (  0,   0,   0),
}


def get_palette(model):
    n = len(model.config.id2label)
    palette = np.zeros((n, 3), dtype=np.uint8)
    for idx, label in model.config.id2label.items():
        palette[idx] = FIXED_COLORS.get(label, (128, 128, 128))
    return palette


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', help='directory of input RGB images')
    parser.add_argument('output_dir', help='directory to save segmentation frames')
    parser.add_argument('--opacity', type=float, default=0.6)
    parser.add_argument('--max-images', type=int, default=None)
    args = parser.parse_args()

    frames = sorted(glob.glob(os.path.join(args.input_dir.strip(), '*.png')))
    if not frames:
        raise RuntimeError(f'No PNG images found in {args.input_dir}')
    if args.max_images:
        frames = frames[:args.max_images]

    os.makedirs(args.output_dir, exist_ok=True)

    print('Loading model...')
    extractor = AutoImageProcessor.from_pretrained(
        'ayoubkirouane/Segments-Sidewalk-SegFormer-B0')
    model = SegformerForSemanticSegmentation.from_pretrained(
        'ayoubkirouane/Segments-Sidewalk-SegFormer-B0')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()
    palette = get_palette(model)
    print(f'Running on {device}, {len(frames)} images')

    for i, img_path in enumerate(frames):
        fname = os.path.basename(img_path)
        out_path = os.path.join(args.output_dir, fname)

        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f'\nSkipping {fname} (load error: {e})')
            continue
        orig_w, orig_h = image.size

        inputs = extractor(images=image, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        upsampled = torch.nn.functional.interpolate(
            outputs.logits, size=(orig_h, orig_w),
            mode='bilinear', align_corners=False)
        seg_map = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

        seg_color = palette[seg_map]
        Image.fromarray(seg_color).save(out_path)

        if (i + 1) % 50 == 0 or (i + 1) == len(frames):
            print(f'  {i+1}/{len(frames)}')

    print(f'Saved frames to {args.output_dir}')


if __name__ == '__main__':
    main()
