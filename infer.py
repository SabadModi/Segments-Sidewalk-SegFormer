#!/usr/bin/env python3
"""Single-image inference with Segments-Sidewalk-SegFormer-B0."""
import argparse
import numpy as np
from PIL import Image
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation


FIXED_COLORS = {
    'flat-road':                (80,  80,  80),   # dark gray
    'flat-sidewalk':            (200, 200, 200),  # light gray
    'flat-crosswalk':           (255, 255, 255),  # white
    'flat-cyclinglane':         (0,   200,  80),  # green
    'flat-parkingdriveway':     (120, 120,  60),  # olive
    'flat-curb':                (160,  80,   0),  # brown
    'vehicle-car':              (0,   100, 255),  # blue
    'construction-building':    (180, 120,  60),  # tan
    'construction-door':        (255, 140,   0),  # orange
    'construction-wall':        (100,  60,  20),  # dark brown
    'construction-fenceguardrail': (255, 220, 0), # yellow
    'construction-stairs':      (160,   0, 160),  # purple
    'object-pole':              (0,   220, 220),  # cyan
    'object-trafficsign':       (255,   0,   0),  # red
    'nature-vegetation':        (0,   180,   0),  # bright green
    'sky':                      (135, 206, 235),  # sky blue
    'void-static':              (0,     0,   0),  # black
}


def get_palette(model):
    """Build an RGB palette from the model's id2label using fixed semantic colors."""
    n = len(model.config.id2label)
    palette = np.zeros((n, 3), dtype=np.uint8)
    for idx, label in model.config.id2label.items():
        palette[idx] = FIXED_COLORS.get(label, (128, 128, 128))
    return palette


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('image', help='path to input image')
    parser.add_argument('--out', default='output.png', help='output image path')
    parser.add_argument('--opacity', type=float, default=0.6,
                        help='overlay opacity for segmentation (0-1)')
    args = parser.parse_args()

    print('Loading model...')
    extractor = AutoImageProcessor.from_pretrained(
        'ayoubkirouane/Segments-Sidewalk-SegFormer-B0')
    model = SegformerForSemanticSegmentation.from_pretrained(
        'ayoubkirouane/Segments-Sidewalk-SegFormer-B0')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device).eval()
    print(f'Running on {device}')

    img_path = args.image.strip()
    print(f'Loading image: {img_path}')
    image = Image.open(img_path).convert('RGB')
    orig_w, orig_h = image.size

    inputs = extractor(images=image, return_tensors='pt')
    inputs = {k: v.to(device) for k, v in inputs.items()}

    print('Running inference...')
    with torch.no_grad():
        outputs = model(**inputs)

    # Upsample logits back to original image size
    logits = outputs.logits  # [1, num_classes, H/4, W/4]
    upsampled = torch.nn.functional.interpolate(
        logits, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
    seg_map = upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    # Print detected classes
    labels = model.config.id2label
    unique = np.unique(seg_map)
    print('Detected classes:')
    for uid in unique:
        print(f'  {uid}: {labels.get(uid, "unknown")}')

    # Colorize segmentation
    palette = get_palette(model)
    seg_color = palette[seg_map]  # [H, W, 3]

    # Overlay on original image
    orig_arr = np.array(image)
    overlay = (orig_arr * (1 - args.opacity) + seg_color * args.opacity).astype(np.uint8)

    # Save side-by-side: original | overlay
    combined = np.hstack([orig_arr, overlay])
    Image.fromarray(combined).save(args.out)
    print(f'Saved to {args.out}')

    # Print legend
    print('\nLegend:')
    for uid in unique:
        color = palette[uid].tolist()
        print(f'  {labels.get(uid, "unknown"):30s} RGB{tuple(color)}')


if __name__ == '__main__':
    main()
