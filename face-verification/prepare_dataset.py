"""Create the Dataset folder that main.ipynb and 2.ipynb read.

Layout (one folder per person, .jpg files inside):

    Dataset/
        Colin Powell/Colin_Powell_0001.jpg
        George W Bush/George_W_Bush_0001.jpg
        ...

This script downloads the public "Labeled Faces in the Wild" (LFW) set through
scikit-learn and writes a small slice of it in that layout. To use your own images instead,
skip this script and build the same layout yourself: Dataset/<person name>/<any name>.jpg.

    python prepare_dataset.py                      # 5 people, up to 60 photos each
    python prepare_dataset.py --per-person 100
"""
import argparse
import os

import numpy as np
from PIL import Image
from sklearn.datasets import fetch_lfw_people

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="Dataset", help="output folder (default: Dataset)")
parser.add_argument("--min-photos", type=int, default=100,
                    help="only use people with at least this many photos in LFW")
parser.add_argument("--per-person", type=int, default=60, help="photos to keep per person")
args = parser.parse_args()

lfw = fetch_lfw_people(min_faces_per_person=args.min_photos, resize=1.0, color=True)
rng = np.random.RandomState(0)

total = 0
for idx, name in enumerate(lfw.target_names):
    folder = os.path.join(args.out, name)
    os.makedirs(folder, exist_ok=True)
    picks = np.where(lfw.target == idx)[0]
    picks = rng.permutation(picks)[: args.per_person]
    for n, i in enumerate(picks, 1):
        pixels = lfw.images[i]
        if pixels.max() <= 1.0:  # older scikit-learn versions return floats in 0..1
            pixels = pixels * 255
        img = Image.fromarray(pixels.astype("uint8"))
        img.save(os.path.join(folder, f"{name.replace(' ', '_')}_{n:04d}.jpg"), quality=95)
        total += 1
    print(f"{name}: {len(picks)} photos")
print(f"Wrote {total} photos to {args.out}/")
