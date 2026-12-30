"""Step 3a demo: detect ORB keypoints on one rectified cam0 image and visualise them.
Usage: python scripts/step3a_orb_demo.py --data /path/to/VIO_Homework1_Data
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vio.dataset_reader import DatasetReader  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--frame", type=int, default=300)
ap.add_argument("--out", default="results/step3")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

ds = DatasetReader(args.data)
img = ds.load_image(args.frame, cam=0, rectified=True)

orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8, fastThreshold=20)
kps, des = orb.detectAndCompute(img, None)

print(f"keypoints: {len(kps)}")
print(f"descriptor array: shape {des.shape}, dtype {des.dtype}  -> {des.shape[1]*8} bits per keypoint")
levels = np.bincount([k.octave for k in kps])
print("keypoints per pyramid level:", levels.tolist())
k0 = kps[0]
print(f"example keypoint: pos=({k0.pt[0]:.1f},{k0.pt[1]:.1f}) size={k0.size:.1f} "
      f"angle={k0.angle:.1f} deg level={k0.octave} response={k0.response:.5f}")
print("its descriptor bits (first 64):", "".join(f"{b:08b}" for b in des[0][:8]))
d01 = int(np.unpackbits(np.bitwise_xor(des[0], des[1])).sum())
print(f"Hamming distance between descriptor 0 and 1: {d01} / 256")

vis = cv2.drawKeypoints(img, kps, None, color=(0, 255, 0), flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
cv2.imwrite(os.path.join(args.out, "orb_keypoints.png"), vis)
print(f"saved {args.out}/orb_keypoints.png")
