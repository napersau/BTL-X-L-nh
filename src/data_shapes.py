from __future__ import annotations
import os, argparse, numpy as np, cv2, json
from typing import Tuple
from utils.seed import set_global_seed

LABELS = ['circle', 'rectangle', 'triangle']  # you can subset via CLI

def _draw_circle(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    r = rng.integers(int(min(h, w)*0.15), int(min(h, w)*0.35))
    cx = rng.integers(r+2, w-r-2)
    cy = rng.integers(r+2, h-r-2)
    cv2.circle(img, (int(cx), int(cy)), int(r), 255, -1)

def _rotate_points(pts: np.ndarray, center: Tuple[float, float], angle_deg: float) -> np.ndarray:
    angle = np.deg2rad(angle_deg)
    R = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle),  np.cos(angle)]])
    return (pts - center) @ R.T + center

def _draw_rectangle(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    bw = rng.integers(int(w*0.25), int(w*0.6))
    bh = rng.integers(int(h*0.25), int(h*0.6))
    cx = rng.integers(bw//2+2, w - bw//2 - 2)
    cy = rng.integers(bh//2+2, h - bh//2 - 2)
    rect = np.array([
        [cx - bw//2, cy - bh//2],
        [cx + bw//2, cy - bh//2],
        [cx + bw//2, cy + bh//2],
        [cx - bw//2, cy + bh//2],
    ], dtype=np.float32)
    angle = float(rng.uniform(-30, 30))
    rect = _rotate_points(rect, np.array([cx, cy]), angle).astype(np.int32)
    cv2.fillConvexPoly(img, rect, 255)

def _draw_triangle(img: np.ndarray, rng: np.random.Generator):
    h, w = img.shape[:2]
    size = rng.integers(int(min(h, w)*0.35), int(min(h, w)*0.65))
    cx = rng.integers(size//2+2, w - size//2 - 2)
    cy = rng.integers(size//2+2, h - size//2 - 2)
    pts = np.array([
        [cx, cy - size//2],
        [cx - size//2, cy + size//2],
        [cx + size//2, cy + size//2],
    ], dtype=np.float32)
    angle = float(rng.uniform(-30, 30))
    pts = _rotate_points(pts, np.array([cx, cy]), angle).astype(np.int32)
    cv2.fillConvexPoly(img, pts, 255)

DRAW_FN = {
    'circle': _draw_circle,
    'rectangle': _draw_rectangle,
    'triangle': _draw_triangle,
}

def generate_sample(img_size: int, label: str, rng: np.random.Generator, noise: bool = True) -> np.ndarray:
    img = np.zeros((img_size, img_size), dtype=np.uint8)
    # optional background noise
    if rng.random() < 0.3:
        img = (rng.normal(loc=10, scale=10, size=img.shape)).clip(0, 255).astype(np.uint8)
    # draw shape
    DRAW_FN[label](img, rng)
    # blur/erosion variations
    if rng.random() < 0.5:
        k = int(rng.integers(1, 3))*2+1
        img = cv2.GaussianBlur(img, (k, k), sigmaX=0)
    if noise and rng.random() < 0.4:
        # salt & pepper
        sp = int(0.01 * img.size)
        coords = (rng.integers(0, img.shape[0], sp), rng.integers(0, img.shape[1], sp))
        img[coords] = 255
    return img

def main(args):
    set_global_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(out_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    classes = args.classes
    for c in classes:
        if c not in LABELS:
            raise ValueError(f"Unsupported class '{c}'. Supported: {LABELS}")

    X, y = [], []
    for idx, cls in enumerate(classes):
        for i in range(args.count):
            img = generate_sample(args.img_size, cls, rng)
            X.append(img)
            y.append(idx)
            cv2.imwrite(os.path.join(images_dir, f"{cls}_{i:05d}.png"), img)

    X = np.array(X, dtype=np.uint8)[..., None]  # H W 1
    y = np.array(y, dtype=np.int64)

    # train/val/test split 80/10/10
    n = len(X)
    idxs = rng.permutation(n)
    X, y = X[idxs], y[idxs]
    n_train = int(0.8*n)
    n_val = int(0.1*n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train+n_val], y[n_train:n_train+n_val]
    X_test, y_test = X[n_train+n_val:], y[n_train+n_val:]

    np.savez_compressed(os.path.join(out_dir, 'dataset.npz'),
                        X_train=X_train, y_train=y_train,
                        X_val=X_val, y_val=y_val,
                        X_test=X_test, y_test=y_test,
                        class_names=np.array(classes))

    with open(os.path.join(out_dir, 'labels.json'), 'w') as f:
        json.dump({i: c for i, c in enumerate(classes)}, f, indent=2)

    print(f"Saved images to: {images_dir}")
    print(f"Saved dataset to: {os.path.join(out_dir, 'dataset.npz')}")
    print(f"Classes: {classes}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'shapes'))
    parser.add_argument('--count', type=int, default=2000, help='Number of samples per class')
    parser.add_argument('--img-size', type=int, default=64)
    parser.add_argument('--classes', nargs='+', default=['circle', 'rectangle', 'triangle'])
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args)
