from __future__ import annotations
import os, argparse, numpy as np, cv2, json
from tensorflow.keras import models

def load_and_preprocess(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')
    img = cv2.resize(img, (28, 28), interpolation=cv2.INTER_AREA)
    # auto invert if background dark
    if img.mean() > 127:
        img = 255 - img
    img = img.astype('float32')[..., None]  # H W 1
    return img

def main(args):
    model = models.load_model(args.model)
    x = load_and_preprocess(args.image)
    x = np.expand_dims(x, 0)  # batch
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    out = { 'prediction': pred, 'probs': {str(i): float(p) for i, p in enumerate(probs)} }
    print(json.dumps(out, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts', 'mnist_best.keras'))
    parser.add_argument('--image', type=str, required=True)
    args = parser.parse_args()
    main(args)
