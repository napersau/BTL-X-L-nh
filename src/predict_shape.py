from __future__ import annotations
import os, argparse, numpy as np, cv2, json
from tensorflow.keras import models

def load_and_preprocess(image_path: str, img_size: int = 64) -> np.ndarray:
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f'Cannot read image: {image_path}')
    img = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    return img.astype('float32')[..., None]

def main(args):
    model = models.load_model(args.model)
    x = load_and_preprocess(args.image, args.img_size)
    x = np.expand_dims(x, 0)
    probs = model.predict(x, verbose=0)[0]
    pred = int(np.argmax(probs))
    # read label map if exists
    labels_path = os.path.join(os.path.dirname(os.path.dirname(args.model)), 'data', 'shapes', 'labels.json')
    if os.path.exists(labels_path):
        import json as _json
        labels = _json.load(open(labels_path))
        label = labels.get(str(pred), str(pred))
    else:
        label = str(pred)
    print(json.dumps({'prediction': label, 'probs': {str(i): float(p) for i, p in enumerate(probs)}}, indent=2))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts', 'shapes_best.keras'))
    parser.add_argument('--image', type=str, required=True)
    parser.add_argument('--img-size', type=int, default=64)
    args = parser.parse_args()
    main(args)
