from __future__ import annotations
import os, json, argparse, numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import models
from utils.plots import plot_confusion_matrix

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')

def load_dataset(npz_path: str):
    d = np.load(npz_path)
    X_test, y_test = d['X_test'], d['y_test']
    class_names = [str(x) for x in d['class_names'].tolist()]
    return (X_test, y_test), class_names

def main(args):
    (X_test, y_test), class_names = load_dataset(args.dataset)
    model_path = args.model or os.path.join(ARTIFACT_DIR, 'shapes_best.keras')
    model = models.load_model(model_path)

    y_pred = model.predict(X_test, batch_size=256, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)

    plot_confusion_matrix(cm, class_names, title='Shapes Confusion Matrix', save_path=os.path.join(ARTIFACT_DIR, 'shapes_confusion_matrix.png'))
    with open(os.path.join(ARTIFACT_DIR, 'shapes_metrics.json'), 'w') as f:
        json.dump({'classification_report': report}, f, indent=2)

    print('Evaluation complete. Artifacts updated.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'shapes', 'dataset.npz'))
    parser.add_argument('--model', type=str, default=None)
    args = parser.parse_args()
    main(args)
