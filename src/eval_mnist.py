from __future__ import annotations
import os, json, argparse, numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import datasets, models
from utils.plots import plot_confusion_matrix

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')

def main(args):
    # Load data & model
    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    x_test = x_test[..., None]
    model_path = args.model or os.path.join(ARTIFACT_DIR, 'mnist_best.keras')
    model = models.load_model(model_path)

    # Predict & metrics
    y_pred = model.predict(x_test, batch_size=256, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    plot_confusion_matrix(cm, [str(i) for i in range(10)], title='MNIST Confusion Matrix', save_path=os.path.join(ARTIFACT_DIR, 'mnist_confusion_matrix.png'))
    metrics = {
        'classification_report': report
    }
    with open(os.path.join(ARTIFACT_DIR, 'mnist_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print('Evaluation complete. Artifacts updated in artifacts/.')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None, help='Path to .keras model')
    args = parser.parse_args()
    main(args)
