from __future__ import annotations
import os, json, argparse, numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import callbacks, datasets
from utils.seed import set_global_seed
from utils.plots import plot_confusion_matrix
from model_cnn import build_mnist_cnn

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def get_callbacks(prefix: str):
    return [
        callbacks.EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5),
        callbacks.ModelCheckpoint(os.path.join(ARTIFACT_DIR, f"{prefix}_best.keras"), monitor='val_accuracy', save_best_only=True),
        callbacks.CSVLogger(os.path.join(ARTIFACT_DIR, f"{prefix}_history.csv"))
    ]

def main(args):
    set_global_seed(args.seed)

    (x_train, y_train), (x_test, y_test) = datasets.mnist.load_data()
    # model contains Rescaling, keep raw 0..255
    x_train = np.expand_dims(x_train, -1)
    x_test  = np.expand_dims(x_test, -1)

    model = build_mnist_cnn(use_augment=args.augment)

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    history = model.fit(
        x_train, y_train,
        epochs=args.epochs,
        batch_size=args.batch_size,
        validation_split=0.1,
        callbacks=get_callbacks('mnist')
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)

    # Predictions & reports
    y_pred = np.argmax(model.predict(x_test, batch_size=args.batch_size, verbose=0), axis=1)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)

    # Save artifacts
    plot_confusion_matrix(cm, [str(i) for i in range(10)], title='MNIST Confusion Matrix', save_path=os.path.join(ARTIFACT_DIR, 'mnist_confusion_matrix.png'))
    metrics = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'classification_report': report
    }
    with open(os.path.join(ARTIFACT_DIR, 'mnist_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Test accuracy: {test_acc:.4f}")
    print("Saved: artifacts/mnist_best.keras, mnist_confusion_matrix.png, mnist_metrics.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args)
