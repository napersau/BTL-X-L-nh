from __future__ import annotations
import os, json, argparse, numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf
from tensorflow.keras import callbacks
from model_cnn import build_shapes_cnn
from utils.plots import plot_confusion_matrix
from utils.seed import set_global_seed

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'artifacts')
os.makedirs(ARTIFACT_DIR, exist_ok=True)

def get_callbacks(prefix: str):
    return [
        callbacks.EarlyStopping(monitor='val_accuracy', patience=4, restore_best_weights=True),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-5),
        callbacks.ModelCheckpoint(os.path.join(ARTIFACT_DIR, f"{prefix}_best.keras"), monitor='val_accuracy', save_best_only=True),
        callbacks.CSVLogger(os.path.join(ARTIFACT_DIR, f"{prefix}_history.csv"))
    ]

def load_dataset(npz_path: str):
    d = np.load(npz_path)
    X_train, y_train = d['X_train'], d['y_train']
    X_val, y_val = d['X_val'], d['y_val']
    X_test, y_test = d['X_test'], d['y_test']
    class_names = [str(x) for x in d['class_names'].tolist()]
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names

def main(args):
    set_global_seed(args.seed)
    (X_train, y_train), (X_val, y_val), (X_test, y_test), class_names = load_dataset(args.dataset)

    model = build_shapes_cnn(num_classes=len(class_names), use_augment=args.augment)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=args.lr),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=get_callbacks('shapes')
    )

    # Evaluate
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    y_pred = model.predict(X_test, batch_size=args.batch_size, verbose=0).argmax(axis=1)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)

    plot_confusion_matrix(cm, class_names, title='Shapes Confusion Matrix', save_path=os.path.join(ARTIFACT_DIR, 'shapes_confusion_matrix.png'))
    metrics = {
        'test_loss': float(test_loss),
        'test_accuracy': float(test_acc),
        'classification_report': report,
        'class_names': class_names
    }
    with open(os.path.join(ARTIFACT_DIR, 'shapes_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(f"Test accuracy: {test_acc:.4f}")
    print("Saved: artifacts/shapes_best.keras, shapes_confusion_matrix.png, shapes_metrics.json")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default=os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'shapes', 'dataset.npz'))
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--augment', action='store_true')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    main(args)
