"""Plot utilities (matplotlib only)."""
from __future__ import annotations
import itertools
import numpy as np
import matplotlib.pyplot as plt

def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, save_path: str) -> None:
    """Plot and save a confusion matrix.
    Rules: one plot per figure, no style/color forcing beyond default.
    """
    fig = plt.figure(figsize=(6, 5))
    ax = fig.add_subplot(111)
    im = ax.imshow(cm, interpolation='nearest')
    ax.set_title(title)
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names)
    fmt = 'd'
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], fmt),
                ha="center", va="center",
                fontsize=9)
    ax.set_ylabel('True label')
    ax.set_xlabel('Predicted label')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
