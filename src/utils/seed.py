"""Utility for reproducibility across runs."""
from __future__ import annotations
import os, random, numpy as np, tensorflow as tf

def set_global_seed(seed: int = 42) -> None:
    """Set seeds for Python, NumPy, and TensorFlow.
    Args:
        seed: Random seed value.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        tf.random.set_seed(seed)
    except Exception:
        pass
