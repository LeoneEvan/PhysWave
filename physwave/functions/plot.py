"""
Plotting utilities - nearly identical to PyTorch version.
Uses Agg backend for headless rendering.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


def show_train_history(
    history: dict[str, list[float]],
    train_key: str,
    val_key: str,
    save_path: str | None = None,
):
    plt.figure(figsize=(10, 6))
    plt.plot(history[train_key], label="Train")
    plt.plot(history[val_key], label="Validation")
    plt.title(f"Training History - {train_key}")
    plt.ylabel(train_key)
    plt.xlabel("Epoch")
    plt.legend(loc="best")
    plt.grid(True, alpha=0.3)

    filename = save_path or f"{train_key}_history.png"
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"已保存: {filename}")
    plt.close()


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str = "Confusion Matrix",
    labels: list[str] | None = None,
    save_path: str | None = None,
    cmap=plt.cm.Blues,
):
    plt.figure(figsize=(10, 8))

    if labels is None:
        labels = [str(i) for i in range(cm.shape[0])]

    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
    cm_norm = np.nan_to_num(cm_norm)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2%",
        xticklabels=labels, yticklabels=labels,
        cmap=cmap, square=True, cbar=True,
    )
    plt.title(title)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()

    filename = save_path or f'{title.replace(" ", "_")}.png'
    plt.savefig(filename, dpi=150, bbox_inches="tight")
    print(f"已保存: {filename}")
    plt.close()
