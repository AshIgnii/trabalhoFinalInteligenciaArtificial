import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def evaluate(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    model_name: str,
) -> dict:
    print("\n" + "=" * 60)
    print(f"Avaliação — {model_name}")
    print("=" * 60)

    accuracy = accuracy_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    auc_roc = roc_auc_score(y_true, y_score)
    cm = confusion_matrix(y_true, y_pred)

    print(f"Accuracy : {accuracy:.6f}")
    print(f"Recall   : {recall:.6f}")
    print(f"AUC-ROC  : {auc_roc:.6f}")
    print("\nMatriz de Confusão:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=["Normal", "Fraude"], digits=4))

    _plot_confusion_matrix(cm, model_name)
    _plot_roc_curve(y_true, y_score, auc_roc, model_name)

    return {
        "model": model_name,
        "accuracy": accuracy,
        "recall": recall,
        "auc_roc": auc_roc,
    }


def compare_models(results: list[dict]) -> None:
    print("\n" + "=" * 60)
    print("Comparação dos Modelos")
    print("=" * 60)

    df = pd.DataFrame(results).set_index("model")
    print(df.to_string(float_format=lambda v: f"{v:.6f}"))


def _plot_confusion_matrix(cm: np.ndarray, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Normal", "Fraude"])
    ax.set_yticklabels(["Normal", "Fraude"])
    ax.set_xlabel("Predito")
    ax.set_ylabel("Real")
    ax.set_title(f"Matriz de Confusão — {model_name}")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")

    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.show()


def _plot_roc_curve(y_true: pd.Series, y_score: np.ndarray, auc: float, model_name: str) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color="crimson", label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"Curva ROC — {model_name}")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.show()
