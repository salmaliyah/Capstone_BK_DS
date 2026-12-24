"""Gambar confusion matrix dari hasil data uji yang tersimpan di model.joblib."""
import io

import numpy as np
from matplotlib.figure import Figure


def confusion_png(matrix):
    cm = np.array(matrix)                        # [[TN, FP], [FN, TP]]
    share = cm / cm.sum(axis=1, keepdims=True)   # persentase per kelas aktual
    fig = Figure(figsize=(6, 4.8), dpi=150)
    ax = fig.subplots()
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    names = [["True Negative", "False Positive"], ["False Negative", "True Positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]:,}\n({share[i, j]:.1%})", ha="center", va="center",
                    fontsize=11, color="white" if share[i, j] > 0.5 else "#14203F")
    ax.set_xticks([0, 1], ["No Return", "Return"])
    ax.set_yticks([0, 1], ["No Return", "Return"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix: Tuned Voting Classifier (test set)", fontsize=11, pad=12)
    fig.colorbar(image, ax=ax, label="Share of actual class")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    return buffer.getvalue()
