
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# =====================================================
# 1. KHAI BÁO ĐƯỜNG DẪN
# =====================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

TABLE_DIR = ROOT_DIR / "results" / "tables"
FIGURE_DIR = ROOT_DIR / "results" / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = TABLE_DIR / "svm_group_summary_balanced.csv"
DETAIL_FILE = TABLE_DIR / "svm_fold_results_balanced.csv"

# Thứ tự nhóm đặc trưng
GROUP_ORDER = [
    "Study",
    "Lifestyle",
    "Family",
    "Relationship"
]

# =====================================================
# 2. ĐỌC KẾT QUẢ
# =====================================================

def load_results():

    if not SUMMARY_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {SUMMARY_FILE}"
        )

    if not DETAIL_FILE.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file: {DETAIL_FILE}"
        )

    summary = pd.read_csv(SUMMARY_FILE)
    detail = pd.read_csv(DETAIL_FILE)

    summary = summary.set_index("Group").loc[GROUP_ORDER].reset_index()

    print("\n========== LOADED RESULTS ==========")
    print(summary.to_string(index=False))

    return summary, detail


# =====================================================
# 3. BIỂU ĐỒ SO SÁNH 4 CHỈ SỐ
# =====================================================

def plot_main_metrics(summary):

    metrics = [
        ("Accuracy", "Accuracy_std"),
        ("Precision", "Precision_std"),
        ("Recall", "Recall_std"),
        ("F1-score", "F1-score_std")
    ]

    x = np.arange(len(GROUP_ORDER))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, (metric, std_metric) in enumerate(metrics):

        values = summary[f"{metric}_mean"].values * 100
        errors = summary[f"{std_metric}"].values * 100

        offset = (i - 1.5) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=4,
            label=metric
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_title(
        "Comparison of SVM Performance Metrics",
        fontsize=14
    )

    ax.set_xlabel("Feature Groups")
    ax.set_ylabel("Score (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_ORDER)

    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    output = FIGURE_DIR / "fig_svm_main_metrics.png"

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output)


# =====================================================
# 4. BIỂU ĐỒ MACRO F1, BALANCED ACCURACY, SPECIFICITY
# =====================================================

def plot_balanced_metrics(summary):

    metrics = [
        ("F1-macro", "F1-macro_std"),
        ("Balanced-accuracy", "Balanced-accuracy_std"),
        ("Specificity", "Specificity_std")
    ]

    x = np.arange(len(GROUP_ORDER))
    width = 0.23

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, (metric, std_metric) in enumerate(metrics):

        values = summary[f"{metric}_mean"].values * 100
        errors = summary[f"{std_metric}"].values * 100

        offset = (i - 1) * width

        bars = ax.bar(
            x + offset,
            values,
            width,
            yerr=errors,
            capsize=4,
            label=metric
        )

        ax.bar_label(
            bars,
            fmt="%.1f",
            padding=3,
            fontsize=8
        )

    ax.set_title(
        "Balanced Classification Performance",
        fontsize=14
    )

    ax.set_xlabel("Feature Groups")
    ax.set_ylabel("Score (%)")

    ax.set_xticks(x)
    ax.set_xticklabels(GROUP_ORDER)

    ax.set_ylim(0, 100)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()

    output = FIGURE_DIR / "fig_svm_balanced_metrics.png"

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", output)


# =====================================================
# 5. CONFUSION MATRIX CỦA NHÓM STUDY
# =====================================================

def plot_study_confusion_matrix(detail):

    study = detail[
        detail["Group"] == "Study"
    ]

    if len(study) != 5:
        raise ValueError(
            "Cần có đủ 5 Fold của nhóm Study."
        )

    # Cộng kết quả của 5 Fold
    TN = int(study["TN"].sum())
    FP = int(study["FP"].sum())
    FN = int(study["FN"].sum())
    TP = int(study["TP"].sum())

    # Hàng: nhãn thực tế
    # Cột: nhãn dự đoán
    cm = np.array([
        [TN, FP],
        [FN, TP]
    ])

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(cm)

    ax.set_title(
        "Confusion Matrix - Study Feature Group",
        fontsize=14
    )

    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("Actual Label")

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])

    ax.set_xticklabels(["Fail", "Pass"])
    ax.set_yticklabels(["Fail", "Pass"])

    # Hiển thị số lượng mẫu trong từng ô
    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=16
            )

    fig.colorbar(image, ax=ax, label="Number of Samples")

    plt.tight_layout()

    output = FIGURE_DIR / "fig_confusion_matrix_study.png"

    plt.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\n========== STUDY CONFUSION MATRIX ==========")
    print(cm)

    print("TN:", TN)
    print("FP:", FP)
    print("FN:", FN)
    print("TP:", TP)

    print("Saved:", output)


# =====================================================
# 6. CHƯƠNG TRÌNH CHÍNH
# =====================================================

def main():

    print("STARTING VISUALIZATION...")

    summary, detail = load_results()

    plot_main_metrics(summary)

    plot_balanced_metrics(summary)

    plot_study_confusion_matrix(detail)

    print("\nALL FIGURES GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
