
import pandas as pd

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
        balanced_accuracy_score

)

from src.preprocessing import (
    FEATURE_GROUPS,
    create_labels,
    get_features_by_group,
    build_preprocessor,
    create_folds
)


# =========================================================
# 1. KHAI BÁO THƯ MỤC LƯU KẾT QUẢ
# =========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

TABLE_DIR = ROOT_DIR / "results" / "tables"

# Thư mục lưu kết quả Grid Search của mô hình cân bằng lớp
GRID_DIR = TABLE_DIR / "grid_search_results_balanced"

TABLE_DIR.mkdir(parents=True, exist_ok=True)
GRID_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. KHAI BÁO KHÔNG GIAN THAM SỐ GRID SEARCH
# =========================================================

PARAM_GRID = {
    "svm__C": [0.01, 0.1, 1, 10, 100],

    "svm__gamma": [0.001, 0.01, 0.1, 1]
}


# =========================================================
# 3. XÂY DỰNG PIPELINE
# =========================================================


def build_svm_pipeline(group_name):

    preprocessor = build_preprocessor(group_name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),

        ("svm", SVC(
            kernel="rbf",
            class_weight="balanced",
            random_state=42
        ))
    ])

    return pipeline



# =========================================================
# 4. TẠO GRID SEARCH
# =========================================================


def build_grid_search(group_name):

    pipeline = build_svm_pipeline(group_name)

    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "f1_macro": "f1_macro",
        "balanced_accuracy": "balanced_accuracy"
    }

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=PARAM_GRID,
        scoring=scoring,

        # Chọn mô hình theo Macro F1
        refit="f1_macro",

        cv=inner_cv,
        n_jobs=2,
        verbose=0,
        return_train_score=False
    )

    return grid_search



# =========================================================
# 5. ĐÁNH GIÁ MÔ HÌNH TRÊN VALIDATION
# =========================================================


def evaluate_model(model, X_val, y_val):

    y_pred = model.predict(X_val)

    accuracy = accuracy_score(y_val, y_pred)

    # Các chỉ số với Pass là lớp dương (label = 1)
    precision = precision_score(
        y_val, y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val, y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val, y_pred,
        zero_division=0
    )

    # Các chỉ số tính cân bằng giữa Pass và Fail
    f1_macro = f1_score(
        y_val, y_pred,
        average="macro",
        zero_division=0
    )

    balanced_acc = balanced_accuracy_score(
        y_val, y_pred
    )

    tn, fp, fn, tp = confusion_matrix(
        y_val,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0
    )

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-score": f1,
        "F1-macro": f1_macro,
        "Balanced-accuracy": balanced_acc,
        "Specificity": specificity,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }



# =========================================================
# 6. HUẤN LUYỆN VÀ ĐÁNH GIÁ MỘT NHÓM ĐẶC TRƯNG
# =========================================================

def train_evaluate_group(df, group_name):

    print("\n" + "=" * 60)
    print(f"TRAINING GROUP: {group_name}")
    print("=" * 60)

    # Lấy đặc trưng và nhãn
    X = get_features_by_group(df, group_name)
    y = create_labels(df)

    # Chia 5 Fold bên ngoài
    folds = create_folds(
        X,
        y,
        n_splits=5,
        random_state=42
    )

    fold_results = []

    # Thực hiện lần lượt 5 Fold
    for fold in folds:

        fold_number = fold["fold"]

        X_train = fold["X_train"]
        X_val = fold["X_val"]

        y_train = fold["y_train"]
        y_val = fold["y_val"]

        print(f"\n----- OUTER FOLD {fold_number}/5 -----")

        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))

        # Tạo Grid Search
        grid_search = build_grid_search(group_name)

        # Tối ưu tham số chỉ trên tập Training
        grid_search.fit(X_train, y_train)

# Mô hình tốt nhất được chọn theo Macro F1 CV       
        best_model = grid_search.best_estimator_

        best_C = grid_search.best_params_["svm__C"]
        best_gamma = grid_search.best_params_["svm__gamma"]

        print("Best C:", best_C)
        print("Best gamma:", best_gamma)

        print(
    "Best inner CV Macro F1:",
    round(grid_search.best_score_, 4)
)

        # Đánh giá trên Validation bên ngoài
        metrics = evaluate_model(
            best_model,
            X_val,
            y_val
        )

        print("\nValidation metrics:")

        for metric_name, metric_value in metrics.items():
            print(f"{metric_name}: {metric_value}")

        # Lưu kết quả từng Fold
        result = {
    "Group": group_name,
    "Fold": fold_number,
    "Best_C": best_C,
    "Best_gamma": best_gamma,
    "Inner_CV_Macro_F1": grid_search.best_score_,
    **metrics
}

        fold_results.append(result)

        # Lưu toàn bộ 20 tổ hợp Grid Search
        cv_results = pd.DataFrame(grid_search.cv_results_)

        selected_columns = [
    "param_svm__C",
    "param_svm__gamma",
    "mean_test_accuracy",
    "mean_test_precision",
    "mean_test_recall",
    "mean_test_f1",
    "mean_test_f1_macro",
    "mean_test_balanced_accuracy",
    "rank_test_f1_macro"
]

        cv_results = cv_results[selected_columns]

        cv_results = cv_results.sort_values(
    "rank_test_f1_macro"
)

        grid_file = (
            GRID_DIR /
            f"{group_name.lower()}_fold_{fold_number}.csv"
        )

        cv_results.to_csv(
            grid_file,
            index=False,
            encoding="utf-8-sig"
        )

    return pd.DataFrame(fold_results)


# =========================================================
# 7. TỔNG HỢP KẾT QUẢ 5 FOLD
# =========================================================

def summarize_results(all_results):

    metric_columns = [
         "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "F1-macro",
    "Balanced-accuracy",
    "Specificity"
    ]

    summary = (
        all_results
        .groupby("Group")[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary_file = TABLE_DIR / "svm_group_summary_balanced.csv"

    summary.to_csv(
        summary_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n========== FINAL GROUP COMPARISON ==========")

    print(summary.to_string(index=False))

    print("\nSummary saved to:", summary_file)

    return summary


# =========================================================
# 8. CHẠY THỰC NGHIỆM CHO CẢ 4 NHÓM
# =========================================================

def run_all_experiments(df):

    all_group_results = []

    for group_name in FEATURE_GROUPS:

        group_results = train_evaluate_group(
            df,
            group_name
        )

        all_group_results.append(group_results)

    # Gộp kết quả của 4 nhóm
    all_results = pd.concat(
        all_group_results,
        ignore_index=True
    )

    # Lưu kết quả chi tiết
    detail_file = TABLE_DIR / "svm_fold_results_balanced.csv"

    all_results.to_csv(
        detail_file,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nDetailed results saved to:", detail_file)

    # Tổng hợp trung bình và độ lệch chuẩn
    summary = summarize_results(all_results)

    print("\n========== EXPERIMENT COMPLETED ==========")

    return all_results, summary
