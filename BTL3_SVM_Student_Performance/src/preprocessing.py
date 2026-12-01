
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler


# =========================================================
# 1. KHAI BÁO 4 NHÓM ĐẶC TRƯNG THEO ĐỀ BÀI
# =========================================================

FEATURE_GROUPS = {
    "Study": [
        "studytime", "failures", "schoolsup", "famsup",
        "paid", "higher", "internet", "absences"
    ],

    "Lifestyle": [
        "freetime", "goout", "Dalc", "Walc",
        "health", "activities"
    ],

    "Family": [
        "Medu", "Fedu", "Mjob", "Fjob",
        "famsize", "Pstatus"
    ],

    "Relationship": [
        "romantic", "famrel", "guardian"
    ]
}


# =========================================================
# 2. PHÂN LOẠI BIẾN SỐ VÀ BIẾN PHÂN LOẠI
# =========================================================

NUMERIC_FEATURES = {
    "Study": [
        "studytime", "failures", "absences"
    ],

    "Lifestyle": [
        "freetime", "goout", "Dalc", "Walc", "health"
    ],

    "Family": [
        "Medu", "Fedu"
    ],

    "Relationship": [
        "famrel"
    ]
}


CATEGORICAL_FEATURES = {
    "Study": [
        "schoolsup", "famsup", "paid", "higher", "internet"
    ],

    "Lifestyle": [
        "activities"
    ],

    "Family": [
        "Mjob", "Fjob", "famsize", "Pstatus"
    ],

    "Relationship": [
        "romantic", "guardian"
    ]
}


# =========================================================
# 3. TẠO NHÃN PASS / FAIL
# =========================================================

def create_labels(df):
    """
    Gán nhãn dựa trên điểm G3:
    G3 >= 10: Pass (1)
    G3 < 10 : Fail (0)
    """

    y = (df["G3"] >= 10).astype(int)

    return y


# =========================================================
# 4. TÁCH ĐẶC TRƯNG THEO TỪNG NHÓM
# =========================================================

def get_features_by_group(df, group_name):

    if group_name not in FEATURE_GROUPS:
        raise ValueError(
            f"Không tồn tại nhóm đặc trưng: {group_name}"
        )

    features = FEATURE_GROUPS[group_name]

    X = df[features].copy()

    return X


# =========================================================
# 5. XÂY DỰNG BỘ TIỀN XỬ LÝ
# =========================================================

def build_preprocessor(group_name):
    """
    Biến phân loại:
        One-Hot Encoding

    Biến số:
        Min-Max Scaling

    ColumnTransformer chỉ được fit trên tập train
    thông qua Pipeline của mô hình.
    """

    if group_name not in FEATURE_GROUPS:
        raise ValueError(
            f"Không tồn tại nhóm đặc trưng: {group_name}"
        )

    numeric_features = NUMERIC_FEATURES[group_name]
    categorical_features = CATEGORICAL_FEATURES[group_name]

    transformers = []

    # Chuẩn hóa biến số
    if numeric_features:
        transformers.append(
            (
                "numeric",
                MinMaxScaler(),
                numeric_features
            )
        )

    # Mã hóa biến phân loại
    if categorical_features:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )

    return preprocessor


# =========================================================
# 6. CHIA DỮ LIỆU THÀNH 5 FOLD
# =========================================================

def create_folds(X, y, n_splits=5, random_state=42):
    """
    Chia dữ liệu thành 5 Fold.

    Mỗi lần:
        - 1 Fold làm validation.
        - 4 Fold còn lại làm training.

    StratifiedKFold giúp duy trì tỷ lệ Pass/Fail
    tương đối đồng đều giữa các Fold.
    """

    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state
    )

    folds = []

    for fold_number, (train_idx, val_idx) in enumerate(
        skf.split(X, y), start=1
    ):

        X_train = X.iloc[train_idx]
        X_val = X.iloc[val_idx]

        y_train = y.iloc[train_idx]
        y_val = y.iloc[val_idx]

        folds.append({
            "fold": fold_number,
            "X_train": X_train,
            "X_val": X_val,
            "y_train": y_train,
            "y_val": y_val
        })

    return folds


# =========================================================
# 7. KIỂM TRA PHÂN CHIA 5 FOLD
# =========================================================

def display_fold_information(folds):

    print("\n========== 5-FOLD DATA DISTRIBUTION ==========")

    for fold in folds:

        fold_number = fold["fold"]

        X_train = fold["X_train"]
        X_val = fold["X_val"]

        y_train = fold["y_train"]
        y_val = fold["y_val"]

        print(f"\nFOLD {fold_number}")

        print("Training samples:", len(X_train))
        print("Validation samples:", len(X_val))

        print(
            "Training - Pass:",
            int((y_train == 1).sum()),
            "| Fail:",
            int((y_train == 0).sum())
        )

        print(
            "Validation - Pass:",
            int((y_val == 1).sum()),
            "| Fail:",
            int((y_val == 0).sum())
        )


# =========================================================
# 8. KIỂM TRA TIỀN XỬ LÝ CHO 4 NHÓM
# =========================================================

def test_preprocessing(df):

    y = create_labels(df)

    print("\n========== PREPROCESSING TEST ==========")

    for group_name in FEATURE_GROUPS:

        print(f"\nGROUP: {group_name}")

        X = get_features_by_group(df, group_name)

        preprocessor = build_preprocessor(group_name)

        folds = create_folds(X, y)

        display_fold_information(folds)

        # Thử fit trên Fold 1 training và transform validation
        first_fold = folds[0]

        X_train_processed = preprocessor.fit_transform(
            first_fold["X_train"]
        )

        X_val_processed = preprocessor.transform(
            first_fold["X_val"]
        )

        print(
            "Processed training shape:",
            X_train_processed.shape
        )

        print(
            "Processed validation shape:",
            X_val_processed.shape
        )

    print("\nPreprocessing test completed successfully!")
