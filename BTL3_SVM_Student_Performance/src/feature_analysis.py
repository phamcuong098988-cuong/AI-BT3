
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from scipy.stats import chi2_contingency


# ==========================================
# 1. KHAI BAO DUONG DAN
# ==========================================

ROOT_DIR = Path(__file__).resolve().parent.parent

FIGURE_DIR = ROOT_DIR / "results" / "figures"
TABLE_DIR = ROOT_DIR / "results" / "tables"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. CHIA 4 NHOM FEATURE
# ==========================================

feature_groups = {

    "Study": [
        "studytime", "failures", "schoolsup",
        "famsup", "paid", "higher",
        "internet", "absences"
    ],

    "Lifestyle": [
        "freetime", "goout", "Dalc",
        "Walc", "health", "activities"
    ],

    "Family": [
        "Medu", "Fedu", "Mjob",
        "Fjob", "famsize", "Pstatus"
    ],

    "Relationship": [
        "romantic", "famrel", "guardian"
    ]
}


# ==========================================
# 3. PHAN LOAI FEATURE
# ==========================================

categorical_features = [
    "schoolsup", "famsup", "paid", "higher",
    "internet", "activities", "Mjob", "Fjob",
    "famsize", "Pstatus", "romantic", "guardian"
]

numeric_features = [
    "studytime", "failures", "absences",
    "freetime", "goout", "Dalc", "Walc",
    "health", "Medu", "Fedu", "famrel"
]


# ==========================================
# 4. TAO NHAN PASS / FAIL
# ==========================================

def create_label(df):

    df = df.copy()

    df["label"] = (df["G3"] >= 10).astype(int)

    df["label_name"] = df["label"].map({
        0: "Fail",
        1: "Pass"
    })

    return df


# ==========================================
# 5. THONG KE 4 NHOM FEATURE
# ==========================================

def analyze_feature_groups():

    print("\n========== FOUR FEATURE GROUPS ==========")

    for group, features in feature_groups.items():

        print(f"\n{group}: {len(features)} features")

        for feature in features:
            print("-", feature)


# ==========================================
# 6. PHAN BO NHAN
# ==========================================

def analyze_label(df):

    print("\n========== LABEL DISTRIBUTION ==========")

    counts = df["label_name"].value_counts()

    print(counts)

    percentages = df["label_name"].value_counts(
        normalize=True
    ) * 100

    print("\nPercentage:")
    print(percentages)

    # Luu bang
    label_table = pd.DataFrame({
        "Count": counts,
        "Percentage (%)": percentages
    })

    label_table.to_csv(
        TABLE_DIR / "label_distribution.csv",
        encoding="utf-8-sig"
    )

    # Ve bieu do
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="label_name",
        hue="label_name",
        order=["Fail", "Pass"],
        palette="Set2",
        legend=False
    )

    plt.title("Distribution of Pass and Fail Students")
    plt.xlabel("Academic Result")
    plt.ylabel("Number of Students")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "label_distribution.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 7. CHI-SQUARE TEST
# ==========================================

def chi_square_analysis(df):

    print("\n========== CHI-SQUARE TEST ==========")

    results = []

    for feature in categorical_features:

        contingency_table = pd.crosstab(
            df[feature],
            df["label"]
        )

        chi2, p_value, dof, expected = (
            chi2_contingency(contingency_table)
        )

        conclusion = (
            "Statistically significant"
            if p_value < 0.05
            else "Not statistically significant"
        )

        results.append({
            "Feature": feature,
            "Chi-square": chi2,
            "P-value": p_value,
            "DOF": dof,
            "Conclusion": conclusion
        })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values("P-value")

    print(result_df.to_string(index=False))

    result_df.to_csv(
        TABLE_DIR / "chi_square_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result_df


# ==========================================
# 8. SPEARMAN CORRELATION
# ==========================================

def correlation_analysis(df):

    print("\n========== SPEARMAN CORRELATION ==========")

    results = []

    for feature in numeric_features:

        correlation = df[feature].corr(
            df["label"],
            method="spearman"
        )

        results.append({
            "Feature": feature,
            "Spearman correlation": correlation
        })

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        "Spearman correlation",
        ascending=False
    )

    print(result_df.to_string(index=False))

    result_df.to_csv(
        TABLE_DIR / "correlation_results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    return result_df


# ==========================================
# 9. VE BOXPLOT
# ==========================================

def plot_numeric_features(df):

    fig, axes = plt.subplots(
        4, 3,
        figsize=(15, 16)
    )

    axes = axes.flatten()

    for i, feature in enumerate(numeric_features):

        sns.boxplot(
            data=df,
            x="label_name",
            y=feature,
            hue="label_name",
            order=["Fail", "Pass"],
            palette="Set2",
            legend=False,
            ax=axes[i]
        )

        axes[i].set_title(
            f"{feature} vs Academic Result"
        )

        axes[i].set_xlabel("Academic Result")

        axes[i].set_ylabel(feature)

    # An o cuoi
    axes[-1].axis("off")

    plt.suptitle(
        "Numeric Features and Academic Result",
        fontsize=16
    )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "numeric_features_boxplot.png",
        dpi=300
    )

    plt.close()


# ==========================================
# 10. CHUONG TRINH PHAN TICH TONG HOP
# ==========================================

def analyze_features(df):

    df = create_label(df)

    analyze_feature_groups()

    analyze_label(df)

    chi_square_analysis(df)

    correlation_analysis(df)

    plot_numeric_features(df)

    print("\nAnalysis completed successfully!")

    print("Results saved in:", TABLE_DIR)

    print("Figures saved in:", FIGURE_DIR)

    return df
