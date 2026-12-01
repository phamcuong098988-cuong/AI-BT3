
from src.data_analysis import load_data
from src.svm_model import run_all_experiments


def main():

    print("LOADING DATASET...")

    df = load_data()

    print("\nSTARTING SVM EXPERIMENTS...")

    all_results, summary = run_all_experiments(df)


if __name__ == "__main__":
    main()
