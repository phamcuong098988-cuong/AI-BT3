
import pandas as pd


def load_data():

    file_path = "data/student-mat.csv"

    df = pd.read_csv(file_path, sep=";")

    return df


def analyze_data(df):

    print("\n========== DATASET INFORMATION ==========")

    print("Number of samples:", df.shape[0])
    print("Number of features:", df.shape[1])

    print("\n========== DATA TYPES ==========")

    print(df.dtypes)

    print("\n========== MISSING VALUES ==========")

    print(df.isnull().sum())

    print("\n========== FIRST 5 SAMPLES ==========")

    print(df.head())

    print("\n========== STATISTICAL DESCRIPTION ==========")

    print(df.describe(include="all"))


if __name__ == "__main__":

    df = load_data()

    analyze_data(df)
