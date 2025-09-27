import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
import os

def main(raw_path, out_dir, test_size=0.2, random_state=42):
    os.makedirs(out_dir, exist_ok=True)
    df = pd.read_csv(raw_path)
    X = df.iloc[:, :-1]  # toutes les colonnes sauf la dernière
    y = df.iloc[:, -1]   # dernière colonne = target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=float(test_size), random_state=int(random_state)
    )
    X_train.to_csv(f"{out_dir}/X_train.csv", index=False)
    X_test.to_csv(f"{out_dir}/X_test.csv", index=False)
    y_train.to_csv(f"{out_dir}/y_train.csv", index=False, header=True)
    y_test.to_csv(f"{out_dir}/y_test.csv", index=False, header=True)
    print("Split done. Files saved to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", required=True, help="path to raw csv")
    parser.add_argument("--out", required=True, help="output folder for processed splits")
    parser.add_argument("--test-size", default=0.2)
    parser.add_argument("--random-state", default=42)
    args = parser.parse_args()
    main(args.raw, args.out, args.test_size, args.random_state)
