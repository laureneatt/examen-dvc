import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
import os
import argparse

def main(x_train_path, x_test_path, out_dir, scaler_path=None):
    os.makedirs(out_dir, exist_ok=True)

    # lecture CSV
    X_train = pd.read_csv(x_train_path, parse_dates=['date'])
    X_test = pd.read_csv(x_test_path, parse_dates=['date'])

    # garder uniquement les colonnes numériques pour la normalisation
    numeric_cols = X_train.select_dtypes(include=['float64', 'int64']).columns
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train[numeric_cols]), columns=numeric_cols)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test[numeric_cols]), columns=numeric_cols)

    # ré-ajouter la colonne date
    if 'date' in X_train.columns:
        X_train_scaled['date'] = X_train['date'].values
        X_test_scaled['date'] = X_test['date'].values

    # sauvegarde
    X_train_scaled.to_csv(f"{out_dir}/X_train_scaled.csv", index=False)
    X_test_scaled.to_csv(f"{out_dir}/X_test_scaled.csv", index=False)

    # sauvegarde du scaler 
    if scaler_path:
        joblib.dump(scaler, scaler_path)

    print("Normalization done. Scaled files saved to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x-train", required=True)
    parser.add_argument("--x-test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--scaler-path", default=None)
    args = parser.parse_args()
    main(args.x_train, args.x_test, args.out, args.scaler_path)

