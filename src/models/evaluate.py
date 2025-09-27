# src/models/evaluate.py
import argparse
import pandas as pd
import joblib
import json
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import os

def main(x_test_path, y_test_path, model_pkl, out_pred_csv, out_scores_json):
    # Lire les données
    X_test = pd.read_csv(x_test_path)
    y_test = pd.read_csv(y_test_path).squeeze()

    # Garder uniquement les colonnes numériques
    X_test = X_test.select_dtypes(include=['float64', 'int64'])

    # Charger le modèle entraîné
    model = joblib.load(model_pkl)

    # Faire les prédictions
    preds = model.predict(X_test)

    # Sauvegarder les prédictions
    df_preds = X_test.copy()
    df_preds["prediction"] = preds
    os.makedirs(os.path.dirname(out_pred_csv), exist_ok=True)
    df_preds.to_csv(out_pred_csv, index=False)

    # Calculer les métriques
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    scores = {"mse": float(mse), "r2": float(r2), "mae": float(mae)}

    # Sauvegarder les métriques
    os.makedirs(os.path.dirname(out_scores_json), exist_ok=True)
    with open(out_scores_json, "w") as f:
        json.dump(scores, f, indent=2)

    print("Evaluation done. Scores:", scores)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x-test", required=True, help="Path to X_test_scaled.csv")
    parser.add_argument("--y-test", required=True, help="Path to y_test.csv")
    parser.add_argument("--model", required=True, help="Path to trained model (.pkl)")
    parser.add_argument("--out-pred", required=True, help="Path to save predictions CSV")
    parser.add_argument("--out-scores", required=True, help="Path to save metrics JSON")
    args = parser.parse_args()

    main(args.x_test, args.y_test, args.model, args.out_pred, args.out_scores)
