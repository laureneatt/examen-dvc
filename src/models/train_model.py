# src/models/train_model.py
import argparse
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingRegressor
import os

def main(x_train_path, y_train_path, params_pkl, out_model_path):
    # Lire les données
    X = pd.read_csv(x_train_path)
    y = pd.read_csv(y_train_path).squeeze()

    # Garder uniquement les colonnes numériques
    X = X.select_dtypes(include=['float64', 'int64'])

    # Charger les meilleurs paramètres
    best_params = joblib.load(params_pkl)

    # Créer le modèle avec ces paramètres
    model = GradientBoostingRegressor(random_state=42, **best_params)

    # Entraîner le modèle
    model.fit(X, y)

    # Créer le dossier s'il n'existe pas
    os.makedirs(os.path.dirname(out_model_path), exist_ok=True)

    # Sauvegarder le modèle entraîné
    joblib.dump(model, out_model_path)
    print("Model trained and saved to", out_model_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x-train", required=True, help="Path to X_train_scaled.csv")
    parser.add_argument("--y-train", required=True, help="Path to y_train.csv")
    parser.add_argument("--params", required=True, help="Path to best_params.pkl")
    parser.add_argument("--out", required=True, help="Path to save trained model (gbr_model.pkl)")
    args = parser.parse_args()

    main(args.x_train, args.y_train, args.params, args.out)
