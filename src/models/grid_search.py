# src/models/grid_search.py
import argparse
import pandas as pd
import joblib
import yaml
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import GradientBoostingRegressor

def main(x_train_path, y_train_path, params_path, out_path, cv=5, n_jobs=-1):
    # Lire les données
    X = pd.read_csv(x_train_path)
    y = pd.read_csv(y_train_path).squeeze()

    # GARDER UNIQUEMENT LES COLONNES NUMÉRIQUES
    X = X.select_dtypes(include=['float64', 'int64'])

    # Charger les paramètres depuis YAML
    with open(params_path, "r") as f:
        cfg = yaml.safe_load(f)
    param_grid = cfg.get("model", {}).get("params", {})

    # Instancier le modèle de base
    model = GradientBoostingRegressor(random_state=42)

    # GridSearchCV
    gs = GridSearchCV(
        model,
        param_grid=param_grid,
        cv=int(cv),
        scoring="neg_mean_squared_error",
        n_jobs=int(n_jobs)
    )

    # Entraîner le GridSearch
    gs.fit(X, y)

    # Récupérer les meilleurs paramètres
    best_params = gs.best_params_

    # Sauvegarder les meilleurs paramètres
    joblib.dump(best_params, out_path)
    print("GridSearch done. Best params:", best_params)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--x-train", required=True, help="Path to X_train_scaled.csv")
    parser.add_argument("--y-train", required=True, help="Path to y_train.csv")
    parser.add_argument("--params", required=True, help="Path to params.yaml")
    parser.add_argument("--out", required=True, help="Path to save best_params.pkl")
    parser.add_argument("--cv", default=5, help="Number of cross-validation folds")
    parser.add_argument("--n-jobs", default=-1, help="Number of parallel jobs")
    args = parser.parse_args()

    main(args.x_train, args.y_train, args.params, args.out, args.cv, args.n_jobs)
