from pathlib import Path
import numpy as np
from joblib import dump

from sklearn.datasets import load_iris
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def load_data():
    data = load_iris(as_frame=True)
    X = data.data  # sepal_length, sepal_width, petal_length, petal_width
    y = data.target  # 0,1,2
    return X, y, data

def build_pipeline():
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=200))
    ])
    return pipe

def main():
    X, y, data = load_data()
    pipe = build_pipeline()

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(pipe, X, y, cv=cv, scoring="accuracy")
    print(f"CV Accuracy: {acc.mean():.3f} ± {acc.std():.3f}")

    pipe.fit(X, y)
    dump(pipe, MODEL_DIR / "iris_logreg.joblib")
    print("Saved model to models/iris_logreg.joblib")

if __name__ == "__main__":
    main()
