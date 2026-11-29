from pathlib import Path

import joblib

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "iris_model.pkl"
SPECIES = ["setosa", "versicolor", "virginica"]

_model = None


def load_model():
    # load the model only once and keep it in memory for the next requests
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_data(X):
    model = load_model()
    return model.predict(X)


def predict_with_proba(X):
    model = load_model()
    classes = model.predict(X)
    probs = model.predict_proba(X)
    return classes, probs
