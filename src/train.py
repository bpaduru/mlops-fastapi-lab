import json
from datetime import datetime
from pathlib import Path

import joblib
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from data import load_data, split_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "iris_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def fit_model(X_train, y_train):
    dt_classifier = DecisionTreeClassifier(max_depth=3, random_state=12)
    dt_classifier.fit(X_train, y_train)
    return dt_classifier


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = fit_model(X_train, y_train)
    test_accuracy = accuracy_score(y_test, model.predict(X_test))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    metrics = {
        "model_type": "DecisionTreeClassifier",
        "max_depth": 3,
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "test_accuracy": round(test_accuracy, 4),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
    }

    # save the min and max of each feature from the training data
    # the api uses these to warn when an input is outside what the model has seen
    feature_names = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    ranges = {}
    for i, name in enumerate(feature_names):
        ranges[name] = [float(X_train[:, i].min()), float(X_train[:, i].max())]
    metrics["feature_ranges"] = ranges

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=4)

    print("model saved to", MODEL_PATH)
    print("test accuracy:", round(test_accuracy, 4))
