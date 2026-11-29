from fastapi.testclient import TestClient

from main import app

client = TestClient(app)

SETOSA = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
VIRGINICA = {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3}


def test_health():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy", "model_loaded": True}


def test_predict_setosa():
    response = client.post("/predict", json=SETOSA)
    assert response.status_code == 200
    body = response.json()
    assert body["response"] == 0
    assert body["species"] == "setosa"
    assert body["warnings"] == []
    assert abs(sum(body["probabilities"].values()) - 1) < 0.001


def test_predict_virginica():
    response = client.post("/predict", json=VIRGINICA)
    assert response.status_code == 200
    assert response.json()["species"] == "virginica"


def test_out_of_range_gives_warnings():
    # same values as the screenshot in the original lab
    flower = {"sepal_length": 4, "sepal_width": 8, "petal_length": 2.3, "petal_width": 5.6}
    response = client.post("/predict", json=flower)
    assert response.status_code == 200
    assert len(response.json()["warnings"]) == 3


def test_negative_value_rejected():
    flower = dict(SETOSA, petal_width=-1)
    response = client.post("/predict", json=flower)
    assert response.status_code == 422


def test_missing_field_rejected():
    flower = {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4}
    response = client.post("/predict", json=flower)
    assert response.status_code == 422


def test_batch_predict():
    response = client.post("/predict/batch", json={"flowers": [SETOSA, VIRGINICA]})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert [p["species"] for p in body["predictions"]] == ["setosa", "virginica"]


def test_empty_batch_rejected():
    response = client.post("/predict/batch", json={"flowers": []})
    assert response.status_code == 422


def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["test_accuracy"] > 0.9
    assert "feature_ranges" in body
