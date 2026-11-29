import json
from typing import Dict, List

from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

from predict import MODEL_PATH, SPECIES, load_model, predict_with_proba

METRICS_PATH = MODEL_PATH.parent / "metrics.json"

app = FastAPI(title="Iris Classifier API", version="2.0.0")


class IrisData(BaseModel):
    # measurements are in cm, each one has to be more than 0 and at most 10
    sepal_length: float = Field(gt=0, le=10, examples=[5.1])
    sepal_width: float = Field(gt=0, le=10, examples=[3.5])
    petal_length: float = Field(gt=0, le=10, examples=[1.4])
    petal_width: float = Field(gt=0, le=10, examples=[0.2])


class IrisResponse(BaseModel):
    response: int
    species: str
    probabilities: Dict[str, float]
    warnings: List[str]


class BatchRequest(BaseModel):
    flowers: List[IrisData] = Field(min_length=1, max_length=100)


class BatchResponse(BaseModel):
    count: int
    predictions: List[IrisResponse]


def load_metrics():
    if not METRICS_PATH.exists():
        return None
    with open(METRICS_PATH) as f:
        return json.load(f)


def to_features(flower):
    # same order the model was trained on
    return [flower.sepal_length, flower.sepal_width, flower.petal_length, flower.petal_width]


def check_ranges(flower):
    # warn if a value is outside the range seen in the training data
    warnings = []
    metrics = load_metrics()
    if metrics is None:
        return warnings
    for name, (low, high) in metrics["feature_ranges"].items():
        value = getattr(flower, name)
        if value < low or value > high:
            warnings.append(f"{name}={value} is outside the training range {low} to {high}")
    return warnings


def build_response(flower, class_id, probs):
    return IrisResponse(
        response=int(class_id),
        species=SPECIES[int(class_id)],
        probabilities={name: round(float(p), 4) for name, p in zip(SPECIES, probs)},
        warnings=check_ranges(flower),
    )


@app.get("/", status_code=status.HTTP_200_OK)
async def health_ping():
    try:
        load_model()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="model file not found, run train.py first")
    return {"status": "healthy", "model_loaded": True}


@app.get("/model/info")
async def model_info():
    metrics = load_metrics()
    if metrics is None:
        raise HTTPException(status_code=404, detail="metrics.json not found, run train.py first")
    return metrics


@app.post("/predict", response_model=IrisResponse)
async def predict_iris(iris_features: IrisData):
    try:
        classes, probs = predict_with_proba([to_features(iris_features)])
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="model file not found, run train.py first")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    return build_response(iris_features, classes[0], probs[0])


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest):
    try:
        features = [to_features(flower) for flower in request.flowers]
        classes, probs = predict_with_proba(features)
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="model file not found, run train.py first")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    predictions = [
        build_response(flower, c, p)
        for flower, c, p in zip(request.flowers, classes, probs)
    ]
    return BatchResponse(count=len(predictions), predictions=predictions)
