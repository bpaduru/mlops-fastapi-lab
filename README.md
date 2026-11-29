# FastAPI Lab: Improving the Iris Prediction API

This is my submission for the FastAPI lab from the course repo (Labs/API_Labs/FastAPI_Labs). The lab trains a decision tree on the Iris dataset and serves it as an API with FastAPI and uvicorn, so a user can send four flower measurements and get back a predicted species.

When I ran the original lab I found several problems in how the model is served, so my changes are all in the API and the serving code: input validation, more useful responses, new endpoints, a real health check, and automated tests for the API. The original README is kept in this repo as ORIGINAL_README.md.

## Problems I found in the original lab

1. **The run command in the README is wrong.** It says `uvicorn app:main --reload`, but the file is main.py and the FastAPI object is called app, so the correct command is `uvicorn main:app --reload`. Running the README command gives this error:

![original app error](screenshots/original_app_error.png)

2. **The model path only works from one folder.** predict.py loads `"../model/iris_model.pkl"`, so the server only works if it is started from inside the src folder.
3. **The model is loaded from disk on every request**, which is slow and not needed.
4. **There is no real input validation.** Any number is accepted. When I sent sepal width 8 and petal width 5.6 (the same values as the screenshot in the original README, which no real iris has), the API answered `{"response": 2}` with no warning:

![original impossible input](screenshots/original_impossible_input.png)

   It even accepted a negative petal width of -1 and answered `{"response": 0}`:

![original negative input](screenshots/original_negative_input.png)

5. **The response is only a number** (0, 1 or 2), with no species name and no confidence.
6. **The health check always says healthy**, even if the model file is missing.
7. **There are no tests**, and train.py does not measure accuracy at all.

## What I changed

1. **Model path fixed** (src/predict.py and src/train.py). The path to the model is now built from the location of the file itself, so the code works no matter which folder it is started from.
2. **Model loaded once** (src/predict.py). The model is loaded the first time it is needed and then kept in memory for the next requests.
3. **Input validation** (src/main.py). Each measurement must be more than 0 and at most 10 cm. Anything else is rejected with a 422 error that says which field is wrong and why. The four fields are also in the same order the model uses (sepal length, sepal width, petal length, petal width).
4. **Better response** (src/main.py). `/predict` now returns the class number, the species name, the probability for each species, and a list of warnings.
5. **Out of range warnings** (src/train.py and src/main.py). train.py now saves the smallest and largest value of each feature in the training data. If an input is valid but outside what the model has seen during training, the API still predicts but adds a warning, so the user knows the prediction may not be reliable.
6. **New `/predict/batch` endpoint** (src/main.py). Predicts 1 to 100 flowers in one request. An empty list is rejected with a 422 error.
7. **New `/model/info` endpoint** (src/main.py). Shows the model type, the number of training and test rows, the test accuracy, when it was trained and the training ranges.
8. **Real health check** (src/main.py). `GET /` now tries to load the model and returns 503 if the model file is missing, instead of always saying healthy.
9. **train.py reports accuracy** (src/train.py). It prints the test accuracy and saves it with the training ranges to model/metrics.json.
10. **Tests** (tests/test_api.py and pytest.ini). Nine pytest tests that call the API with FastAPI's TestClient and check the health check, predictions, warnings, validation errors, the batch endpoint and the model info endpoint.
11. **requirements.txt** updated with the exact package versions I used.

`src/data.py` and `src/__init__.py` are the same as the original.

## Project structure

```
mlops-fastapi-lab
├── assets/              images from the original README
├── model/
│   ├── iris_model.pkl   trained model
│   └── metrics.json     test accuracy and training ranges
├── screenshots/         screenshots used in this README
├── src/
│   ├── __init__.py
│   ├── data.py
│   ├── main.py
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_api.py
├── ORIGINAL_README.md
├── pytest.ini
├── README.md
└── requirements.txt
```

## What you need to install

1. **Git**: download from https://git-scm.com and install with the default options.
2. **Python 3.11**: I used Python 3.11.9. Download it from https://www.python.org/downloads/ (look under "All releases" for 3.11.9). On Windows, tick "Add Python to PATH" on the first screen of the installer.
3. **A web browser** to open the API docs page.

## Setup

1. Clone the repo and go into the folder:

```
git clone https://github.com/bpaduru/mlops-fastapi-lab.git
cd mlops-fastapi-lab
```

2. Create and activate a virtual environment.

On Windows:

```
py -3.11 -m venv venv
venv\Scripts\activate
```

On Mac or Linux:

```
python3.11 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of the terminal line. If Windows PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, type Y, and try again.

3. Install the packages:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The main versions I used are fastapi 0.165.0, pydantic 2.14.4, uvicorn 0.55.0, scikit-learn 1.9.1, numpy 2.4.6, httpx 0.29.0 and pytest 9.2.0.

## How to run

### 1. Train the model

```
cd src
python train.py
```

### 2. Start the API

Still inside the src folder:

```
uvicorn main:app --reload
```

Then open http://127.0.0.1:8000/docs in a browser. To try an endpoint, click on it, click "Try it out", fill the request body and click "Execute". Press Ctrl+C in the terminal to stop the server.

### 3. Run the tests

Go back to the main folder and run pytest:

```
cd ..
pytest -v
```

## What a successful run looks like

### Training

```
model saved to C:\...\mlops-fastapi-lab\model\iris_model.pkl
test accuracy: 0.9556
```

model/metrics.json is created with the test accuracy (0.9556 on 45 test rows) and the training ranges: sepal length 4.3 to 7.9, sepal width 2.0 to 4.1, petal length 1.0 to 6.9 and petal width 0.1 to 2.5.

### Starting the API

The terminal shows `Application startup complete`, and the docs page shows four endpoints: `GET /`, `GET /model/info`, `POST /predict` and `POST /predict/batch`.

![new docs page](screenshots/new_docs.png)

### Normal prediction

Request to `POST /predict`:

```json
{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}
```

Response (200):

```json
{
  "response": 0,
  "species": "setosa",
  "probabilities": {"setosa": 1, "versicolor": 0, "virginica": 0},
  "warnings": []
}
```

![new setosa prediction](screenshots/new_predict_setosa.png)

### Values outside the training range

Sending the same impossible values as before (sepal length 4, sepal width 8, petal length 2.3, petal width 5.6) still gives a prediction, but now with three warnings:

```json
{
  "response": 2,
  "species": "virginica",
  "probabilities": {"setosa": 0, "versicolor": 0.3333, "virginica": 0.6667},
  "warnings": [
    "sepal_length=4.0 is outside the training range 4.3 to 7.9",
    "sepal_width=8.0 is outside the training range 2.0 to 4.1",
    "petal_width=5.6 is outside the training range 0.1 to 2.5"
  ]
}
```

![new out of range warnings](screenshots/new_out_of_range.png)

### Invalid value

Sending `"petal_width": -1` is now rejected with a 422 error and the message `Input should be greater than 0` for the petal_width field.

![new negative rejected](screenshots/new_negative_rejected.png)

### Batch prediction

Request to `POST /predict/batch`:

```json
{
  "flowers": [
    {"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2},
    {"sepal_length": 6.7, "sepal_width": 3.0, "petal_length": 5.2, "petal_width": 2.3}
  ]
}
```

The response has `"count": 2`, with setosa for the first flower and virginica for the second, both with no warnings.

![new batch prediction](screenshots/new_batch.png)

### Model info

`GET /model/info` returns the contents of model/metrics.json: the model type DecisionTreeClassifier, max_depth 3, 105 training rows, 45 test rows, test accuracy 0.9556, the time it was trained and the training ranges.

![model info](screenshots/model_info.png)

### Tests

```
tests/test_api.py::test_health PASSED
tests/test_api.py::test_predict_setosa PASSED
tests/test_api.py::test_predict_virginica PASSED
tests/test_api.py::test_out_of_range_gives_warnings PASSED
tests/test_api.py::test_negative_value_rejected PASSED
tests/test_api.py::test_missing_field_rejected PASSED
tests/test_api.py::test_batch_predict PASSED
tests/test_api.py::test_empty_batch_rejected PASSED
tests/test_api.py::test_model_info PASSED

9 passed
```

## Before and after

| Input | Original API | My API |
|---|---|---|
| Normal setosa flower | `{"response": 0}` | class 0, "setosa", probabilities, no warnings |
| Impossible values (sepal width 8, petal width 5.6) | `{"response": 2}`, no warning | prediction plus 3 warnings |
| Negative petal width (-1) | accepted, `{"response": 0}` | rejected with 422 and a clear message |
| Several flowers at once | not possible | `/predict/batch` |
| Model details | not available | `/model/info` |
| Model file missing | health check still says healthy | health check returns 503 |
| Tests | none | 9 tests passing |

## What I learned

Serving a model is more than calling predict. The original API worked for good input, but it gave confident looking answers for impossible or negative values without any sign that something was wrong. Adding validation, warnings based on the training data range, and tests made the API much safer to use. I also learned that a small mistake in the README (the wrong uvicorn command) stops someone from running the lab at all, so the instructions matter as much as the code.
