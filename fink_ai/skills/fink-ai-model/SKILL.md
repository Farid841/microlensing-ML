---
name: fink-ai-model
description: Take a Fink AI model from alerts to the Fink AI service - write or fix preprocessing/preprocessing.py, check it, train and log the model to the Fink MLflow, publish it, follow its build, or explain why a model is not in the Fink AI list.
---

# Fink AI model: from alerts to the service

Go through the steps in order, starting from the first one that is not done. Run the commands
yourself and read their output; ask the user only for what you cannot find (their alerts
folder, their labels, the name of their model). Answer in the user's language.

## 1. Environment and login

```bash
python -c "import fink_model" 2>/dev/null || pip install -e .
python -c "import configparser,os; c=configparser.ConfigParser(); c.read(os.path.expanduser('~/.mlflow/credentials')); print('logged in' if c.has_section('mlflow') else 'not logged in')"
```

If not logged in, the user runs `fink-model login` **themselves** in a terminal (it asks for a
token: never ask them to paste it in the chat). Tell them:
- account: sign in on https://mlflow.fink-broker.org with ORCID or eduGAIN. "Not allowed to
  login" on the first sign-in means the Fink team has not granted access yet;
- token: MLflow User Page > **+ Create Access Token**. It is not the ORCID/eduGAIN password.

## 2. Look at the alerts

Find the alerts folder (ask if needed: usually `~/fink-client/ftransfer_ztf_<date>_<id>/`), then
read one alert exactly as the service gives it to `pre_processing()`:

```bash
python - <<'EOF'
from fink_model.alerts import load_alerts
alert = next(load_alerts("PATH"))
for key in sorted(alert):
    value = alert[key]
    print(f"{key:28} {type(value).__name__:10} {str(value)[:60]}")
EOF
```

Use only these field names. Nested values (dicts such as `lc_features_g`) are accessed with
`.get()`. Remind the user: Fink AI must later run on the **same content** as this data transfer.

## 3. Write `preprocessing/preprocessing.py`

Ask what the model should learn if the user has not said it, then edit the file:

- `FEATURE_NAMES`: one name per value, in order;
- `pre_processing(alert)`: returns `[float, ...]` of that length. Convert every value with a
  helper like the template's `_to_float(value, default)`: `None`, missing, NaN or infinite
  values give the default, never an exception;
- standard library only, or packages pinned in `preprocessing/requirements.txt`;
- no pandas, no file, no network, no state kept between alerts.

Keep the module docstring describing the input up to date.

## 4. Check the preprocessing

```bash
fink-model check PATH            # 2000 alerts; --all for every alert
pytest tests/test_contract.py
```

`OK` is required before training. On failure:

| Message | Fix |
|---|---|
| `fails on N of M alerts ... raised KeyError/TypeError` | a field is missing or `None` in some alerts: use `.get()` and a default |
| `N values for M names in FEATURE_NAMES` | the returned list and `FEATURE_NAMES` differ in length |
| `... is NaN or infinite` / `is a str` | convert with the `_to_float` helper |
| `takes X ms per alert` | remove DataFrames, file reads, heavy imports inside the function |
| `Every feature has the same value` | field names do not exist in these alerts: go back to step 2 |
| Warning `same value for every alert: x` | that field name is probably wrong |

`test_features_of_the_example_alert` checks the template's own features: once the user's
preprocessing differs, adapt the expected values or delete that test.

## 5. Train and log

In `train.ipynb` (cells marked ✏️), or in a script with the same calls:

```python
import fink_model

X, info = fink_model.load_features(ALERTS, columns=["tnsclass"])   # label columns
y = ...                                                             # one label per row of X

with fink_model.start_run(MODEL_NAME):          # lowercase, digits, dashes
    model.fit(X_train, y_train)
    fink_model.log_model(model)                 # required: without it nothing is uploaded
```

- `MODEL_NAME` names the MLflow experiment, the registered model and the images.
- Split by object (`GroupShuffleSplit(groups=info["objectId"])`), not at random.
- Scaling or feature selection: inside a scikit-learn `Pipeline`.
- `log_model()` refuses a model that does not accept the features, or a preprocessing changed
  since `load_features()`: rerun `load_features()` and retrain.

## 6. Publish (only when the user asks)

Say first that it starts a build of about 30 minutes, then:

```bash
fink-model publish MODEL_NAME                 # last finished run of the model
fink-model publish --run RUN_ID               # a given run
fink-model publish MODEL_NAME --alias challenger
```

It refuses a run without a logged model or preprocessing, and explains why.

## 7. Follow the build

```bash
fink-model status MODEL_NAME
```

| State | Meaning |
|---|---|
| `ready` | both images are built: the model is in step 4 of the Fink AI service |
| `building` | alias set, wait about 30 minutes. Longer than ~45 minutes: the build probably failed, the user contacts the Fink team with the model name and version |
| `build failed: ...` | fix what the message says, log a new run, publish again |
| `not built` | no build alias on this version: publish it |
| `not registered yet` | nothing was published: step 6 |

To fix a published model: change the code, train and log a **new** run, publish again. Never
delete aliases or the `preprocessing_image` / `model_image` tags.

## After the build

The user picks the model in the Fink AI service. Results come as a parquet folder partitioned
by `finkclass`, with a `model_predictions` column of `{model: "name@version", prediction}`,
kept 7 days. No GPU; historical alerts only for now.
