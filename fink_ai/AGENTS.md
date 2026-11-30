# Instructions for AI coding assistants

This repository trains a model on Fink (ZTF) alerts and publishes it to the Fink AI service.
You help the user, an astronomer, go from their alerts to a published model. Answer in the
user's language. The full procedure is in `.claude/skills/fink-ai-model/SKILL.md`: follow it.

## What gets deployed

Two containers, built from one MLflow run:

1. `preprocessing/preprocessing.py`: `pre_processing(alert)` turns one alert (a dict) into a
   list of floats, one per name of `FEATURE_NAMES`, in that order. It runs on every alert of
   the stream.
2. The model, trained in `train.ipynb` on exactly those features, and nothing else.

## Commands

```bash
pip install -e .                       # once, in a virtual environment
fink-model login                       # once: MLflow username + access token
fink-model check <alerts>              # run pre_processing() as in production
fink-model publish <model-name>        # register the last run, set @release, start the build
fink-model status <model-name>         # versions, aliases, build state
pytest                                 # contract tests
```

`<alerts>` is the folder written by `fink_datatransfer` (`ftransfer_ztf_<date>_<id>/`) or a
`.parquet`, `.avro` or `.jsonl` file.

## The preprocessing contract (checked by `fink-model check` and the CI)

- The function is named `pre_processing` and everything runs from it.
- It never raises: a missing or `None` field gives a default value.
- Under 5 ms per alert: no pandas DataFrame, no file or network access per alert.
- `FEATURE_NAMES` order is the model input: changing it means retraining.
- Only the files directly in `preprocessing/` are uploaded, not subfolders. Extra packages go
  in `preprocessing/requirements.txt`, pinned (`numpy==2.1.3`).
- It must not modify the alert it receives.

## Rules

- Read a real alert before writing features: field names come from the user's data transfer,
  not from memory (see the skill, step 2).
- Any transformation of the features (scaling, selection) goes inside the model, e.g. a
  scikit-learn `Pipeline`, never on `X` before `fit`.
- `log_model()` saves a scikit-learn compatible model (scikit-learn, XGBoost and LightGBM
  through their scikit-learn API).
- Publish only when the user asks: `fink-model publish` starts a build of about 30 minutes.
- Never delete the `release` / `challenger` / `champion` alias or the `preprocessing_image` /
  `model_image` tags of a version: the model disappears from the service.
- Never print, log or commit the MLflow token (`~/.mlflow/credentials`) or the alert files.
- Do not edit `fink_model/` unless the user asks: it is the tooling, not their model.
