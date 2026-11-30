"""
fink-model login / publish / status, on a temporary MLflow.

Run:
    pytest tests/test_registry.py
"""

import configparser
import json

import mlflow
import pytest
from sklearn.tree import DecisionTreeClassifier

import fink_model
from fink_model import registry
from fink_model.alerts import FLAT_ALERT


@pytest.fixture
def alerts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow.db")
    path = tmp_path / "alerts.jsonl"
    path.write_text(
        "\n".join(json.dumps({**FLAT_ALERT, "candid": i, "magpsf": 15 + i / 10, "roid": 3 * (i % 2)}) for i in range(30))
    )
    return path


def train(alerts, name="test-model", log=True):
    X, info = fink_model.load_features(alerts, columns=["roid"])
    with fink_model.start_run(name) as run:
        model = DecisionTreeClassifier(random_state=0).fit(X, info["roid"])
        if log:
            fink_model.log_model(model)
    return run.info.run_id


def test_publish_last_run_then_status(alerts, capsys):
    train(alerts)
    run_id = train(alerts)  # the most recent one is published

    assert fink_model.publish("test-model") == "1"
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias("test-model", "release")
    assert str(version.version) == "1" and version.run_id == run_id

    [row] = fink_model.status("test-model")
    assert row["aliases"] == ["release"] and row["state"].startswith("building")

    # What the CI writes once both images are built
    client.set_model_version_tag("test-model", "1", "preprocessing_image", "ghcr.io/x/preprocessing:1")
    client.set_model_version_tag("test-model", "1", "model_image", "ghcr.io/x/model:1")
    assert fink_model.status("test-model")[0]["state"].startswith("ready")
    assert "fink-model status test-model" in capsys.readouterr().out


def test_publish_a_given_run_with_another_alias(alerts):
    first = train(alerts)
    train(alerts)
    fink_model.publish(run_id=first, alias="challenger")
    assert mlflow.MlflowClient().get_model_version_by_alias("test-model", "challenger").run_id == first


def test_run_without_log_model_is_refused(alerts):
    run_id = train(alerts, log=False)
    with pytest.raises(fink_model.PublishError, match="log_model"):
        fink_model.publish(run_id=run_id)
    assert not mlflow.MlflowClient().search_registered_models()


def test_alias_that_builds_nothing_is_refused(alerts):
    train(alerts)
    with pytest.raises(fink_model.PublishError, match="builds nothing"):
        fink_model.publish("test-model", alias="production")


def test_status_of_unknown_model(alerts, capsys):
    assert fink_model.status("nothing-here") == []
    assert "fink-model publish nothing-here" in capsys.readouterr().out


def test_login_saves_credentials_privately(alerts, tmp_path, monkeypatch):
    path = tmp_path / "home" / ".mlflow" / "credentials"
    monkeypatch.setattr(registry, "CREDENTIALS_FILE", path)
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_PASSWORD", raising=False)

    fink_model.login("alice", "token-123")

    config = configparser.ConfigParser()
    config.read(path)
    assert dict(config["mlflow"]) == {"mlflow_tracking_username": "alice", "mlflow_tracking_password": "token-123"}
    assert path.stat().st_mode & 0o777 == 0o600
