"""
Connect to the Fink MLflow, publish a model, follow its build.

    fink-model login                 save your MLflow username and access token
    fink-model publish my-model      register the last run of my-model, set @release
    fink-model status my-model       versions, aliases and build state

Publishing replaces the clicks in the MLflow interface (Register model, same name
as the experiment, add the alias). The alias starts the build of the two images
(about 30 minutes); the CI then writes the tags preprocessing_image and
model_image on the version, and the model appears in the Fink AI service.
"""

import configparser
import os
from getpass import getpass
from pathlib import Path

# Aliases that start the build of the images. Any other alias builds nothing.
BUILD_ALIASES = ("release", "challenger", "champion")

# Tags written by the CI on a model version
IMAGE_TAGS = ("preprocessing_image", "model_image")

CREDENTIALS_FILE = Path.home() / ".mlflow" / "credentials"


class PublishError(Exception):
    """The run cannot be published: the message says what to fix."""


def login(username=None, token=None):
    """Save the MLflow username and access token in ~/.mlflow/credentials.

    MLflow reads this file itself: no export in every terminal, and no token in
    the notebook. The token comes from your User Page on the Fink MLflow
    (+ Create Access Token): it is not your ORCID or eduGAIN password.
    """
    import mlflow

    uri = mlflow.get_tracking_uri()
    print(f"MLflow: {uri}")
    username = username or input("MLflow username: ").strip()
    token = token or getpass("Access token (User Page > Create Access Token, not your ORCID/eduGAIN password): ")
    if not username or not token:
        raise PublishError("Username and access token are both needed.")

    # Check before saving: a wrong token would fail later, in the middle of a training
    os.environ["MLFLOW_TRACKING_USERNAME"], os.environ["MLFLOW_TRACKING_PASSWORD"] = username, token
    try:
        mlflow.MlflowClient().search_experiments(max_results=1)
    except Exception as exc:
        raise PublishError(
            f"MLflow refused these credentials ({exc}). Use an access token from your User Page, "
            "and check that your account was granted access."
        ) from exc

    config = configparser.ConfigParser()
    config.read(CREDENTIALS_FILE)
    config["mlflow"] = {"mlflow_tracking_username": username, "mlflow_tracking_password": token}
    CREDENTIALS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(CREDENTIALS_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as file:
        config.write(file)
    CREDENTIALS_FILE.chmod(0o600)
    print(f"OK: logged in as {username}. Saved in {CREDENTIALS_FILE}")


def _model_uri(client, run):
    """URI of the model logged in the run by log_model()."""
    outputs = getattr(run, "outputs", None)
    model_ids = [output.model_id for output in getattr(outputs, "model_outputs", None) or []]
    if not model_ids:
        models = client.search_logged_models(
            experiment_ids=[run.info.experiment_id], filter_string=f"source_run_id = '{run.info.run_id}'"
        )
        model_ids = [model.model_id for model in models]
    if model_ids:
        return f"models:/{model_ids[-1]}"
    if any(f.path == "model/MLmodel" for f in client.list_artifacts(run.info.run_id, "model")):
        return f"runs:/{run.info.run_id}/model"
    return None


def _find_run(client, model_name, run_id):
    if run_id:
        return client.get_run(run_id)
    experiment = client.get_experiment_by_name(model_name)
    if experiment is None:
        raise PublishError(
            f"No experiment {model_name!r}: train with fink_model.start_run({model_name!r}) first, "
            "or check the name (fink-model status lists nothing either)."
        )
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"tags.model_name = '{model_name}' and attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise PublishError(
            f"No finished run with a logged model in {model_name!r}: call "
            "fink_model.log_model(model) inside 'with fink_model.start_run(...)'."
        )
    return runs[0]


def check_run(client, run):
    """Return (model_name, model_uri). Raise PublishError with the fix if it cannot be deployed."""
    run_id = run.info.run_id
    model_name = run.data.tags.get("model_name")
    problems = []
    if run.info.status != "FINISHED":
        problems.append(f"the run is {run.info.status}: wait for it to finish, or train again")
    if not model_name:
        problems.append("no model_name tag: the model was not logged with fink_model.log_model(model)")
    uri = _model_uri(client, run)
    if uri is None:
        problems.append("no model in the run: call fink_model.log_model(model) inside start_run()")
    files = {Path(f.path).name for f in client.list_artifacts(run_id, "preprocessing")}
    if "preprocessing.py" not in files:
        problems.append("no preprocessing/preprocessing.py in the run: log_model() uploads it, log again")
    speed = run.data.metrics.get("preprocessing_ms_per_alert")
    if speed is not None and speed > 5.0:
        problems.append(f"the preprocessing takes {speed:.1f} ms per alert, the limit is 5 ms")
    if problems:
        raise PublishError(f"Run {run_id} cannot be published:\n  - " + "\n  - ".join(problems))
    return model_name, uri


def publish(model_name=None, run_id=None, alias="release"):
    """Register a run as a new version of its model and set a build alias.

    model_name: publish the last finished run of this experiment.
    run_id:     or publish this run (its model_name tag gives the model).
    Returns the version number.
    """
    import mlflow

    if alias not in BUILD_ALIASES:
        raise PublishError(f"The alias {alias!r} builds nothing: use one of {', '.join(BUILD_ALIASES)}.")
    if not model_name and not run_id:
        raise PublishError("Give the model name, or --run <run_id>.")

    client = mlflow.MlflowClient()
    run = _find_run(client, model_name, run_id)
    tagged_name, uri = check_run(client, run)
    if model_name and tagged_name != model_name:
        raise PublishError(f"Run {run.info.run_id} belongs to {tagged_name!r}, not {model_name!r}.")

    # Same name as the experiment: the service finds the model by this name
    version = str(mlflow.register_model(uri, tagged_name).version)
    client.set_registered_model_alias(tagged_name, alias, version)

    print(f"Published {tagged_name} version {version} (run {run.info.run_id}) with @{alias}.")
    print("The two images are being built: about 30 minutes. Follow it with:")
    print(f"    fink-model status {tagged_name}")
    return version


def status(model_name):
    """Print the versions of a model and where their build is. Returns them as dicts."""
    import mlflow

    client = mlflow.MlflowClient()
    try:
        registered = client.get_registered_model(model_name)
    except mlflow.exceptions.MlflowException:
        print(f"{model_name} is not registered yet: publish it with  fink-model publish {model_name}")
        return []

    aliases = {}
    for alias, version in (registered.aliases or {}).items():
        aliases.setdefault(str(version), []).append(alias)

    rows = []
    for version in client.search_model_versions(f"name='{model_name}'", order_by=["version_number DESC"]):
        tags = version.tags or {}
        version_aliases = aliases.get(str(version.version), [])
        if all(tags.get(tag) for tag in IMAGE_TAGS):
            state = "ready: selectable in the Fink AI service"
        elif tags.get("build_error"):
            state = f"build failed: {tags['build_error']}"
        elif any(alias in BUILD_ALIASES for alias in version_aliases):
            state = "building (about 30 minutes), or failed if it has been longer"
        else:
            state = "not built: no release, challenger or champion alias"
        rows.append(
            {
                "version": str(version.version),
                "aliases": version_aliases,
                "run_id": version.run_id,
                "state": state,
                **{tag: tags[tag] for tag in IMAGE_TAGS if tag in tags},
            }
        )

    print(f"{model_name}:")
    for row in rows:
        names = " ".join(f"@{a}" for a in row["aliases"])
        print(f"  v{row['version']:<4} {names:<22} {row['state']}")
    if not rows:
        print("  no version")
    return rows
