"""Verify the failing exit code and its cause, then reload the accepted model."""
import json
from pathlib import Path
import subprocess
import sys

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient


def main():
    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    experiment = mlflow.get_experiment_by_name("sentiment-validation")
    if not experiment:
        raise RuntimeError("Run python train.py first.")
    client = MlflowClient()
    before = {r.info.run_id for r in client.search_runs([experiment.experiment_id])}
    rejected = subprocess.run([sys.executable, "train.py", "--data", "data/reviews_fail.csv"])
    assert rejected.returncode == 1, "Expected the training process to reject the supplied failure data."
    runs = client.search_runs([experiment.experiment_id], order_by=["attributes.start_time DESC"])
    negative, = [r for r in runs if r.info.run_id not in before]
    positive = next(r for r in runs if r.data.params.get("dataset") == "reviews.csv")
    for run, accepted in [(positive, True), (negative, False)]:
        path = client.download_artifacts(run.info.run_id, "validation.json")
        report = json.loads(Path(path).read_text())
        assert report["threshold"] == 0.60 and report["accepted"] is accepted
        assert report["accuracy"] == run.data.metrics["accuracy"] == report["correct"] / report["test_rows"]
        assert (report["accuracy"] >= report["threshold"]) is accepted
        assert run.info.status == ("FINISHED" if accepted else "FAILED")
        paths = {a.path for a in client.list_artifacts(run.info.run_id)}
        assert ("sentiment-model" in paths) is accepted
        print(f"Verified {report['dataset']}: {report['correct']}/{report['test_rows']}, gate={run.data.tags['gate']}")
    restored = mlflow.sklearn.load_model(f"runs:/{positive.info.run_id}/sentiment-model")
    assert len(restored.predict(["a fantastic product for work"])) == 1
    print("Reloaded the accepted sentiment model and verified a prediction.")


if __name__ == "__main__":
    main()
