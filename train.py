"""Train and validate the course sentiment model. Legacy synthetic scenarios remain available."""
import argparse
import hashlib
import sys
from pathlib import Path

from synthetic_baseline import evaluate, main as synthetic_main

MINIMUM_ACCURACY = 0.60


def train(dataset, regularization):
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    mlflow.set_tracking_uri(Path("mlruns").resolve().as_uri())
    mlflow.set_experiment("sentiment-validation")
    with mlflow.start_run(run_name=dataset.stem) as run:
        df = pd.read_csv(dataset)
        if not {"text", "sentiment"}.issubset(df) or df[["text", "sentiment"]].isna().any().any():
            raise ValueError("Both text and sentiment are required for every review.")
        if set(df.sentiment.unique()) != {0, 1}:
            raise ValueError("Expected binary sentiment labels 0 and 1.")
        train_rows, test_rows = train_test_split(
            df, test_size=0.25, stratify=df.sentiment, random_state=42
        )
        model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LinearSVC(C=regularization, random_state=42))
        model.fit(train_rows.text, train_rows.sentiment)
        predictions = model.predict(test_rows.text)
        accuracy = float(accuracy_score(test_rows.sentiment, predictions))
        accepted = accuracy >= MINIMUM_ACCURACY
        report = {"dataset": dataset.name, "accuracy": accuracy, "threshold": MINIMUM_ACCURACY,
                  "train_rows": len(train_rows), "test_rows": len(test_rows),
                  "correct": int((predictions == test_rows.sentiment).sum()), "accepted": accepted,
                  "confusion_matrix": confusion_matrix(test_rows.sentiment, predictions, labels=[0, 1]).tolist()}
        mlflow.log_params({"C": regularization, "seed": 42, "test_fraction": 0.25,
                           "accuracy_threshold": MINIMUM_ACCURACY, "ngram_range": "1,2",
                           "dataset": dataset.name, "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest()})
        mlflow.log_metrics({"accuracy": accuracy, "train_rows": len(train_rows), "test_rows": len(test_rows)})
        mlflow.log_dict(report, "validation.json")
        mlflow.set_tag("gate", "pass" if accepted else "reject")
        if accepted:
            signature = infer_signature(test_rows.text.to_numpy(dtype=str), predictions)
            mlflow.sklearn.log_model(model, "sentiment-model", signature=signature,
                                     pip_requirements=Path("requirements.txt").read_text().splitlines())
        print(f"{dataset.name}: {report['correct']}/{len(test_rows)} correct; accuracy={accuracy:.3f}; "
              f"threshold={MINIMUM_ACCURACY:.2f}; accepted={accepted}; run={run.info.run_id}")
        if not accepted:
            mlflow.end_run(status="FAILED")
        return 0 if accepted else 1


def main():
    if any(arg.split("=")[0] in {"--scenario", "--minimum-accuracy", "--report"} for arg in sys.argv[1:]):
        return synthetic_main()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/reviews.csv"))
    parser.add_argument("--C", type=float, default=1.0)
    args = parser.parse_args()
    return train(args.data, args.C)


if __name__ == "__main__":
    raise SystemExit(main())
