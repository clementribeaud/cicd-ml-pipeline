# Production CI for a sentiment classifier

A push to main runs the sentiment workflow in .github/workflows/main.yml. It installs the Python dependencies, trains the classifier, checks the negative case, and uploads the local MLflow tracking directory as the mlflow-run-results artifact. A failed baseline training command fails the job. The upload step runs even on failure.

## Run locally

Use Python 3.12 from the repository root.

    python -m pip install -r requirements.txt
    python train.py
    python tests/verify_course_gate.py
    mlflow ui --backend-store-uri ./mlruns

The TF-IDF vectorizer learns its vocabulary from the training partition only. LinearSVC uses C=1, with a stratified 75/25 split and seed 42. A held-out accuracy of at least 0.60 passes. Both runs record the dataset fingerprint, model and split settings, accuracy, sample counts, confusion matrix, and gate decision. Only an accepted run logs a deployable model. The negative control checks the actual metric, the failure status and the absence of a model, so an unrelated Python error cannot satisfy the test. The tests reload the accepted model and make a prediction.

The CSV files are the sentiment fixtures supplied with the Coursera lab. The very small rejection fixture demonstrates the gate condition and is unsuitable for estimating generalization performance.

The earlier synthetic threshold example remains available with python train.py --scenario baseline --report build/quality.json. Its original tests can be run with python -m unittest discover -s tests -v.
