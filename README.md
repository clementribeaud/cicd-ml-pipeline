# Classifier quality check

This example tests whether a trained model can distinguish two synthetic groups of numeric measurements. A seeded generator creates 240 training examples and 120 independent evaluation examples. The classifier learns its decision boundary from the training set. All code runs with the Python standard library.

Run the unit tests and the normal evaluation from the project directory.

```sh
python -B -m unittest discover -s tests -v
python -B train.py --report build/quality.json
```

The quality check accepts an accuracy of at least 0.80. Its JSON report records the accuracy, number of correct predictions, threshold, decision and digests of the generated datasets. The process exits with code 0 on acceptance and code 1 on rejection.

To exercise the rejection path, reverse the labels of the evaluation set. This leaves the fitted model and the training data intact.

```sh
python -B train.py --scenario reversed-labels --report build/rejected.json
```

The workflow runs the tests and the baseline check on pushes to `main` and pull requests targeting `main`. Its manual trigger offers both evaluation scenarios. The workflow retains `build/quality.json` as the `classifier-quality` artifact after either quality decision.
