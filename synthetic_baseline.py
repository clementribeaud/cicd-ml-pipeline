"""Fit and test a small binary classifier with generated numeric examples."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import mean


def generate_samples(seed, count):
    rng = random.Random(seed)
    examples = []
    for index in range(count):
        label = index % 2
        center = 1.5 if label else -1.5
        reading = rng.uniform(center - 2, center + 2)
        examples.append((round(reading, 6), label))
    rng.shuffle(examples)
    return examples


def fit_midpoint(examples):
    low = mean(reading for reading, label in examples if label == 0)
    high = mean(reading for reading, label in examples if label == 1)
    return (low + high) / 2


def sample_digest(examples):
    encoded = json.dumps(examples, separators=(",", ":")).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def evaluate(scenario, minimum_accuracy):
    training = generate_samples(seed=83, count=240)
    heldout = generate_samples(seed=915, count=120)
    if scenario == "reversed-labels":
        heldout = [(reading, 1 - label) for reading, label in heldout]
    midpoint = fit_midpoint(training)
    correct = sum(int(reading >= midpoint) == label for reading, label in heldout)
    accuracy = correct / len(heldout)
    return {
        "scenario": scenario,
        "training_rows": len(training),
        "evaluation_rows": len(heldout),
        "training_sha256": sample_digest(training),
        "evaluation_sha256": sample_digest(heldout),
        "decision_boundary": midpoint,
        "correct_predictions": correct,
        "accuracy": accuracy,
        "minimum_accuracy": minimum_accuracy,
        "accepted": accuracy >= minimum_accuracy,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("baseline", "reversed-labels"), default="baseline")
    parser.add_argument("--minimum-accuracy", type=float, default=0.80)
    parser.add_argument("--report", type=Path, default=Path("build/quality.json"))
    args = parser.parse_args()
    if not math.isfinite(args.minimum_accuracy) or not 0 <= args.minimum_accuracy <= 1:
        parser.error("--minimum-accuracy must be a finite number between 0 and 1")
    report = evaluate(args.scenario, args.minimum_accuracy)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    summary = json.dumps(report, indent=2, sort_keys=True)
    args.report.write_text(summary + "\n", encoding="utf-8")
    print(summary)
    return 0 if report["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
