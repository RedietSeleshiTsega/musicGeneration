"""Select structural weights on validation seeds, then check independent seeds."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from aimusic.ml.inference import load_trained_neural_prior
from aimusic.ml.neural_compare import graph_run
from aimusic.scoring.priors import NullPrior


def summarize(rows):
    return {
        "all_valid": all(r["decoded_score_valid"] and r["sb"]["converged"] for r in rows),
        "tension_mae": mean(r["structure"]["tension_deviation"]["mean_absolute_error"] for r in rows),
        "unique_chords": mean(r["unique_chords"] for r in rows),
        "chord_change_rate": mean(r["chord_change_rate"] for r in rows),
        "planning_seconds": mean(r["planning_seconds"] for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--beats", type=int, default=8)
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=[101, 102, 103])
    parser.add_argument("--test-seeds", nargs="+", type=int, default=[201, 202, 203])
    args = parser.parse_args()
    if args.beats < 2 or set(args.validation_seeds) & set(args.test_seeds):
        parser.error("Use at least two beats and disjoint seeds")
    prior = load_trained_neural_prior(args.bundle_dir, expected_edo=12)
    vocab = prior.model.artifact_vocabularies
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"validation": [], "test": [], "beats": args.beats,
              "validation_seeds": args.validation_seeds, "test_seeds": args.test_seeds,
              "neural_provenance": prior.model.provenance,
              "selection_rule": "all valid, then minimum tension MAE, then maximum unique chords"}

    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    for data, gttm in [(0.25, 1.0), (0.5, 1.0), (1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 2.0)]:
        rows = [graph_run(prior, vocab, seed, args.beats, data, gttm) for seed in args.validation_seeds]
        entry = {"lambda_data": data, "lambda_gttm": gttm, "runs": rows, **summarize(rows)}
        report["validation"].append(entry)
        save()
        print(data, gttm, entry["tension_mae"], entry["unique_chords"], flush=True)
    valid = [r for r in report["validation"] if r["all_valid"]]
    if not valid:
        raise RuntimeError("No valid weight configuration")
    best = min(valid, key=lambda r: (r["tension_mae"], -r["unique_chords"]))
    report["selected"] = {k: best[k] for k in ("lambda_data", "lambda_gttm")}
    save()
    for name, current, data, gttm in [("null", NullPrior(), 1.0, 1.0),
                                      ("default_neural", prior, 1.0, 1.0),
                                      ("tuned_neural", prior, best["lambda_data"], best["lambda_gttm"])]:
        rows = [graph_run(current, vocab, seed, args.beats, data, gttm) for seed in args.test_seeds]
        report["test"].append({"prior": name, "runs": rows, **summarize(rows)})
        save()
    print("Saved weight search:", output)


if __name__ == "__main__":
    main()
