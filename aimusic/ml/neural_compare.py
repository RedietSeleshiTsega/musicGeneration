"""Reproduce the neural corpus split and compare priors offline and in Method A."""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from aimusic.app.cli import _build_structural_diagnostics
from aimusic.core.config import PriorWeights, StyleConfig
from aimusic.core.diagnostics import SBDiagnostics
from aimusic.core.rng import RNGKey
from aimusic.decode import decode_path_to_score
from aimusic.ml.inference import load_trained_neural_prior
from aimusic.ml.neural_artifacts import read_json
from aimusic.ml.neural_corpus_train import load_split, prepare_arrays
from aimusic.ml.ngram_baseline import NGramPrior
from aimusic.planning.plans import MethodARunConfig, run_method_a
from aimusic.scoring.priors import NullPrior


def metrics(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if not scores.size or not np.isfinite(scores).all():
        raise ValueError("Empty or non-finite evaluation scores")
    nll = float(-scores.mean())
    return {"nll": nll, "perplexity": math.exp(nll), "transitions": int(scores.size)}


def score_neural(model, queries):
    scores = []
    for start in range(0, len(queries), 128):
        scores.extend(model.score_transition_batch(queries[start:start + 128]))
    return scores


def graph_run(prior, vocab, seed, beats, lambda_data=1.0, lambda_gttm=1.0):
    config = MethodARunConfig(
        total_beats=beats, seed=seed, edo=12,
        style_config=StyleConfig(allowed_meters=("4/4",), groove_families=("straight",)),
        prior_weights=PriorWeights(lambda_data=lambda_data, lambda_gttm=lambda_gttm),
    )
    start = time.perf_counter()
    result, next_key = run_method_a(config, key=RNGKey(seed=seed), prior=prior, vocabularies=vocab)
    elapsed = time.perf_counter() - start
    score, _ = decode_path_to_score(result.path, decode_config=config.decode_config,
                                   vocabularies=result.vocabularies, edo=12,
                                   tempo_bpm=120.0, key=next_key)
    structural = _build_structural_diagnostics(result.path, result.vocabularies, 12,
                                                sections=result.endpoints.sections).to_dict()
    sb = SBDiagnostics.from_solution(result.sb_solution).to_dict()
    chords = [s.chord_id for s in result.path[:-1]]
    return {"seed": seed, "beats": beats, "planning_seconds": elapsed,
            "graph_states": sum(sb["layer_sizes"]), "sb": sb,
            "lambda_data": lambda_data, "lambda_gttm": lambda_gttm,
            "unique_chords": len(set(chords)),
            "chord_change_rate": sum(a != b for a, b in zip(chords, chords[1:])) / max(1, len(chords)-1),
            "structure": structural, "decoded_score_valid": isinstance(score.to_dict(), dict)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", required=True)
    parser.add_argument("--midi-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--beats", type=int, default=8)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--tune-ngram", action="store_true")
    parser.add_argument("--lambda-data", type=float, default=1.0)
    parser.add_argument("--lambda-gttm", type=float, default=1.0)
    args = parser.parse_args()
    root = Path(args.bundle_dir)
    prior = load_trained_neural_prior(str(root), expected_edo=12)
    model = prior.model
    vocab = model.artifact_vocabularies
    splits = read_json(root / "dataset_split.json")
    recorded = read_json(root / "training_metrics.json")
    all_names = [n for key in ("train", "validation", "test") for n in splits[key]]
    if len(all_names) != len(set(all_names)):
        raise ValueError("Duplicate compositions in recorded split")
    loaded = {}
    for name in (("train", "validation", "test") if args.tune_ngram else ("train", "test")):
        files = [Path(args.midi_dir) / n for n in splits[name]]
        loaded[name], failures = load_split(files, vocab)
        if {x["file"] for x in failures} != {x["file"] for x in recorded["failed_files"][name]}:
            raise ValueError(f"Corpus failures changed for {name}")
    test = loaded["test"]
    if len(test) != recorded["test"]["transition_count"]:
        raise ValueError("Held-out transition count changed")
    arrays = prepare_arrays(loaded["train"], model.vocab_sizes)
    ngram = NGramPrior(vocab).fit(arrays)
    tuning = []
    if args.tune_ngram:
        validation = prepare_arrays(loaded["validation"], model.vocab_sizes)
        for alpha in (0.01, 0.1, 0.5, 1.0):
            for strength in (1, 5, 10, 20, 50, 100):
                candidate = NGramPrior(vocab, alpha=alpha, strength=strength).fit(arrays)
                result = metrics(candidate.score_arrays(validation))
                tuning.append({"alpha": alpha, "strength": strength, **result})
        tuning.sort(key=lambda row: (row["nll"], row["alpha"], row["strength"]))
        best = tuning[0]
        ngram = NGramPrior(vocab, alpha=best["alpha"], strength=best["strength"]).fit(arrays)
        print("Best validation NGram:", best, flush=True)
    neural_metrics = metrics(score_neural(model, test))
    if not math.isclose(neural_metrics["nll"], recorded["test"]["nll"], abs_tol=1e-5):
        raise ValueError("Restored model NLL does not match training report")
    uniform = sum(math.log(v) for v in model.vocab_sizes.values())
    report = {"dataset_split": splits, "train_transitions": len(loaded["train"]),
              "test_transitions": len(test), "neural_provenance": model.provenance,
              "ngram_config": {"order": 2, "alpha": ngram.alpha, "strength": ngram.strength},
              "offline": {"trained_neural": neural_metrics,
                          "ngram": metrics(ngram.score_transition_batch(test)),
                          "uniform_surrogate": {"nll": uniform, "perplexity": math.exp(uniform)},
                          "null_prior": {"nll": None, "perplexity": None, "neutral_score": 0.0}},
              "ngram_validation_trials": tuning, "graph_runs": []}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    def save():
        output.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    save()
    print(json.dumps(report["offline"], indent=2))
    for seed in args.seeds:
        for name, current in (("null", NullPrior()), ("ngram", ngram), ("neural", prior)):
            row = graph_run(current, vocab, seed, args.beats, args.lambda_data, args.lambda_gttm)
            row["prior"] = name
            report["graph_runs"].append(row)
            save()
            print(name, seed, "states", row["graph_states"], "converged", row["sb"]["converged"],
                  "unique chords", row["unique_chords"], "seconds", round(row["planning_seconds"], 3), flush=True)
    print("Saved comparison:", output)


if __name__ == "__main__":
    main()
