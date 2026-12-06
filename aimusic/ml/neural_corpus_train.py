from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import jax.numpy as jnp

from flax import serialization

from aimusic.core.config import StyleConfig
from aimusic.core.vocab import build_default_vocabularies

from aimusic.ml.midi_ingest import parse_midi_beats
from aimusic.ml.annotate import annotate_beat_grid

from aimusic.ml.dataset import (
    build_transition_examples,
    examples_to_tokenized,
    STREAM_FIELD_MAP,
    vocab_sizes_from_vocabularies,
)

from aimusic.ml.vocab_export import (
    export_vocabularies_json,
)

from aimusic.ml.neural_model import create_model

from aimusic.ml.neural_train import (
    create_train_state,
    train_step,
    evaluate_batch,
)


def split_midi_files(midi_dir, max_files, seed, *, preserve_split=None):
    """Split by song; optionally preserve every prior split assignment."""
    root = Path(midi_dir)
    if not root.is_dir():
        raise ValueError(f"MIDI directory not found: {root}")
    files = sorted(root.glob("*.mid"))
    max_files = len(files) if max_files is None else max_files
    if not 10 <= max_files <= len(files):
        raise ValueError(f"Requested {max_files} files; available: {len(files)} (minimum 10).")
    rng = np.random.default_rng(seed)
    labels = ("train", "validation", "test")
    targets = (int(max_files * 0.8), int(max_files * 0.9) - int(max_files * 0.8),
               max_files - int(max_files * 0.9))
    if preserve_split is None:
        shuffled = [files[i] for i in rng.permutation(len(files))[:max_files]]
        a, b, _ = targets
        return dict(zip(labels, (shuffled[:a], shuffled[a:a+b], shuffled[a+b:])))
    old = json.loads(Path(preserve_split).read_text(encoding="utf-8"))
    by_name = {p.name: p for p in files}
    if not isinstance(old, dict) or any(not isinstance(old.get(k), list) for k in labels):
        raise ValueError("Preserved split must contain train, validation and test lists.")
    names = [name for k in labels for name in old[k]]
    if any(not isinstance(n, str) or n not in by_name for n in names):
        raise ValueError("Preserved split contains missing or invalid song names.")
    if len(names) != len(set(names)):
        raise ValueError("Preserved split contains duplicate songs.")
    if any(len(old[k]) > n for k, n in zip(labels, targets)):
        raise ValueError("Requested size cannot preserve old assignments at the 80/10/10 ratio.")
    used = set(names)
    remaining = [p for p in files if p.name not in used]
    remaining = [remaining[i] for i in rng.permutation(len(remaining))]
    splits = {}
    cursor = 0
    for k, target in zip(labels, targets):
        needed = target - len(old[k])
        splits[k] = [by_name[n] for n in old[k]] + remaining[cursor:cursor + needed]
        cursor += needed
    return splits


def _song_queries(path, vocabularies):
    states = annotate_beat_grid(parse_midi_beats(path), vocabularies, edo=12)
    transitions = build_transition_examples(states, history_len=1, future_hint_len=0)
    if not transitions:
        raise ValueError("No usable transitions.")
    return examples_to_tokenized(transitions)


def _collect_split(files, vocabularies, consume):
    failures = []
    for index, path in enumerate(files):
        try:
            queries = _song_queries(path, vocabularies)
        except Exception as exc:
            failures.append({"file": path.name, "error": str(exc)})
            print(f"Failed: {path.name}: {exc}", flush=True)
        else:
            # Do not silently skip invalid token arrays or programming errors here.
            consume(path, queries)
        if (index + 1) % 10 == 0 or index + 1 == len(files):
            print(f"Processed {index + 1}/{len(files)} files", flush=True)
    return failures


def load_split(files, vocabularies):
    """Retain the existing tokenized-query API for comparison tools."""
    queries = []
    failures = _collect_split(files, vocabularies, lambda path, q: queries.extend(q))
    if not queries:
        raise ValueError("No usable training examples.")
    return queries, failures


def prepare_arrays(queries, vocab_sizes):
    """Prepare only the model inputs and targets, directly on the host."""
    queries = tuple(queries)
    if not queries:
        raise ValueError("No usable training examples.")
    arrays = {}
    for stream, size in vocab_sizes.items():
        for prefix, event, field in zip(("prev", "next"), ("prev_event", "next_event"),
                                        STREAM_FIELD_MAP[stream]):
            name = f"{prefix}_{stream}"
            values = np.fromiter((getattr(getattr(q, event), field) for q in queries),
                                 dtype=np.int32, count=len(queries))
            if np.any(values < 0) or np.any(values >= size):
                raise ValueError(f"Invalid token ID in {name}")
            arrays[name] = values
    return arrays


def load_split_arrays(files, vocabularies, vocab_sizes, *, reference_names=()):
    """Keep compact arrays rather than tokenized objects for the full corpus."""
    chunks = []
    reference_chunks = []
    reference_names = set(reference_names)

    def consume(path, queries):
        arrays = prepare_arrays(queries, vocab_sizes)
        chunks.append(arrays)
        if path.name in reference_names:
            reference_chunks.append(arrays)

    failures = _collect_split(files, vocabularies, consume)
    if not chunks:
        raise ValueError("No usable training examples.")

    def combine(parts):
        return {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}

    if reference_names and not reference_chunks:
        raise ValueError("No usable original held-out songs.")
    return combine(chunks), failures, combine(reference_chunks) if reference_chunks else None


def make_batches(arrays, batch_size, indices=None):
    """Produce batches of token arrays."""

    count = len(next(iter(arrays.values())))

    if indices is None:
        indices = np.arange(count)

    for start in range(0, count, batch_size):

        selected = indices[start:start + batch_size]

        yield {
            name: jnp.asarray(values[selected])
            for name, values in arrays.items()
        }


def evaluate_dataset(state, arrays, batch_size):
    """Calculate average NLL over all transitions."""

    total_loss = 0.0
    total_count = 0
    stream_totals = {}

    for batch in make_batches(arrays, batch_size):

        loss, stream_losses = evaluate_batch(
            state,
            batch,
        )

        count = len(next(iter(batch.values())))

        total_loss += float(loss) * count
        total_count += count

        for stream, value in stream_losses.items():
            stream_totals[stream] = (
                stream_totals.get(stream, 0.0)
                + float(value) * count
            )

    nll = total_loss / total_count

    return {
        "nll": nll,
        "perplexity": float(np.exp(nll)),
        "transition_count": total_count,
        "stream_nll": {
            stream: value / total_count
            for stream, value in stream_totals.items()
        },
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--midi-dir", required=True)
    parser.add_argument("--output", required=True)

    parser.add_argument(
        "--max-files", type=int, default=100
    )

    parser.add_argument(
        "--epochs", type=int, default=10
    )

    parser.add_argument(
        "--batch-size", type=int, default=128
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--all-files", action="store_true",
                        help="Use all .mid files in the specified directory.")
    parser.add_argument("--preserve-split", default=None,
                        help="Previous dataset_split.json; preserve all assignments.")
    parser.add_argument("--patience", type=int, default=0,
                        help="Stop after this many epochs without significant improvement; 0 disables.")
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--learning-rate", type=float, default=0.001)

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive.")

    if args.patience < 0 or not np.isfinite(args.min_delta) or args.min_delta < 0:
        parser.error("Patience and min-delta must be nonnegative and finite.")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Learning rate must be positive and finite.")
    output = Path(args.output)

    style = StyleConfig()

    vocabularies = build_default_vocabularies(style)

    vocab_sizes = vocab_sizes_from_vocabularies(
        vocabularies
    )

    splits = split_midi_files(
        args.midi_dir,
        None if args.all_files else args.max_files,
        args.seed,
        preserve_split=args.preserve_split,
    )
    reference_names = []
    if args.preserve_split:
        reference_names = json.loads(Path(args.preserve_split).read_text(encoding="utf-8"))["test"]
    output.mkdir(parents=True, exist_ok=False)

    datasets = {}
    failures = {}
    reference_test = None
    for name, files in splits.items():
        print(f"\nLoading {name}: {len(files)} songs", flush=True)
        arrays, failed, reference = load_split_arrays(
            files, vocabularies, vocab_sizes,
            reference_names=reference_names if name == "test" else (),
        )
        datasets[name] = arrays
        failures[name] = failed
        if name == "test":
            reference_test = reference
        print(f"{name}: {len(arrays['prev_chord'])} transitions", flush=True)

    model = create_model(vocab_sizes)

    first_batch = next(
        make_batches(
            datasets["train"],
            args.batch_size,
        )
    )

    state = create_train_state(
        model,
        first_batch,
        seed=args.seed,
        learning_rate=args.learning_rate,
    )

    rng = np.random.default_rng(args.seed)

    best_val_loss = float("inf")
    best_epoch = None
    history = []
    patience_reference = float("inf")
    stale_epochs = 0
    stopped_early = False

    weights_path = output / "weights.msgpack"

    for epoch in range(1, args.epochs + 1):

        train_count = len(
            datasets["train"]["prev_chord"]
        )

        indices = rng.permutation(train_count)

        total_loss = 0.0
        total_count = 0

        for batch in make_batches(
            datasets["train"],
            args.batch_size,
            indices,
        ):

            state, loss, _ = train_step(
                state,
                batch,
            )

            count = len(
                next(iter(batch.values()))
            )

            total_loss += float(loss) * count
            total_count += count

        train_loss = total_loss / total_count

        validation = evaluate_dataset(
            state,
            datasets["validation"],
            args.batch_size,
        )

        val_loss = validation["nll"]

        if not np.isfinite(train_loss + val_loss):
            raise RuntimeError(
                "Non-finite training or validation loss."
            )

        history.append({
            "epoch": epoch,
            "train_nll": train_loss,
            "validation_nll": val_loss,
        })

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train NLL={train_loss:.4f} | "
            f"validation NLL={val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch

            weights_path.write_bytes(
                serialization.to_bytes(state.params)
            )

        # Keep the exact best checkpoint even for improvements smaller than min_delta.
        if val_loss < patience_reference - args.min_delta:
            patience_reference = val_loss
            stale_epochs = 0
        else:
            stale_epochs += 1
        if args.patience and stale_epochs >= args.patience:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.", flush=True)
            break

    # Restore the best validation checkpoint.
    best_params = serialization.from_bytes(
        state.params,
        weights_path.read_bytes(),
    )

    state = state.replace(params=best_params)

    test_metrics = evaluate_dataset(
        state,
        datasets["test"],
        args.batch_size,
    )

    model_config = {
        "model_family": "flax_factorized_mlp",
        "model_version": "1.0.0",
        "embedding_dim": 32,
        "hidden_dim": 128,
        "vocab_sizes": vocab_sizes,
        "edo": 12,
        "context_length": 1,
        "factorization_mode": "factorized",
        "dtype": "float32",
        "future_hint_length": 0,
    }

    metrics = {
        "seed": args.seed,
        "epochs": len(history),
        "max_epochs": args.epochs,
        "patience": args.patience,
        "min_delta": args.min_delta,
        "stopped_early": stopped_early,
        "training_transitions": len(datasets["train"]["prev_chord"]),
        "validation_transitions": len(datasets["validation"]["prev_chord"]),
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "best_epoch": best_epoch,
        "best_validation_nll": best_val_loss,
        "history": history,
        "test": test_metrics,
        "failed_files": failures,
    }

    if reference_test is not None:
        metrics["original_test"] = evaluate_dataset(state, reference_test, args.batch_size)
        metrics["original_test_piece_ids"] = reference_names
        print("Original held-out NLL:", metrics["original_test"]["nll"])
        print("Original held-out perplexity:", metrics["original_test"]["perplexity"])

    documents = {
        "model_config.json": model_config,
        "training_metrics.json": metrics,
        "vocabularies.json": export_vocabularies_json(
            vocabularies,
            style,
        ),
        "dataset_split.json": {
            name: [path.name for path in files]
            for name, files in splits.items()
        },
    }

    for filename, document in documents.items():

        (output / filename).write_text(
            json.dumps(document, indent=2),
            encoding="utf-8",
        )

    print("\nTraining complete.")
    print("Best epoch:", best_epoch)
    print("Test NLL:", test_metrics["nll"])
    print("Test perplexity:", test_metrics["perplexity"])
    print("Checkpoint saved to:", weights_path)


if __name__ == "__main__":
    main()
