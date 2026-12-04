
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
    pack_tokenized_batch,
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


def split_midi_files(midi_dir, max_files, seed):
    """Split compositions before extracting transitions."""

    files = sorted(Path(midi_dir).glob("*.mid"))

    if max_files < 10:
        raise ValueError("Use at least 10 MIDI files.")

    if len(files) < max_files:
        raise ValueError(
            f"Requested {max_files} files, "
            f"but found only {len(files)}."
        )

    rng = np.random.default_rng(seed)

    indices = rng.permutation(len(files))[:max_files]

    files = [files[i] for i in indices]

    train_end = int(len(files) * 0.8)
    val_end = int(len(files) * 0.9)

    return {
        "train": files[:train_end],
        "validation": files[train_end:val_end],
        "test": files[val_end:],
    }


def load_split(files, vocabularies):
    """Convert MIDI compositions into tokenized transitions."""

    queries = []
    failures = []

    for index, path in enumerate(files):

        try:
            grid = parse_midi_beats(path)

            states = annotate_beat_grid(
                grid,
                vocabularies,
                edo=12,
            )

            transitions = build_transition_examples(
                states,
                history_len=1,
                future_hint_len=0,
            )

            if not transitions:
                raise ValueError("No usable transitions.")

            queries.extend(
                examples_to_tokenized(transitions)
            )

        except Exception as exc:
            failures.append({
                "file": path.name,
                "error": str(exc),
            })

            print(f"Failed: {path.name}: {exc}")

        if (index + 1) % 10 == 0:
            print(
                f"Processed {index + 1}/{len(files)} files"
            )

    if not queries:
        raise ValueError("No usable training examples.")

    return queries, failures


def prepare_arrays(queries, vocab_sizes):
    """Prepare only the arrays consumed by the neural model."""

    packed = pack_tokenized_batch(
        queries,
        vocab_sizes,
    )

    arrays = {}

    for stream, size in vocab_sizes.items():

        for prefix in ("prev", "next"):

            name = f"{prefix}_{stream}"

            values = np.asarray(packed[name])

            if np.any(values < 0) or np.any(values >= size):
                raise ValueError(
                    f"Invalid token ID in {name}"
                )

            arrays[name] = values

    return arrays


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

    parser.add_argument(
        "--seed", type=int, default=42
    )

    args = parser.parse_args()

    if args.epochs <= 0 or args.batch_size <= 0:
        parser.error("Epochs and batch size must be positive.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    style = StyleConfig()

    vocabularies = build_default_vocabularies(style)

    vocab_sizes = vocab_sizes_from_vocabularies(
        vocabularies
    )

    splits = split_midi_files(
        args.midi_dir,
        args.max_files,
        args.seed,
    )

    datasets = {}
    failures = {}

    for name, files in splits.items():

        print(f"\nLoading {name}: {len(files)} songs")

        queries, failed = load_split(
            files,
            vocabularies,
        )

        datasets[name] = prepare_arrays(
            queries,
            vocab_sizes,
        )

        failures[name] = failed

        print(f"{name}: {len(queries)} transitions")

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
    )

    rng = np.random.default_rng(args.seed)

    best_val_loss = float("inf")
    best_epoch = None
    history = []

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
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": 0.001,
        "best_epoch": best_epoch,
        "best_validation_nll": best_val_loss,
        "history": history,
        "test": test_metrics,
        "failed_files": failures,
    }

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
