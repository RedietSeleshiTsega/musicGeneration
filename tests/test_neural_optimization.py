"""Regression checks for inference buckets and preserved corpus splits."""
import json

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("flax")
pytest.importorskip("optax")

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.dataset import (
    build_transition_examples,
    examples_to_tokenized,
    pack_tokenized_batch,
    vocab_sizes_from_vocabularies,
)
from aimusic.ml.neural_adapter import inference_bucket_size
from aimusic.ml.neural_corpus_train import prepare_arrays, split_midi_files


def test_batch_buckets():
    for maximum in (1, 7, 8, 128):
        buckets = [inference_bucket_size(n, maximum) for n in range(1, maximum + 1)]
        assert all(n <= b <= maximum for n, b in enumerate(buckets, start=1))
        assert all(b == maximum or b & (b - 1) == 0 for b in buckets)
    assert inference_bucket_size(1, 128) == 1
    assert inference_bucket_size(3, 128) == 4
    assert inference_bucket_size(5, 7) == 7
    with pytest.raises(ValueError):
        inference_bucket_size(0, 128)
    with pytest.raises(ValueError):
        inference_bucket_size(129, 128)


def test_preserve_song_assignments(tmp_path):
    midi = tmp_path / "midi"
    midi.mkdir()
    for n in range(100):
        (midi / f"{n:03}.mid").touch()
    original = split_midi_files(midi, 20, 42)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({k: [p.name for p in v] for k, v in original.items()}))
    expanded = split_midi_files(midi, None, 42, preserve_split=split)
    assert [len(expanded[k]) for k in ("train", "validation", "test")] == [80, 10, 10]
    assert expanded == split_midi_files(midi, None, 42, preserve_split=split)
    for name, files in original.items():
        assert expanded[name][:len(files)] == files
    all_files = [p for files in expanded.values() for p in files]
    assert len(set(all_files)) == len(all_files) == 100
    assert not set(original["test"]) & set(expanded["train"])
    assert not set(original["validation"]) & set(expanded["train"])


def test_reject_overlapping_preserved_split(tmp_path):
    for n in range(20):
        (tmp_path / f"{n:03}.mid").touch()
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": ["000.mid"], "validation": ["001.mid"], "test": ["000.mid"]}))
    with pytest.raises(ValueError, match="duplicate"):
        split_midi_files(tmp_path, None, 42, preserve_split=split)


def test_compact_arrays_match_canonical_packing():
    vocab = build_default_vocabularies(StyleConfig())
    sizes = vocab_sizes_from_vocabularies(vocab)
    states = [BeatState(meter_id=0, beat_in_bar=i % 4, boundary_lvl=0,
                        key_id=0, chord_id=i, role_id=0, head_id=0, groove_id=0)
              for i in range(4)]
    queries = examples_to_tokenized(build_transition_examples(states, history_len=1, future_hint_len=0))
    expected = pack_tokenized_batch(queries, sizes)
    actual = prepare_arrays(queries, sizes)
    assert set(actual) == {f"{side}_{stream}" for side in ("prev", "next") for stream in sizes}
    for name, values in actual.items():
        assert values.dtype == np.int32
        np.testing.assert_array_equal(values, np.asarray(expected[name]))
