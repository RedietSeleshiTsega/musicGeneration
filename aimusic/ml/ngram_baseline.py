"""Comparison-only first-order, factorized N-gram baseline for REQ-07."""
from __future__ import annotations

import numpy as np

from aimusic.ml.dataset import STREAM_FIELD_MAP, vocab_sizes_from_vocabularies
from aimusic.scoring.priors import PriorQuery, STRUCTURAL_STREAM_NAMES


class NGramPrior:
    """Smoothed bigram with count-dependent unigram interpolation.

    Uses the same finite token support as the neural model. No UNK bucket.
    """

    required_history_order = 1

    def __init__(self, vocabularies, alpha=0.1, strength=20.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive and finite")
        if not np.isfinite(strength) or strength <= 0:
            raise ValueError("strength must be positive and finite")
        self.sizes = vocab_sizes_from_vocabularies(vocabularies)
        self.alpha = float(alpha)
        self.strength = float(strength)
        self.log_tables = None

    def fit(self, arrays):
        """Count source/target pairs from the shared training split only."""
        tables = {}
        for stream in STRUCTURAL_STREAM_NAMES:
            size = self.sizes[stream]
            x = np.asarray(arrays[f"prev_{stream}"])
            y = np.asarray(arrays[f"next_{stream}"])
            if (x.ndim != 1 or x.shape != y.shape or not x.size
                    or x.dtype.kind not in "iu" or y.dtype.kind not in "iu"
                    or np.any(x < 0) or np.any(x >= size)
                    or np.any(y < 0) or np.any(y >= size)):
                raise ValueError(f"Invalid training tokens: {stream}")
            counts = np.bincount(x * size + y, minlength=size * size)
            counts = counts.reshape(size, size).astype(np.float64)
            totals = counts.sum(axis=1, keepdims=True)
            unigram = counts.sum(axis=0) + self.alpha
            unigram /= unigram.sum()
            bigram = (counts + self.alpha) / (totals + self.alpha * size)
            weight = totals / (totals + self.strength)
            probabilities = weight * bigram + (1 - weight) * unigram
            tables[stream] = np.log(probabilities)
        self.log_tables = tables
        return self

    def score_arrays(self, arrays):
        """Evaluate packed arrays without repeatedly extracting Python tokens."""
        if self.log_tables is None:
            raise RuntimeError("NGramPrior must be fitted before scoring")
        scores = None
        for stream in STRUCTURAL_STREAM_NAMES:
            x = np.asarray(arrays[f"prev_{stream}"])
            y = np.asarray(arrays[f"next_{stream}"])
            size = self.sizes[stream]
            if (x.ndim != 1 or x.shape != y.shape or x.dtype.kind not in "iu"
                    or y.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= size)
                    or np.any(y < 0) or np.any(y >= size)):
                raise ValueError(f"Invalid evaluation tokens: {stream}")
            values = self.log_tables[stream][x, y]
            if scores is None:
                scores = np.zeros(len(x), dtype=np.float64)
            if scores.shape != values.shape:
                raise ValueError("Inconsistent stream lengths")
            scores += values
        return scores

    def score_transition_batch(self, queries):
        if self.log_tables is None:
            raise RuntimeError("NGramPrior must be fitted before scoring")
        queries = tuple(queries)
        scores = np.zeros(len(queries), dtype=np.float64)
        for stream in STRUCTURAL_STREAM_NAMES:
            prev_field, next_field = STREAM_FIELD_MAP[stream]
            x = np.array([getattr(q.prev_event, prev_field) for q in queries], dtype=np.int64)
            y = np.array([getattr(q.next_event, next_field) for q in queries], dtype=np.int64)
            size = self.sizes[stream]
            if np.any(x < 0) or np.any(x >= size) or np.any(y < 0) or np.any(y >= size):
                raise ValueError(f"Invalid inference tokens: {stream}")
            scores += self.log_tables[stream][x, y]
        return tuple(float(s) for s in scores)

    def score_transition(self, query):
        return self.score_transition_batch((query,))[0]

    def logp_next(self, prev_state, next_state, t, context=None):
        return self.score_transition(PriorQuery(prev_state, next_state, t, context).tokenize())

    def logp_next_batch(self, queries):
        return self.score_transition_batch(q.tokenize() for q in queries)
