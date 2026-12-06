"""REQ-07 acceptance tests using a small locally trained checkpoint."""
import json
import math
import shutil

import numpy as np
import pytest

jax = pytest.importorskip('jax')
jnp = pytest.importorskip('jax.numpy')
serialization = pytest.importorskip('flax.serialization')
pytest.importorskip('optax')

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState
from aimusic.core.vocab import build_default_vocabularies
from aimusic.ml.dataset import vocab_sizes_from_vocabularies
from aimusic.ml.inference import load_trained_neural_prior
from aimusic.ml.neural_adapter import PriorRuntimeConfig
from aimusic.ml.neural_artifacts import PriorArtifactError, create_manifest
from aimusic.ml.neural_model import create_model
from aimusic.ml.neural_train import create_train_state, train_step
from aimusic.ml.vocab_export import export_vocabularies_json
from aimusic.scoring.priors import NullPrior, PriorQuery


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


def state(chord=0):
    return BeatState(meter_id=0, beat_in_bar=0, boundary_lvl=0,
                     key_id=0, chord_id=chord, role_id=0,
                     head_id=0, groove_id=0)


@pytest.fixture(scope='module')
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp('trained_neural')
    style = StyleConfig()
    vocab = build_default_vocabularies(style)
    sizes = vocab_sizes_from_vocabularies(vocab)
    model = create_model(sizes, embedding_dim=8, hidden_dim=16)
    batch = {f'{side}_{stream}': jnp.zeros(20, dtype=jnp.int32)
             for side in ('prev', 'next') for stream in sizes}
    batch['next_chord'] = jnp.asarray([0]*16 + [1]*3 + [2], dtype=jnp.int32)
    with jax.default_device(jax.devices('cpu')[0]):
        trained = create_train_state(model, batch, seed=42, learning_rate=0.01)
        for _ in range(150):
            trained, _, _ = train_step(trained, batch)
        (root / 'weights.msgpack').write_bytes(serialization.to_bytes(trained.params))
    write_json(root / 'model_config.json', dict(
        model_family='flax_factorized_mlp', model_version='1.0.0',
        embedding_dim=8, hidden_dim=16, vocab_sizes=sizes, edo=12,
        context_length=1, factorization_mode='factorized', dtype='float32',
        future_hint_length=0))
    write_json(root / 'vocabularies.json', export_vocabularies_json(vocab, style))
    write_json(root / 'training_metrics.json', {'seed': 42, 'synthetic': True})
    write_json(root / 'dataset_split.json', {'train': [], 'validation': [], 'test': []})
    create_manifest(root)
    return root


def load(bundle, cache_size=4, **kwargs):
    return load_trained_neural_prior(str(bundle), runtime=PriorRuntimeConfig(
        device='cpu', dtype='float32', batch_size=8, cache_size=cache_size), **kwargs)


def test_trained_checkpoint_ranking(bundle):
    prior = load(bundle)
    scores = [prior.logp_next(state(), state(chord), 0) for chord in range(3)]
    assert all(math.isfinite(s) for s in scores)
    assert scores[0] > scores[1] > scores[2]
    assert NullPrior().logp_next(state(), state(), 0) == 0
    assert prior.model.diagnostics()['effective_mode'] == 'trained_neural'


def test_scalar_batch_cache_and_repeatability(bundle):
    prior = load(bundle)
    queries = tuple(PriorQuery(state(i % 3), state(i % 4), i) for i in range(20))
    scalar = [prior.logp_next(q.prev_state, q.next_state, q.time_index, q.context)
              for q in queries]
    batch = prior.logp_next_batch(queries)
    np.testing.assert_allclose(batch, scalar, atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(prior.logp_next_batch(queries), batch, atol=1e-5, rtol=1e-5)
    uncached = load(bundle, cache_size=0)
    np.testing.assert_allclose(uncached.logp_next_batch(queries), batch, atol=1e-5, rtol=1e-5)
    assert uncached.model.diagnostics()['cache_entries'] == 0
    assert prior.model.diagnostics()['cache_hits'] > 0
    assert prior.logp_next_batch(()) == ()


def test_cache_bound(bundle):
    prior = load(bundle, cache_size=2)
    for chord in range(6):
        prior.logp_next(state(chord), state(), 0)
        assert prior.model.diagnostics()['cache_entries'] <= 2


@pytest.mark.parametrize('kwargs', [{'expected_edo': 19}, {'memory_order': 2},
    {'expected_style': StyleConfig(allowed_meters=('4/4',), groove_families=('straight',))}])
def test_incompatible_runtime(bundle, kwargs):
    with pytest.raises(PriorArtifactError):
        load(bundle, **kwargs)


@pytest.mark.parametrize('filename', ['weights.msgpack', 'vocabularies.json', 'model_config.json'])
def test_tampered_artifact(bundle, tmp_path, filename):
    copy = tmp_path / 'bundle'
    shutil.copytree(bundle, copy)
    with (copy / filename).open('ab') as handle:
        handle.write(b'\ncorrupted')
    with pytest.raises(PriorArtifactError):
        load(copy)


def test_invalid_vocabulary_even_with_fresh_hashes(bundle, tmp_path):
    copy = tmp_path / 'bundle'
    shutil.copytree(bundle, copy)
    path = copy / 'vocabularies.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    data['chord'][0]['label'] = 'incorrect-token-label'
    write_json(path, data)
    create_manifest(copy)
    with pytest.raises(PriorArtifactError):
        load(copy)


def test_manifest_version_rejection(bundle, tmp_path):
    copy = tmp_path / 'bundle'
    shutil.copytree(bundle, copy)
    path = copy / 'manifest.json'
    data = json.loads(path.read_text(encoding='utf-8'))
    data['manifest_version'] = 999
    write_json(path, data)
    with pytest.raises(PriorArtifactError):
        load(copy)


def test_runtime_validation():
    for kwargs in ({'dtype': 'float16'}, {'batch_size': 0}, {'cache_size': -1},
                   {'deterministic': False}):
        with pytest.raises(ValueError):
            PriorRuntimeConfig(**kwargs)
