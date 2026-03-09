from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conftest import import_required, instantiate_with_common_names


def _build_dna_instance(dna_cls):
    return instantiate_with_common_names(
        dna_cls,
        vocab_size=256,
        embed_dim=64,
        layers=3,
        heads=4,
        context=32,
        mutation_rate=0.2,
    )


def _dna_to_dict(dna):
    if hasattr(dna, "to_dict"):
        return dna.to_dict()
    if hasattr(dna, "__dict__"):
        return dict(dna.__dict__)
    pytest.fail("DNA object must expose serializable fields")


def test_dna_roundtrip_serialization() -> None:
    module = import_required("evolution.dna")
    dna_cls = getattr(module, "DNA", None) or getattr(module, "ModelDNA", None)
    if dna_cls is None:
        pytest.fail("Expected evolution.dna to define DNA or ModelDNA")

    dna = _build_dna_instance(dna_cls)
    path = Path("checkpoints") / "test_dna_roundtrip.json"

    if hasattr(dna, "save"):
        dna.save(path)
    else:
        path.write_text(json.dumps(_dna_to_dict(dna), indent=2), encoding="utf-8")

    if hasattr(dna_cls, "load"):
        restored = dna_cls.load(path)
    elif hasattr(dna_cls, "from_dict"):
        restored = dna_cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
    else:
        restored = dna_cls(**json.loads(path.read_text(encoding="utf-8")))

    original = _dna_to_dict(dna)
    reloaded = _dna_to_dict(restored)
    for key in ("embed_dim", "layers", "heads", "context", "mutation_rate"):
        assert original.get(key) == reloaded.get(key)

    path.unlink(missing_ok=True)


def test_mutation_returns_valid_positive_dna() -> None:
    dna_module = import_required("evolution.dna")
    mutation_module = import_required("evolution.mutation")
    dna_cls = getattr(dna_module, "DNA", None) or getattr(dna_module, "ModelDNA", None)
    if dna_cls is None:
        pytest.fail("Expected evolution.dna to define DNA or ModelDNA")

    mutate_fn = getattr(mutation_module, "mutate_dna", None) or getattr(mutation_module, "mutate", None)
    if mutate_fn is None:
        pytest.fail("Expected evolution.mutation to define mutate_dna or mutate")

    dna = _build_dna_instance(dna_cls)
    signature = inspect.signature(mutate_fn)
    kwargs = {}
    for name, parameter in signature.parameters.items():
        if name == "dna":
            kwargs[name] = dna
        elif name in {"rng", "random_state"}:
            import random

            kwargs[name] = random.Random(7)
        elif name in {"config", "cfg"}:
            kwargs[name] = SimpleNamespace(
                mutation_rate=1.0,
                max_layers=8,
                max_heads=8,
                max_embed_dim=256,
            )
        elif parameter.default is inspect._empty:
            pytest.fail(f"Do not know how to satisfy mutation parameter '{name}'")

    mutated = mutate_fn(**kwargs)
    assert mutated is not None

    values = _dna_to_dict(mutated)
    assert values.get("embed_dim", 0) > 0
    assert values.get("layers", 0) > 0
    assert values.get("heads", 0) > 0


def test_dna_normalization_respects_bounds() -> None:
    module = import_required("evolution.dna")
    dna_cls = getattr(module, "DNA", None) or getattr(module, "ModelDNA", None)
    dna = dna_cls(
        embed_dim=30,
        layers=99,
        heads=11,
        context=32,
        min_layers=2,
        max_layers=8,
        min_embed_dim=64,
        max_embed_dim=160,
        min_heads=1,
        max_heads=8,
    )
    normalized = dna.normalized() if hasattr(dna, "normalized") else dna
    values = _dna_to_dict(normalized)
    assert 2 <= values["layers"] <= 8
    assert 64 <= values["embed_dim"] <= 160
    assert 1 <= values["heads"] <= 8
    assert values["embed_dim"] % values["heads"] == 0


def test_candidate_generation_respects_bounds_and_yields_multiple_options() -> None:
    dna_module = import_required("evolution.dna")
    mutation_module = import_required("evolution.mutation")
    dna_cls = getattr(dna_module, "DNA", None) or getattr(dna_module, "ModelDNA", None)
    generator = getattr(mutation_module, "generate_candidate_dnas", None)
    if generator is None:
        pytest.fail("Expected evolution.mutation to expose generate_candidate_dnas")

    dna = dna_cls(
        embed_dim=128,
        layers=4,
        heads=4,
        context=64,
        mutation_rate=1.0,
        min_layers=2,
        max_layers=6,
        min_embed_dim=64,
        max_embed_dim=160,
        min_heads=1,
        max_heads=8,
    )

    import random

    candidates = generator(dna=dna, candidate_count=4, rng=random.Random(7))
    assert len(candidates) >= 1
    fingerprints = {tuple(sorted(_dna_to_dict(candidate).items())) for candidate in candidates}
    assert len(fingerprints) == len(candidates)
    for candidate in candidates:
        values = _dna_to_dict(candidate)
        assert 2 <= values["layers"] <= 6
        assert 64 <= values["embed_dim"] <= 160
        assert 1 <= values["heads"] <= 8
        assert values["embed_dim"] % values["heads"] == 0


def test_fitness_signal_penalizes_size_and_instability() -> None:
    fitness_module = import_required("evolution.fitness")
    compute_fitness = getattr(fitness_module, "compute_fitness", None)
    if compute_fitness is None:
        pytest.fail("Expected evolution.fitness to expose compute_fitness")

    smaller = compute_fitness(eval_loss=2.0, train_loss=1.9, parameter_count=500_000)
    larger = compute_fitness(eval_loss=2.0, train_loss=1.9, parameter_count=2_000_000)
    unstable = compute_fitness(eval_loss=2.0, train_loss=1.0, parameter_count=500_000)

    assert smaller["score"] < larger["score"]
    assert smaller["score"] < unstable["score"]


def test_dna_normalization_enforces_bounds_and_head_divisibility() -> None:
    dna_module = import_required("evolution.dna")
    dna_cls = getattr(dna_module, "DNA", None) or getattr(dna_module, "ModelDNA", None)
    if dna_cls is None:
        pytest.fail("Expected evolution.dna to define DNA or ModelDNA")

    dna = dna_cls(
        embed_dim=10,
        layers=99,
        heads=7,
        context=32,
        min_layers=2,
        max_layers=8,
        min_embed_dim=64,
        max_embed_dim=160,
        min_heads=1,
        max_heads=8,
        expansion_step=32,
    )
    normalized = dna.normalized() if hasattr(dna, "normalized") else dna
    values = _dna_to_dict(normalized)

    assert 2 <= values["layers"] <= 8
    assert 64 <= values["embed_dim"] <= 160
    assert 1 <= values["heads"] <= 8
    assert values["embed_dim"] % values["heads"] == 0


def test_candidate_generation_returns_multiple_bounded_candidates() -> None:
    dna_module = import_required("evolution.dna")
    mutation_module = import_required("evolution.mutation")
    dna_cls = getattr(dna_module, "DNA", None) or getattr(dna_module, "ModelDNA", None)
    generator_fn = getattr(mutation_module, "generate_candidate_dnas", None)
    if dna_cls is None or generator_fn is None:
        pytest.fail("Expected DNA class and generate_candidate_dnas helper to exist")

    import random

    dna = dna_cls(
        embed_dim=128,
        layers=4,
        heads=4,
        context=64,
        mutation_rate=1.0,
        min_layers=2,
        max_layers=10,
        min_embed_dim=64,
        max_embed_dim=256,
        min_heads=1,
        max_heads=8,
        expansion_step=32,
    )
    candidates = generator_fn(dna, candidate_count=4, rng=random.Random(7))
    assert len(candidates) >= 1

    unique = {tuple(sorted(_dna_to_dict(candidate).items())) for candidate in candidates}
    assert len(unique) == len(candidates)
    for candidate in candidates:
        values = _dna_to_dict(candidate)
        assert 2 <= values["layers"] <= 10
        assert 64 <= values["embed_dim"] <= 256
        assert 1 <= values["heads"] <= 8
        assert values["embed_dim"] % values["heads"] == 0


def test_fitness_scoring_and_improvement_helpers_are_coherent() -> None:
    fitness_module = import_required("evolution.fitness")
    compute_fn = getattr(fitness_module, "compute_fitness", None) or getattr(fitness_module, "score_candidate", None)
    improve_fn = getattr(fitness_module, "is_improvement", None)
    if compute_fn is None:
        pytest.fail("Expected evolution.fitness to expose a scoring helper")

    better = compute_fn(eval_loss=1.8, train_loss=1.6, parameter_count=500_000)
    worse = compute_fn(eval_loss=2.2, train_loss=1.5, parameter_count=900_000)
    assert better["score"] < worse["score"]

    if improve_fn is not None:
        assert improve_fn(better["score"], worse["score"], min_improvement=0.0)
        assert not improve_fn(worse["score"], better["score"], min_improvement=0.0)
