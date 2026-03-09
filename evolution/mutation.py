from __future__ import annotations

import random
from dataclasses import replace

from evolution.dna import ModelDNA


def _apply_single_mutation(dna: ModelDNA, rng: random.Random) -> ModelDNA:
    rng = rng or random.Random()
    next_dna = replace(dna)
    operations = []
    if rng.random() < dna.mutation_rate:
        operations.append(("layers", rng.choice([-1, 1])))
    if rng.random() < dna.mutation_rate:
        operations.append(("embed_dim", rng.choice([-dna.expansion_step, dna.expansion_step])))
    if rng.random() < dna.mutation_rate:
        operations.append(("heads", rng.choice([-1, 1])))

    if not operations:
        operations.append(rng.choice([("layers", 1), ("embed_dim", dna.expansion_step), ("heads", 1)]))

    for field_name, delta in operations:
        setattr(next_dna, field_name, getattr(next_dna, field_name) + delta)
    return next_dna.normalized()


def mutate_dna(dna: ModelDNA, rng: random.Random | None = None) -> ModelDNA:
    generator = rng or random.Random()
    return _apply_single_mutation(dna, generator)


def generate_candidate_dnas(
    dna: ModelDNA,
    candidate_count: int = 4,
    rng: random.Random | None = None,
) -> list[ModelDNA]:
    generator = rng or random.Random()
    candidates: list[ModelDNA] = []
    seen = {tuple(sorted(dna.to_dict().items()))}
    attempts = 0
    max_attempts = max(candidate_count * 8, 8)

    while len(candidates) < candidate_count and attempts < max_attempts:
        candidate = _apply_single_mutation(dna, generator)
        fingerprint = tuple(sorted(candidate.to_dict().items()))
        if fingerprint not in seen:
            candidates.append(candidate)
            seen.add(fingerprint)
        attempts += 1

    if not candidates:
        candidates.append(dna.with_updates(embed_dim=dna.embed_dim + dna.expansion_step))
    return candidates


mutate = mutate_dna
