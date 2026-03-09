from __future__ import annotations

import random
from pathlib import Path

from core.logger import get_logger
from core.utils import count_parameters
from data.dataloader import build_dataloader
from data.text_loader import split_text
from evaluation.perplexity import perplexity_from_loss
from evolution.dna import ModelDNA
from evolution.expansion import expand_model
from evolution.fitness import compute_fitness, is_improvement
from evolution.mutation import generate_candidate_dnas
from model.bytellm import ByteLLM
from training.checkpoint import save_checkpoint
from training.train_loop import run_training


class EvolutionEngine:
    def __init__(
        self,
        text: str,
        dna,
        batch_size: int,
        stride: int,
        learning_rate: float,
        weight_decay: float,
        train_steps: int,
        generations: int,
        checkpoint_dir: str | Path,
        candidate_count: int = 4,
        candidate_train_steps: int | None = None,
        size_penalty: float = 0.02,
        instability_penalty: float = 0.1,
        min_improvement: float = 0.0,
        eval_ratio: float = 0.1,
        seed: int | None = None,
    ) -> None:
        self.train_text, self.eval_text = split_text(
            text,
            eval_ratio=eval_ratio,
            min_eval_chars=max(dna.context * 8, 256),
        )
        self.dna = dna.normalized()
        self.batch_size = batch_size
        self.stride = stride
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.train_steps = train_steps
        self.generations = generations
        self.checkpoint_dir = Path(checkpoint_dir)
        self.candidate_count = candidate_count
        self.candidate_train_steps = candidate_train_steps or max(1, train_steps // 2)
        self.size_penalty = size_penalty
        self.instability_penalty = instability_penalty
        self.min_improvement = min_improvement
        self.logger = get_logger("evolution")
        self.rng = random.Random(seed)

    def _build_loaders(self, dna) -> tuple:
        train_loader = build_dataloader(
            text=self.train_text,
            context=dna.context,
            batch_size=self.batch_size,
            stride=self.stride,
            shuffle=True,
        )
        eval_loader = build_dataloader(
            text=self.eval_text,
            context=dna.context,
            batch_size=self.batch_size,
            stride=max(dna.context, self.stride),
            shuffle=False,
        )
        return train_loader, eval_loader

    def _train_and_score(
        self,
        model: ByteLLM,
        dna,
        generation: int,
        stage: str,
        max_steps: int | None = None,
    ) -> dict:
        train_loader, eval_loader = self._build_loaders(dna)
        result = run_training(
            model=model,
            train_loader=train_loader,
            eval_loader=eval_loader,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            max_steps=max_steps or self.train_steps,
        )
        train_loss = result["train"]["loss"]
        eval_loss = result["eval"]["loss"]
        parameter_count = count_parameters(result["model"])
        fitness = compute_fitness(
            eval_loss=eval_loss,
            train_loss=train_loss,
            parameter_count=parameter_count,
            size_penalty=self.size_penalty,
            instability_penalty=self.instability_penalty,
        )
        record = {
            "generation": generation,
            "stage": stage,
            "dna": dna.to_dict(),
            "train": result["train"],
            "eval": result["eval"],
            "perplexity": perplexity_from_loss(eval_loss),
            "fitness": fitness,
            "model": {"parameters": parameter_count},
        }
        return {
            "model": result["model"],
            "optimizer": result["optimizer"],
            "record": record,
            "fitness_score": fitness["score"],
        }

    def _select_candidate(self, baseline: dict, generation: int) -> dict:
        candidates = generate_candidate_dnas(
            self.dna,
            candidate_count=self.candidate_count,
            rng=self.rng,
        )
        candidate_summaries: list[dict] = []
        best_candidate: dict | None = None

        for index, candidate_dna in enumerate(candidates):
            candidate_model = expand_model(baseline["model"].cpu(), candidate_dna)
            candidate_result = self._train_and_score(
                model=candidate_model,
                dna=candidate_dna,
                generation=generation,
                stage=f"candidate_{index}",
                max_steps=self.candidate_train_steps,
            )
            candidate_summary = {
                "candidate_index": index,
                "dna": candidate_dna.to_dict(),
                "fitness": candidate_result["record"]["fitness"],
                "eval": candidate_result["record"]["eval"],
                "train": candidate_result["record"]["train"],
                "perplexity": candidate_result["record"]["perplexity"],
            }
            candidate_summaries.append(candidate_summary)
            if best_candidate is None or candidate_result["fitness_score"] < best_candidate["fitness_score"]:
                best_candidate = candidate_result
                best_candidate["summary"] = candidate_summary

        assert best_candidate is not None
        accepted = is_improvement(
            best_candidate["fitness_score"],
            baseline["fitness_score"],
            min_improvement=self.min_improvement,
        )
        selection = {
            "accepted": accepted,
            "rollback": not accepted,
            "baseline_fitness": baseline["record"]["fitness"],
            "best_candidate": best_candidate["summary"],
            "candidates": candidate_summaries,
        }
        if accepted:
            selection["reason"] = "candidate_improved_fitness"
            return {
                "model": best_candidate["model"],
                "dna": ModelDNA(**best_candidate["record"]["dna"]).normalized(),
                "selection": selection,
            }

        selection["reason"] = "rollback_to_baseline"
        return {
            "model": baseline["model"],
            "dna": self.dna,
            "selection": selection,
        }

    def run(self) -> list[dict]:
        history: list[dict] = []
        model = ByteLLM(self.dna)

        for generation in range(self.generations):
            baseline = self._train_and_score(
                model=model,
                dna=self.dna,
                generation=generation,
                stage="baseline",
            )
            record = baseline["record"]
            history.append(record)
            self.logger.info(
                "generation=%s eval_loss=%.4f perplexity=%.2f score=%.4f",
                generation,
                record["eval"]["loss"],
                record["perplexity"],
                record["fitness"]["score"],
            )
            save_checkpoint(
                self.checkpoint_dir / f"generation_{generation}.pt",
                baseline["model"],
                baseline["optimizer"],
                metadata=record,
            )

            if generation < self.generations - 1:
                selection = self._select_candidate(baseline, generation)
                history[-1]["selection"] = selection["selection"]
                model = selection["model"].cpu()
                self.dna = selection["dna"].normalized()
                self.logger.info(
                    "generation=%s next_dna_layers=%s next_dna_embed=%s rollback=%s",
                    generation,
                    self.dna.layers,
                    self.dna.embed_dim,
                    history[-1]["selection"]["rollback"],
                )

        return history
