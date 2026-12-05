"""Random search baseline engine for VQC architecture optimization.

Reuses ArchitectureSpace, ArchitectureGenerator, ArchitectureEvaluator, and SeedManager
to evaluate a fixed budget of distinct valid candidate architectures under the exact
same training, complexity, and simulated noise protocol as evolutionary search.
"""

from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.evaluator import ArchitectureEvaluator, CandidateEvaluationResult
from src.optimization.architecture_generator import ArchitectureGenerator
from src.optimization.architecture_space import ArchitectureSpace
from src.utils.experiment_id import generate_experiment_id
from src.utils.logging_config import get_logger
from src.utils.seed_manager import SeedManager

logger = get_logger(__name__)


@dataclass
class RandomSearchResult:
    """Final result and trajectory of a random architecture search run."""

    best_candidate: CandidateEvaluationResult
    candidates: list[CandidateEvaluationResult]
    total_evaluations: int
    unique_architectures_evaluated: int
    failed_evaluations: int
    cache_hits: int
    total_runtime_seconds: float
    fitness_trajectory: list[float]
    stop_reason: str = "budget_reached"
    experiment_run_id: str = field(default_factory=lambda: generate_experiment_id("RND"))

    def to_dict(self) -> dict[str, Any]:
        """Serialize random search result and candidate trajectory to dictionary."""
        return {
            "experiment_run_id": self.experiment_run_id,
            "search_method": "random_search",
            "best_candidate": self.best_candidate.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
            "fitness_trajectory": list(self.fitness_trajectory),
            "total_evaluations": self.total_evaluations,
            "unique_architectures_evaluated": self.unique_architectures_evaluated,
            "failed_evaluations": self.failed_evaluations,
            "cache_hits": self.cache_hits,
            "total_runtime_seconds": self.total_runtime_seconds,
            "stop_reason": self.stop_reason,
        }

    def save(self, path: str | Path) -> None:
        """Save random search history to JSON atomically."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(f".tmp.{os.getpid()}_{time.time_ns()}")
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_path, path)
        except Exception:
            if temp_path.exists():
                try:
                    temp_path.unlink()
                except OSError:
                    pass
            raise
        logger.info("Saved random search history atomically to '%s'", path)


class RandomSearchEngine:
    """Controlled uniform random-search baseline over ArchitectureSpace."""

    def __init__(
        self,
        evaluator: ArchitectureEvaluator,
        max_unique_evaluations: int = 9,
        space: ArchitectureSpace | None = None,
        seed_manager: SeedManager | None = None,
        experiment_run_id: str | None = None,
    ) -> None:
        """Initialize random search engine.

        Args:
            evaluator: ArchitectureEvaluator for candidate training and validation.
            max_unique_evaluations: Budget of distinct architectures to evaluate.
            space: ArchitectureSpace defining valid discrete options.
            seed_manager: SeedManager for deterministic sampling.
            experiment_run_id: Optional run identifier.
        """
        if isinstance(max_unique_evaluations, bool) or max_unique_evaluations <= 0:
            raise ValueError(
                f"max_unique_evaluations must be positive integer, got {max_unique_evaluations}"
            )
        self.experiment_run_id = experiment_run_id or generate_experiment_id("RND")
        self.evaluator = evaluator
        self.max_unique_evaluations = int(max_unique_evaluations)
        self.space = space or ArchitectureSpace()
        self.seed_mgr = seed_manager or SeedManager(global_seed=42)

        # Decoupled sampling generator seeded cleanly from seed_mgr
        self.generator = ArchitectureGenerator(space=self.space, seed_manager=self.seed_mgr)
        self.generator.rng = self.seed_mgr.get_numpy_rng("random_search")

    def run(self) -> RandomSearchResult:
        """Sample distinct valid architectures uniformly and evaluate up to the budget."""
        t_start = time.perf_counter()
        evals_before = self.evaluator.total_evaluations
        hits_before = self.evaluator.cache_hits

        logger.info(
            "Starting Random Architecture Search: Budget=%d unique evaluations",
            self.max_unique_evaluations,
        )

        # Sample distinct candidates up to budget (with bounded retries if discrete space is small)
        sampled_configs = self.generator.sample_population(self.max_unique_evaluations)
        stop_reason = (
            "budget_reached"
            if len(sampled_configs) == self.max_unique_evaluations
            else "search_space_exhausted"
        )

        evaluated: list[CandidateEvaluationResult] = []
        best_so_far: CandidateEvaluationResult | None = None
        trajectory: list[float] = []
        failed_count = 0

        for idx, config in enumerate(sampled_configs, start=1):
            res = self.evaluator.evaluate(config)
            evaluated.append(res)

            is_valid = bool(res.success and math.isfinite(res.fitness))
            if is_valid:
                if best_so_far is None or res.fitness > best_so_far.fitness:
                    best_so_far = res
            else:
                failed_count += 1

            if best_so_far is not None:
                trajectory.append(float(best_so_far.fitness))
            else:
                trajectory.append(float("nan"))

            logger.debug(
                "Random Ind %d/%d [%s]: success=%s, Fitness=%.4f (Best=%.4f)",
                idx,
                len(sampled_configs),
                res.arch_id,
                res.success,
                res.fitness,
                best_so_far.fitness if best_so_far is not None else float("nan"),
            )

        successful = [c for c in evaluated if c.success and math.isfinite(c.fitness)]
        if not successful or best_so_far is None:
            raise RuntimeError("All candidate evaluations failed in random search; cannot select best architecture.")

        total_runtime = round(time.perf_counter() - t_start, 2)
        total_eval_attempts = self.evaluator.total_evaluations - evals_before
        cache_hits_delta = self.evaluator.cache_hits - hits_before

        logger.info(
            "Random Search completed in %.2fs: Best=%s (Fitness=%.4f, Val Acc=%.2f%%, Failed=%d/%d)",
            total_runtime,
            best_so_far.arch_id,
            best_so_far.fitness,
            best_so_far.val_metrics.accuracy * 100,
            failed_count,
            len(evaluated),
        )

        return RandomSearchResult(
            best_candidate=best_so_far,
            candidates=evaluated,
            total_evaluations=total_eval_attempts,
            unique_architectures_evaluated=len(evaluated),
            failed_evaluations=failed_count,
            cache_hits=cache_hits_delta,
            total_runtime_seconds=total_runtime,
            fitness_trajectory=trajectory,
            stop_reason=stop_reason,
            experiment_run_id=self.experiment_run_id,
        )
