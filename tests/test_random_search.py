"""Unit and integration tests for RandomSearchEngine and RandomSearchResult."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.evaluation.classification_metrics import ClassificationReport
from src.evaluation.evaluator import ArchitectureEvaluator, CandidateEvaluationResult
from src.optimization.architecture_space import ArchitectureSpace
from src.optimization.random_search import RandomSearchEngine, RandomSearchResult
from src.quantum.architecture_schema import ArchitectureConfig
from src.quantum.circuit_generator import CircuitMetadata
from src.utils.seed_manager import SeedManager


class _FakeEvaluator:
    """Deterministic lightweight mock evaluator for unit testing RandomSearchEngine."""

    def __init__(self, fail_indices: set[int] | None = None, nan_indices: set[int] | None = None) -> None:
        self.total_evaluations = 0
        self.cache_hits = 0
        self.fail_indices = fail_indices or set()
        self.nan_indices = nan_indices or set()
        self.evaluated_ids: list[str] = []

    def evaluate(self, config: ArchitectureConfig) -> CandidateEvaluationResult:
        self.total_evaluations += 1
        idx = self.total_evaluations
        self.evaluated_ids.append(config.arch_id)

        meta = CircuitMetadata(config.num_qubits, config.num_layers * 2, 10, 8, 2, {"ry": 8, "cx": 2}, 4, 8)
        if idx in self.fail_indices:
            return CandidateEvaluationResult(
                arch_id=config.arch_id,
                config=config,
                circuit_metadata=meta,
                val_metrics=ClassificationReport(0.0, 0.0, 0.0, 0.0, [[0, 0], [0, 0]]),
                fitness=-1.0,
                success=False,
                error_message="Simulated training error",
            )
        if idx in self.nan_indices:
            return CandidateEvaluationResult(
                arch_id=config.arch_id,
                config=config,
                circuit_metadata=meta,
                val_metrics=ClassificationReport(0.0, 0.0, 0.0, 0.0, [[0, 0], [0, 0]]),
                fitness=float("nan"),
                success=True,
            )

        # Deterministic score based on layer count and arch_id hash suffix
        acc = 0.70 + 0.05 * (config.num_layers % 5)
        rep = ClassificationReport(acc, acc, acc, acc, [[10, 2], [2, 10]])
        fit = 0.50 * acc - 0.05 * (config.num_layers / 5.0)
        return CandidateEvaluationResult(
            arch_id=config.arch_id,
            config=config,
            circuit_metadata=meta,
            val_metrics=rep,
            fitness=fit,
            success=True,
        )


class TestRandomSearchEngine:
    """Unit tests covering determinism, budget accounting, failure safety, and serialization."""

    def test_reproducibility_with_fixed_seed(self) -> None:
        ev1 = _FakeEvaluator()
        ev2 = _FakeEvaluator()

        res1 = RandomSearchEngine(ev1, max_unique_evaluations=9, seed_manager=SeedManager(42)).run()
        res2 = RandomSearchEngine(ev2, max_unique_evaluations=9, seed_manager=SeedManager(42)).run()

        assert res1.unique_architectures_evaluated == 9
        assert res1.total_evaluations == 9
        assert ev1.evaluated_ids == ev2.evaluated_ids
        assert res1.best_candidate.arch_id == res2.best_candidate.arch_id
        assert res1.best_candidate.fitness == res2.best_candidate.fitness
        assert res1.fitness_trajectory == res2.fitness_trajectory

    def test_no_duplicate_unique_evaluations(self) -> None:
        ev = _FakeEvaluator()
        res = RandomSearchEngine(ev, max_unique_evaluations=9, seed_manager=SeedManager(123)).run()
        assert len(res.candidates) == 9
        assert len({c.arch_id for c in res.candidates}) == 9

    def test_valid_sampling_against_space(self) -> None:
        space = ArchitectureSpace()
        ev = _FakeEvaluator()
        res = RandomSearchEngine(ev, max_unique_evaluations=9, space=space, seed_manager=SeedManager(2025)).run()
        for c in res.candidates:
            assert space.validate(c.config) is True

    def test_failed_and_nan_candidates_excluded(self) -> None:
        ev = _FakeEvaluator(fail_indices={1, 3}, nan_indices={2})
        res = RandomSearchEngine(ev, max_unique_evaluations=5, seed_manager=SeedManager(7)).run()
        assert res.failed_evaluations == 3
        assert res.best_candidate.success is True
        assert math.isfinite(res.best_candidate.fitness)
        assert res.best_candidate.arch_id in {res.candidates[3].arch_id, res.candidates[4].arch_id}

    def test_all_failed_raises_runtime_error(self) -> None:
        ev = _FakeEvaluator(fail_indices={1, 2, 3, 4})
        with pytest.raises(RuntimeError, match="All candidate evaluations failed"):
            RandomSearchEngine(ev, max_unique_evaluations=4, seed_manager=SeedManager(42)).run()

    def test_invalid_budget_rejected(self) -> None:
        ev = _FakeEvaluator()
        with pytest.raises(ValueError, match="positive integer"):
            RandomSearchEngine(ev, max_unique_evaluations=0)
        with pytest.raises(ValueError, match="positive integer"):
            RandomSearchEngine(ev, max_unique_evaluations=True)

    def test_atomic_save_and_json_schema(self, tmp_path: Path) -> None:
        ev = _FakeEvaluator()
        res = RandomSearchEngine(ev, max_unique_evaluations=4, seed_manager=SeedManager(42)).run()
        out_path = tmp_path / "random_search.json"
        res.save(out_path)
        assert out_path.exists()
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        assert loaded["search_method"] == "random_search"
        assert loaded["unique_architectures_evaluated"] == 4
        assert len(loaded["candidates"]) == 4
        assert len(loaded["fitness_trajectory"]) == 4
        assert loaded["best_candidate"]["arch_id"] == res.best_candidate.arch_id

    def test_end_to_end_real_evaluator_smoke(self) -> None:
        X_train = np.array([
            [0.1, 0.2, 0.1, 0.2],
            [0.2, 0.1, 0.2, 0.1],
            [2.8, 2.9, 3.0, 2.8],
            [2.9, 3.0, 2.8, 2.9],
        ])
        y_train = np.array([0, 0, 1, 1])
        X_val = np.array([
            [0.15, 0.15, 0.1, 0.2],
            [2.85, 2.95, 2.9, 2.85],
        ])
        y_val = np.array([0, 1])

        ev = ArchitectureEvaluator(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            maxiter=2,
            evaluate_noise=False,
            training_seed=42,
        )
        res = RandomSearchEngine(ev, max_unique_evaluations=2, seed_manager=SeedManager(42)).run()
        assert isinstance(res, RandomSearchResult)
        assert res.unique_architectures_evaluated == 2
        assert res.best_candidate.success is True
        assert math.isfinite(res.best_candidate.fitness)
