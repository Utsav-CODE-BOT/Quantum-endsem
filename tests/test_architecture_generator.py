"""Unit tests for ArchitectureSpace and ArchitectureGenerator."""

from __future__ import annotations

import pytest

from src.optimization.architecture_generator import ArchitectureGenerator
from src.optimization.architecture_space import (
    ArchitectureSpace,
    ArchitectureValidationError,
)
from src.quantum.architecture_schema import ArchitectureConfig
from src.utils.seed_manager import SeedManager


class TestArchitectureSpace:
    """Test validation of candidate configurations."""

    def test_valid_config_passes(self) -> None:
        space = ArchitectureSpace(qubit_choices=(4,))
        config = ArchitectureConfig(
            num_qubits=4,
            num_layers=2,
            rotation_gates=("ry", "rz"),
            entanglement_type="linear",
            entanglement_freq=1,
            feature_rotation="ry",
            measurement_strategy="parity",
        )
        assert space.validate(config) is True

    def test_invalid_qubits_raises(self) -> None:
        space = ArchitectureSpace(qubit_choices=(4,))
        config = ArchitectureConfig(
            num_qubits=5,  # Invalid
            num_layers=2,
            rotation_gates=("ry",),
            entanglement_type="linear",
        )
        with pytest.raises(ArchitectureValidationError, match="num_qubits"):
            space.validate(config)

    def test_invalid_entanglement_raises(self) -> None:
        space = ArchitectureSpace(qubit_choices=(4,))
        config = ArchitectureConfig(
            num_qubits=4,
            num_layers=2,
            rotation_gates=("ry",),
            entanglement_type="all_to_all",  # Unsupported
        )
        with pytest.raises(ArchitectureValidationError, match="Invalid entanglement_type"):
            space.validate(config)

    @pytest.mark.parametrize("freq", [1, 2])
    def test_valid_entanglement_frequencies_accepted(self, freq: int) -> None:
        space = ArchitectureSpace()
        config = ArchitectureConfig(4, 2, ("ry", "rz"), "linear", entanglement_freq=freq)
        assert space.validate(config) is True

    @pytest.mark.parametrize("bad_freq", [0, -1, -5, 3, 4, 99, True])
    def test_invalid_entanglement_frequencies_rejected(self, bad_freq: int) -> None:
        space = ArchitectureSpace()
        config = ArchitectureConfig(4, 2, ("ry", "rz"), "linear", entanglement_freq=bad_freq)
        with pytest.raises(ArchitectureValidationError, match="entanglement_freq"):
            space.validate(config)

    @pytest.mark.parametrize("bad_layers", [0, -1, 6, 10])
    def test_invalid_layer_counts_rejected(self, bad_layers: int) -> None:
        space = ArchitectureSpace()
        config = ArchitectureConfig(4, bad_layers, ("ry",), "linear", entanglement_freq=1)
        with pytest.raises(ArchitectureValidationError, match="num_layers"):
            space.validate(config)

    @pytest.mark.parametrize(
        "bad_rot",
        [(), ("u3",), ("rx",), ("ry", "ry"), ("rz", "ry")],
    )
    def test_unsupported_rotation_gates_rejected(self, bad_rot: tuple[str, ...]) -> None:
        space = ArchitectureSpace()
        config = ArchitectureConfig(4, 2, bad_rot, "linear", entanglement_freq=1)
        with pytest.raises(ArchitectureValidationError, match="rotation_gates|Invalid rotation gate"):
            space.validate(config)

    def test_invalid_feature_rotation_and_measurement_rejected(self) -> None:
        space = ArchitectureSpace()
        bad_feat = ArchitectureConfig(4, 2, ("ry",), "linear", entanglement_freq=1, feature_rotation="rx")
        with pytest.raises(ArchitectureValidationError, match="feature_rotation"):
            space.validate(bad_feat)

        bad_meas = ArchitectureConfig(4, 2, ("ry",), "linear", entanglement_freq=1, measurement_strategy="single_qubit")
        with pytest.raises(ArchitectureValidationError, match="measurement_strategy"):
            space.validate(bad_meas)

    def test_none_config_rejected(self) -> None:
        space = ArchitectureSpace()
        with pytest.raises(ArchitectureValidationError):
            space.validate(None)  # type: ignore[arg-type]

    def test_historical_valid_architectures_still_pass(self) -> None:
        space = ArchitectureSpace()
        # arch_4169ee9360 (selected QAS), fixed shallow (1L ry linear), fixed standard (2L ry rz linear), fixed deep (4L ry rz circular)
        historical = [
            ArchitectureConfig(4, 3, ("rx", "ry"), "pairwise", entanglement_freq=2),
            ArchitectureConfig(4, 1, ("ry",), "linear", entanglement_freq=1),
            ArchitectureConfig(4, 2, ("ry", "rz"), "linear", entanglement_freq=1),
            ArchitectureConfig(4, 4, ("ry", "rz"), "circular", entanglement_freq=1),
        ]
        for cfg in historical:
            assert space.validate(cfg) is True


class TestArchitectureGenerator:
    """Test sampling and population creation."""

    def test_sample_candidate(self) -> None:
        generator = ArchitectureGenerator(
            space=ArchitectureSpace(qubit_choices=(4,)),
            seed_manager=SeedManager(global_seed=42),
        )
        cand = generator.sample_candidate()
        assert isinstance(cand, ArchitectureConfig)
        assert cand.num_qubits == 4
        assert 1 <= cand.num_layers <= 5
        assert cand.arch_id.startswith("arch_")

    def test_sample_population_uniqueness(self) -> None:
        generator = ArchitectureGenerator(
            space=ArchitectureSpace(qubit_choices=(4,)),
            seed_manager=SeedManager(global_seed=42),
        )
        pop = generator.sample_population(size=8)
        assert len(pop) == 8
        arch_ids = [c.arch_id for c in pop]
        assert len(set(arch_ids)) == 8  # All unique

    def test_generator_reproducibility(self) -> None:
        gen1 = ArchitectureGenerator(
            space=ArchitectureSpace(qubit_choices=(4,)),
            seed_manager=SeedManager(global_seed=123),
        )
        pop1 = gen1.sample_population(size=5)

        gen2 = ArchitectureGenerator(
            space=ArchitectureSpace(qubit_choices=(4,)),
            seed_manager=SeedManager(global_seed=123),
        )
        pop2 = gen2.sample_population(size=5)

        assert [c.arch_id for c in pop1] == [c.arch_id for c in pop2]

    def test_compile_circuit(self) -> None:
        config = ArchitectureConfig(
            num_qubits=4,
            num_layers=2,
            rotation_gates=("ry", "rz"),
            entanglement_type="circular",
        )
        gen, meta = ArchitectureGenerator.compile_circuit(config)
        assert meta.num_qubits == 4
        assert meta.circuit_depth > 0
        assert meta.num_trainable_parameters == 24
