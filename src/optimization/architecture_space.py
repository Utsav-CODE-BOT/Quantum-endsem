"""Defines the discrete search space and structural validation for VQC architectures."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from src.quantum.architecture_schema import ArchitectureConfig
from src.utils.logging_config import get_logger

logger = get_logger(__name__)


class ArchitectureValidationError(Exception):
    """Raised when an architecture configuration violates search space bounds or structural validity."""


@dataclass
class ArchitectureSpace:
    """Discrete architectural hyperparameter bounds for the search space."""

    qubit_choices: tuple[int, ...] = (4,)  # Must match preprocessed feature dimension
    layer_min: int = 1
    layer_max: int = 5
    rotation_gate_options: tuple[tuple[str, ...], ...] = (
        ("ry",),
        ("rz",),
        ("ry", "rz"),
        ("rx", "ry"),
        ("rx", "rz"),
        ("rx", "ry", "rz"),
    )
    entanglement_types: tuple[str, ...] = ("linear", "circular", "pairwise", "none")
    entanglement_freq_options: tuple[int, ...] = (1, 2)
    feature_rotation_options: tuple[str, ...] = ("ry",)
    measurement_strategies: tuple[str, ...] = ("parity",)

    def validate(self, config: ArchitectureConfig) -> bool:
        """Validate that an architecture config conforms to all structural rules.

        Args:
            config: ArchitectureConfig to inspect.

        Returns:
            True if valid.

        Raises:
            ArchitectureValidationError: If any rule is violated.
        """
        if config is None:
            raise ArchitectureValidationError("Configuration cannot be None")

        # 1. Qubit bounds
        if isinstance(config.num_qubits, bool) or config.num_qubits not in self.qubit_choices:
            raise ArchitectureValidationError(
                f"num_qubits {config.num_qubits} not in allowed choices {self.qubit_choices}"
            )

        # 2. Layer bounds
        if isinstance(config.num_layers, bool) or not isinstance(config.num_layers, int) or not (
            self.layer_min <= config.num_layers <= self.layer_max
        ):
            raise ArchitectureValidationError(
                f"num_layers {config.num_layers} outside [{self.layer_min}, {self.layer_max}]"
            )

        # 3. Rotation gates (must be non-empty, valid single-qubit rotations, and an allowed combination)
        if not config.rotation_gates or isinstance(config.rotation_gates, (str, bytes)):
            raise ArchitectureValidationError("rotation_gates must be a non-empty sequence of gate names")
        normalized_rotations = tuple(str(rot).lower() for rot in config.rotation_gates)
        for rot in normalized_rotations:
            if rot not in ("rx", "ry", "rz"):
                raise ArchitectureValidationError(f"Invalid rotation gate '{rot}'")
        allowed_rot_combos = {tuple(r.lower() for r in opt) for opt in self.rotation_gate_options}
        if normalized_rotations not in allowed_rot_combos:
            raise ArchitectureValidationError(
                f"Unsupported rotation_gates combination {config.rotation_gates}. Allowed: {self.rotation_gate_options}"
            )

        # 4. Entanglement type
        allowed_ent = {e.lower() for e in self.entanglement_types}
        if not isinstance(config.entanglement_type, str) or config.entanglement_type.lower() not in allowed_ent:
            raise ArchitectureValidationError(
                f"Invalid entanglement_type '{config.entanglement_type}'. Allowed: {self.entanglement_types}"
            )

        # 5. Entanglement frequency (must strictly belong to configured allowed options)
        if (
            isinstance(config.entanglement_freq, bool)
            or not isinstance(config.entanglement_freq, int)
            or config.entanglement_freq not in self.entanglement_freq_options
        ):
            raise ArchitectureValidationError(
                f"Invalid entanglement_freq {config.entanglement_freq}. Allowed: {self.entanglement_freq_options}"
            )

        # 6. Feature rotation
        allowed_feat = {f.lower() for f in self.feature_rotation_options}
        if not isinstance(config.feature_rotation, str) or config.feature_rotation.lower() not in allowed_feat:
            raise ArchitectureValidationError(
                f"Invalid feature_rotation '{config.feature_rotation}'. Allowed: {self.feature_rotation_options}"
            )

        # 7. Measurement strategy
        allowed_meas = {m.lower() for m in self.measurement_strategies}
        if not isinstance(config.measurement_strategy, str) or config.measurement_strategy.lower() not in allowed_meas:
            raise ArchitectureValidationError(
                f"Invalid measurement_strategy '{config.measurement_strategy}'. Allowed: {self.measurement_strategies}"
            )

        return True
