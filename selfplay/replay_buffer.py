
"""Bounded replay buffer with safe, pickle-free persistence."""

from __future__ import annotations

import json
import os
import tempfile
from collections import deque
from pathlib import Path
from typing import Iterable, Optional

import numpy as np

from environment.board_encoder import BOARD_SHAPE
from environment.move_encoder import ACTION_SIZE
from .game_runner import TrainingSample


class ReplayBuffer:
    """Store recent self-play samples for policy/value training."""

    FORMAT_VERSION = 2

    def __init__(
        self,
        capacity: int = 20_000,
        seed: Optional[int] = None,
    ) -> None:

        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        self.capacity = int(capacity)
        self._samples: deque[TrainingSample] = deque(
            maxlen=self.capacity
        )
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, sample: TrainingSample) -> None:
        """Validate and append one sample."""

        if not isinstance(sample, TrainingSample):
            raise TypeError(
                "sample must be a TrainingSample"
            )

        state = np.asarray(
            sample.state,
            dtype=np.float32,
        )

        policy = np.asarray(
            sample.policy,
            dtype=np.float32,
        ).reshape(-1)

        # Important: read value before validating it.
        value = float(sample.value)

        value_valid = sample.value_valid

        if not isinstance(value_valid, (bool, np.bool_)):
            raise ValueError(
                "value_valid must be a boolean"
            )

        if state.shape != BOARD_SHAPE:
            raise ValueError(
                f"state must have shape {BOARD_SHAPE}, got {state.shape}"
            )

        if policy.shape != (ACTION_SIZE,):
            raise ValueError(
                f"policy must have shape ({ACTION_SIZE},), "
                f"got {policy.shape}"
            )

        if not np.all(np.isfinite(state)):
            raise ValueError(
                "state contains NaN or infinite values"
            )

        if not np.all(np.isfinite(policy)) or np.any(policy < 0.0):
            raise ValueError(
                "policy must contain finite non-negative values"
            )

        if not np.isclose(
            float(policy.sum()),
            1.0,
            atol=1e-4,
        ):
            raise ValueError(
                "policy probabilities must sum to 1"
            )

        if not np.isfinite(value) or not -1.0 <= value <= 1.0:
            raise ValueError(
                "value must be finite and in [-1, 1]"
            )

        stored = TrainingSample(
            state=state.astype(np.float16, copy=True),
            policy=policy.astype(np.float16, copy=True),
            value=value,
            value_valid=bool(value_valid),
        )

        self._samples.append(stored)

    def extend(
        self,
        samples: Iterable[TrainingSample],
    ) -> None:
        """Append multiple samples."""

        for sample in samples:
            self.add(sample)

    def sample_batch(
        self,
        batch_size: int,
    ) -> dict[str, np.ndarray]:
        """Sample a minibatch without replacement."""

        if batch_size < 1:
            raise ValueError(
                "batch_size must be at least 1"
            )

        if len(self._samples) < batch_size:
            raise ValueError(
                f"Not enough replay samples: have {len(self._samples)}, "
                f"need {batch_size}"
            )

        indices = self._rng.choice(
            len(self._samples),
            size=batch_size,
            replace=False,
        )

        items = list(self._samples)

        selected = [
            items[int(index)]
            for index in indices
        ]

        states = np.stack(
            [item.state for item in selected]
        ).astype(np.float32)

        policies = np.stack(
            [item.policy for item in selected]
        ).astype(np.float32)

        values = np.asarray(
            [item.value for item in selected],
            dtype=np.float32,
        )

        value_valid = np.asarray(
            [item.value_valid for item in selected],
            dtype=np.bool_,
        )

        # Correct small probability changes caused by float16 storage.
        sums = policies.sum(
            axis=1,
            keepdims=True,
        )

        policies = policies / np.maximum(
            sums,
            1e-12,
        )

        return {
            "states": states,
            "policies": policies,
            "values": values,
            "value_valid": value_valid,
        }

    def save(
        self,
        path: str | Path,
    ) -> Path:
        """Atomically save the replay buffer to a compressed NPZ file."""

        destination = Path(path)

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if self._samples:

            states = np.stack(
                [sample.state for sample in self._samples]
            ).astype(np.float16)

            policies = np.stack(
                [sample.policy for sample in self._samples]
            ).astype(np.float16)

            values = np.asarray(
                [sample.value for sample in self._samples],
                dtype=np.float32,
            )

            value_valid = np.asarray(
                [sample.value_valid for sample in self._samples],
                dtype=np.bool_,
            )

        else:

            states = np.empty(
                (0, *BOARD_SHAPE),
                dtype=np.float16,
            )

            policies = np.empty(
                (0, ACTION_SIZE),
                dtype=np.float16,
            )

            values = np.empty(
                (0,),
                dtype=np.float32,
            )

            value_valid = np.empty(
                (0,),
                dtype=np.bool_,
            )

        metadata = json.dumps(
            {
                "format_version": self.FORMAT_VERSION,
                "capacity": self.capacity,
            }
        )

        temp_path: Optional[Path] = None

        try:

            with tempfile.NamedTemporaryFile(
                mode="wb",
                suffix=".npz",
                prefix=f".{destination.name}.",
                dir=destination.parent,
                delete=False,
            ) as handle:

                temp_path = Path(handle.name)

                np.savez_compressed(
                    handle,
                    states=states,
                    policies=policies,
                    values=values,
                    value_valid=value_valid,
                    metadata=np.asarray(metadata),
                )

            os.replace(
                temp_path,
                destination,
            )

        finally:

            if temp_path is not None and temp_path.exists():
                temp_path.unlink()

        return destination

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        capacity: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> "ReplayBuffer":
        """Load an NPZ replay buffer without allowing object pickle."""

        source = Path(path)

        with np.load(
            source,
            allow_pickle=False,
        ) as data:

            required = {
                "states",
                "policies",
                "values",
                "value_valid",
                "metadata",
            }

            if not required.issubset(data.files):
                raise ValueError(
                    "Replay buffer file is missing required arrays"
                )

            metadata = json.loads(
                str(data["metadata"].item())
            )

            if metadata.get("format_version") != cls.FORMAT_VERSION:
                raise ValueError(
                    "Unsupported replay buffer format version"
                )

            states = np.asarray(data["states"])
            policies = np.asarray(data["policies"])
            values = np.asarray(data["values"])
            value_valid = np.asarray(data["value_valid"])

            if states.ndim != 4 or tuple(states.shape[1:]) != BOARD_SHAPE:
                raise ValueError(
                    f"Invalid states array shape: {states.shape}"
                )

            if policies.shape != (len(states), ACTION_SIZE):
                raise ValueError(
                    f"Invalid policies array shape: {policies.shape}"
                )

            if values.shape != (len(states),):
                raise ValueError(
                    f"Invalid values array shape: {values.shape}"
                )

            if value_valid.shape != (len(states),):
                raise ValueError(
                    f"Invalid value_valid array shape: {value_valid.shape}"
                )

            if value_valid.dtype != np.bool_:
                raise ValueError(
                    "value_valid must contain boolean values"
                )

            stored_capacity = int(
                metadata.get(
                    "capacity",
                    max(1, len(states)),
                )
            )

            buffer = cls(
                capacity=(
                    stored_capacity
                    if capacity is None
                    else capacity
                ),
                seed=seed,
            )

            start = max(
                0,
                len(states) - buffer.capacity,
            )

            for state, policy, value, valid in zip(
                states[start:],
                policies[start:],
                values[start:],
                value_valid[start:],
            ):

                # Restore probability distribution after float16 storage.
                policy32 = np.asarray(
                    policy,
                    dtype=np.float32,
                )

                total = float(policy32.sum())

                if total <= 0.0:
                    raise ValueError(
                        "Saved replay policy has zero probability mass"
                    )

                policy32 /= total

                buffer.add(
                    TrainingSample(
                        state=np.asarray(
                            state,
                            dtype=np.float32,
                        ),
                        policy=policy32,
                        value=float(value),
                        value_valid=bool(valid),
                    )
                )

        return buffer
