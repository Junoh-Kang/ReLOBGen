"""Sample-budget training progress and event boundaries."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ProgressEvents:
    validation_due: bool
    checkpoint_due: bool
    stop_training: bool


@dataclass
class TrainingProgress:
    max_train_samples: int
    validate_every_train_samples: int
    checkpoint_every_train_samples: int
    messages_per_sample: int
    train_samples_seen: int = 0
    global_step: int = 0
    epoch_index: int = 0
    batches_in_epoch: int = 0
    next_validation_at: int | None = None
    next_checkpoint_at: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "max_train_samples",
            "validate_every_train_samples",
            "checkpoint_every_train_samples",
            "messages_per_sample",
        ):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.next_validation_at is None:
            self.next_validation_at = self.validate_every_train_samples
        if self.next_checkpoint_at is None:
            self.next_checkpoint_at = self.checkpoint_every_train_samples

    @property
    def messages_seen(self) -> int:
        return self.train_samples_seen * self.messages_per_sample

    @property
    def prediction_targets_processed(self) -> int:
        return self.train_samples_seen

    def record_batch(self, actual_batch_size: int) -> ProgressEvents:
        if actual_batch_size <= 0:
            raise ValueError("actual_batch_size must be positive")
        self.train_samples_seen += int(actual_batch_size)
        self.global_step += 1
        self.batches_in_epoch += 1

        validation_due = self.train_samples_seen >= self.next_validation_at
        while self.train_samples_seen >= self.next_validation_at:
            self.next_validation_at += self.validate_every_train_samples

        checkpoint_due = self.train_samples_seen >= self.next_checkpoint_at
        while self.train_samples_seen >= self.next_checkpoint_at:
            self.next_checkpoint_at += self.checkpoint_every_train_samples

        return ProgressEvents(
            validation_due=validation_due,
            checkpoint_due=checkpoint_due,
            stop_training=self.train_samples_seen >= self.max_train_samples,
        )

    def start_next_epoch(self) -> None:
        self.epoch_index += 1
        self.batches_in_epoch = 0

    def state_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_state_dict(cls, state: dict[str, int]) -> "TrainingProgress":
        return cls(**state)
