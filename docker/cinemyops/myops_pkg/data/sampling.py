from __future__ import annotations

from collections.abc import Iterator, Sequence
from math import ceil, floor

import numpy as np
from torch.utils.data import Sampler


class ClassQuotaBatchSampler(Sampler):
    def __init__(
        self, sample_groups: Sequence[str], batch_size: int, quotas: dict[str, float],
        *, seed: int = 3407, num_batches: int | None = None,
    ) -> None:
        self.sample_groups = [str(g) for g in sample_groups]
        self.batch_size = int(batch_size)
        self.quotas = {str(k): float(v) for k, v in quotas.items() if float(v) > 0.0}
        self.seed = int(seed)
        self.num_batches = int(num_batches) if num_batches is not None else ceil(len(self.sample_groups) / self.batch_size)
        self._iteration = 0
        self.group_to_indices: dict[str, list[int]] = {}
        for index, group in enumerate(self.sample_groups):
            self.group_to_indices.setdefault(group, []).append(index)

    def __len__(self) -> int:
        return self.num_batches

    def _counts_for_available_groups(self) -> dict[str, int]:
        available = [g for g in self.quotas if self.group_to_indices.get(g)]
        if not available:
            available = sorted(self.group_to_indices)
        quota_sum = sum(self.quotas.get(g, 1.0) for g in available)
        raw = {g: self.batch_size * self.quotas.get(g, 1.0) / quota_sum for g in available}
        counts = {g: int(floor(v)) for g, v in raw.items()}
        for g in available:
            if counts[g] == 0 and raw[g] > 0.0 and self.batch_size >= len(available):
                counts[g] = 1
        while sum(counts.values()) < self.batch_size:
            g = max(available, key=lambda name: (raw[name] - counts[name], raw[name]))
            counts[g] += 1
        while sum(counts.values()) > self.batch_size:
            removable = [g for g in available if counts[g] > 0]
            g = min(removable, key=lambda name: (raw[name] - counts[name], raw[name]))
            counts[g] -= 1
        return counts

    def __iter__(self) -> Iterator[list[int]]:
        rng = np.random.default_rng(self.seed + self._iteration)
        self._iteration += 1
        counts = self._counts_for_available_groups()
        available_indices = [idx for pool in self.group_to_indices.values() for idx in pool]
        for _ in range(self.num_batches):
            batch: list[int] = []
            for group, count in counts.items():
                pool = self.group_to_indices.get(group, [])
                if not pool or count <= 0:
                    continue
                chosen = rng.choice(pool, size=count, replace=True)
                batch.extend(int(i) for i in chosen.tolist())
            if len(batch) < self.batch_size:
                chosen = rng.choice(available_indices, size=self.batch_size - len(batch), replace=True)
                batch.extend(int(i) for i in chosen.tolist())
            rng.shuffle(batch)
            yield batch[:self.batch_size]
