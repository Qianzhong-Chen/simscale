"""CPU replay of frozen embeddings and actions; no images or video artifacts."""
from __future__ import annotations
import torch


class ChunkReplay:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity, self.size, self.cursor = capacity, 0, 0
        self.data = {}

    def __len__(self):
        return self.size

    def add(self, **batch):
        if not batch:
            return
        count = len(next(iter(batch.values())))
        if not count:
            return
        if any(len(value) != count for value in batch.values()):
            raise ValueError("inconsistent replay batch sizes")
        batch = {key: value.detach().cpu() for key, value in batch.items()}
        if not self.data:
            self.data = {key: torch.empty((self.capacity, *value.shape[1:]), dtype=value.dtype)
                         for key, value in batch.items()}
        if batch.keys() != self.data.keys():
            raise ValueError("replay schema changed")
        if count > self.capacity:
            batch = {key: value[-self.capacity:] for key, value in batch.items()}
            count = self.capacity
        indices = (torch.arange(count) + self.cursor) % self.capacity
        for key, value in batch.items():
            self.data[key][indices] = value
        self.cursor = (self.cursor + count) % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, count, device):
        if not self.size:
            raise ValueError("cannot sample empty replay")
        indices = torch.randint(self.size, (count,))
        return {key: value[indices].to(device) for key, value in self.data.items()}
