# -*- coding: utf-8 -*-
"""L7.19: bounded-RAM frame views for long (1000+ frame) clips.

``ChunkedFrameMap`` behaves like the ``np.stack([fn(f) for f in frames])`` it replaces, for the ways the pose
pipeline uses it (``len``, iteration, ``zip``, integer indexing), but it only keeps ONE chunk of mapped frames in
memory. Each frame goes through exactly the same ``fn`` call, so every result is bit-identical to the eager stack;
the only cost is that a frame is mapped again when a later pass reads it.
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

# Clips up to this many frames keep the old eager stack (same speed as before); longer ones stream in chunks.
EAGER_MAX_FRAMES = 256
DEFAULT_CHUNK = 64


class ChunkedFrameMap:
    def __init__(self, frames: Sequence[np.ndarray], fn: Callable[[np.ndarray], np.ndarray],
                 chunk_size: int = DEFAULT_CHUNK):
        self._frames = frames
        self._fn = fn
        self._chunk = max(1, int(chunk_size))
        self._cache_start = -1
        self._cache = None  # np.ndarray of the current chunk

    def __len__(self) -> int:
        return len(self._frames)

    def _load(self, start: int) -> None:
        end = min(start + self._chunk, len(self._frames))
        self._cache = None  # drop the old chunk before building the new one (peak = one chunk)
        self._cache = np.stack([self._fn(self._frames[i]) for i in range(start, end)])
        self._cache_start = start

    def __getitem__(self, idx: int) -> np.ndarray:
        n = len(self._frames)
        idx = int(idx)
        if idx < 0:
            idx += n
        if not 0 <= idx < n:
            raise IndexError(idx)
        start = (idx // self._chunk) * self._chunk
        if start != self._cache_start:
            self._load(start)
        return self._cache[idx - start]

    def __iter__(self):
        for i in range(len(self._frames)):
            yield self[i]


def map_frames(frames: Sequence[np.ndarray], fn: Callable[[np.ndarray], np.ndarray],
               eager_max: int = EAGER_MAX_FRAMES, chunk_size: int = DEFAULT_CHUNK):
    """Eager ``np.stack`` for short clips (unchanged behaviour); a ``ChunkedFrameMap`` for long ones."""
    if len(frames) <= int(eager_max):
        return np.stack([fn(f) for f in frames])
    return ChunkedFrameMap(frames, fn, chunk_size)
