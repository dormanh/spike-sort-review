"""Spatial firing of one group, following the place_cell_isotropy analysis. No Qt."""

from concurrent.futures import CancelledError
from dataclasses import dataclass
from itertools import product
from threading import Event

import numpy as np
from scipy.ndimage import find_objects, generate_binary_structure, label

AXES = ("x", "y", "z")
POOL_SIZE = np.array([360, 180, 70])
VOXEL_SIZE = 10
GRID = tuple(int(n) for n in POOL_SIZE // VOXEL_SIZE)
SMOOTHING_RADIUS = 1.5
THRESHOLD_SD = 1.0
MIN_VOXELS = 27
MIN_ENTRIES = 2
# Voxels sharing a face or an edge are neighbors. Corners alone do not connect.
NEIGHBORS = generate_binary_structure(3, 2)


@dataclass(frozen=True)
class Occupancy:
    """Everything that depends on the movement but not on the selected group."""

    positions: np.ndarray
    usable: np.ndarray
    voxels: np.ndarray
    dwell_ms: np.ndarray
    smooth_dwell: np.ndarray


@dataclass(frozen=True)
class SpatialFiring:
    spikes: np.ndarray
    fields: np.ndarray
    smooth_rate: np.ndarray
    outside: int


def check(cancel: Event) -> None:
    if cancel.is_set():
        raise CancelledError()


def voxel_indices(positions: np.ndarray) -> np.ndarray:
    """Flat voxel index per position. Bins are open below and closed above."""
    bins = np.ceil(positions / VOXEL_SIZE).astype(np.int64) - 1
    return np.ravel_multi_index(np.clip(bins, 0, np.array(GRID) - 1).T, GRID)


def smooth_counts(positions: np.ndarray, cancel: Event) -> np.ndarray:
    """Sum of truncated distance weights around each voxel center."""
    total = np.zeros(np.prod(GRID))
    for start in range(0, len(positions), 200_000):
        block = positions[start : start + 200_000].T / VOXEL_SIZE
        base = np.floor(block).astype(np.int64)
        offset = block - base - 0.5
        squared = {step: (offset - step) ** 2 for step in (-1, 0, 1)}
        for steps in product((-1, 0, 1), repeat=3):
            check(cancel)
            distance = sum(squared[step][axis] for axis, step in enumerate(steps))
            near = np.flatnonzero(distance < SMOOTHING_RADIUS**2)
            cell = base[:, near] + np.array(steps)[:, None]
            inside = ((cell >= 0) & (cell < np.array(GRID)[:, None])).all(axis=0)
            total += np.bincount(
                np.ravel_multi_index(cell[:, inside], GRID),
                weights=np.exp(-0.5 * np.sqrt(distance[near[inside]])),
                minlength=len(total),
            )
    return total.reshape(GRID)


def measure_occupancy(
    positions: np.ndarray, usable: np.ndarray, *, cancel: Event
) -> Occupancy:
    """Count time per voxel over the recorded and unmasked milliseconds only."""
    voxels = voxel_indices(positions)
    return Occupancy(
        positions=positions,
        usable=usable,
        voxels=voxels,
        dwell_ms=np.bincount(voxels[usable], minlength=np.prod(GRID)).reshape(GRID),
        smooth_dwell=smooth_counts(positions[usable], cancel),
    )


def divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator, denominator, out=np.zeros(GRID), where=denominator > 0
    )


def count_entries(inside: np.ndarray, fired: np.ndarray) -> int:
    """Number of separate visits to a field during which the group fired."""
    starts = np.diff(inside.astype(np.int8), prepend=0) == 1
    return len(np.unique(np.cumsum(starts)[inside & fired]))


def find_fields(occupancy: Occupancy, spike_ms: np.ndarray) -> np.ndarray:
    """Label contiguous voxels that fire above the mean and are re-entered."""
    counts = np.bincount(occupancy.voxels[spike_ms], minlength=np.prod(GRID))
    rate = divide(counts.reshape(GRID) * 1000.0, occupancy.dwell_ms)
    p = occupancy.dwell_ms / max(1, occupancy.dwell_ms.sum())
    mean = (rate * p).sum()
    deviation = np.sqrt(((rate - mean) ** 2 * p).sum())
    regions, _ = label(rate > mean + THRESHOLD_SD * deviation, NEIGHBORS)
    sizes = np.bincount(regions.ravel())
    path = regions.ravel()[occupancy.voxels[occupancy.usable]]
    fired = np.isin(np.flatnonzero(occupancy.usable), spike_ms)
    kept = [
        n
        for n in range(1, len(sizes))
        if sizes[n] >= MIN_VOXELS and count_entries(path == n, fired) >= MIN_ENTRIES
    ]
    renumbered = np.zeros(len(sizes), dtype=np.int64)
    renumbered[kept] = np.arange(1, len(kept) + 1)
    return renumbered[regions]


def spatial_firing(
    occupancy: Occupancy, spike_ms: np.ndarray, *, cancel: Event
) -> SpatialFiring:
    """Pair spikes with positions by millisecond, then find the place fields."""
    in_range = spike_ms[(spike_ms >= 0) & (spike_ms < len(occupancy.positions))]
    paired = in_range[occupancy.usable[in_range]]
    check(cancel)
    fields = find_fields(occupancy, paired)
    check(cancel)
    weights = smooth_counts(occupancy.positions[np.unique(paired)], cancel)
    return SpatialFiring(
        spikes=occupancy.positions[paired],
        fields=fields,
        smooth_rate=1000 * divide(weights, occupancy.smooth_dwell),
        outside=len(spike_ms) - len(paired),
    )


def project(rate: np.ndarray, visited: np.ndarray, axis: int) -> np.ndarray:
    """Mean rate of the visited voxels along one axis, undefined without any."""
    count = visited.sum(axis=axis)
    total = np.where(visited, rate, 0).sum(axis=axis)
    return np.where(count > 0, total / np.maximum(1, count), np.nan)
