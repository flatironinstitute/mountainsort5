import numpy as np
from mountainsort5.schemes.sorting_scheme1 import align_templates


def test_align_templates_offsets_stay_in_range():
    # Random templates can have negative pairwise inner products. These used to
    # be used as negative weights, so the weighted mean of the offsets could be
    # many orders of magnitude outside the range of possible offsets (and
    # overflow the int32 offsets array).
    for seed in range(300):
        rng = np.random.default_rng(seed)
        K = int(rng.integers(3, 6))
        T = int(rng.integers(4, 12))
        templates = rng.standard_normal((K, T, 1)).astype(np.float32)
        offsets = align_templates(templates)
        # Each update is a weighted mean of (pairwise offset + current offset)
        # and pairwise offsets are within +/- T // 2, so one offset can grow by
        # at most T // 2 per update. There are at most 20 passes of K updates.
        assert np.abs(offsets).max() <= 20 * K * (T // 2), (seed, offsets)


def test_align_templates_recovers_known_shifts():
    rng = np.random.default_rng(0)
    T = 20
    base = rng.standard_normal((T, 2)).astype(np.float32)
    shifts = [0, 3, -2]
    templates = np.stack([np.roll(base, shift=-s, axis=0) for s in shifts])
    offsets = align_templates(templates)
    # Aligned templates agree with each other: shifting by the offsets makes
    # all of them (nearly) identical.
    aligned = np.stack([np.roll(templates[k], shift=offsets[k], axis=0) for k in range(3)])
    assert np.allclose(aligned[0], aligned[1]) and np.allclose(aligned[0], aligned[2])
