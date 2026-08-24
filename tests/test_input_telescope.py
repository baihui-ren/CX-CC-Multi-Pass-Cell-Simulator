import numpy as np
from src.input_telescope import (
    collimated_q, gaussian_mode_overlap, peak_intensity, reducer_summary, thin_lens,
)


def test_thin_lens_matrix():
    assert np.allclose(thin_lens(.5), [[1, 0], [-2, 1]])


def test_input_diameter_is_preserved_at_lens():
    result = reducer_summary(.015, 800e-9, 1, .5, -.1, .4, .2)
    assert np.isclose(result["d_lens"], .015)
    assert result["d_cell"] > 0 and result["d_mirror"] > 0


def test_mode_overlap_identity():
    q = collimated_q(.015, 800e-9)
    assert np.isclose(gaussian_mode_overlap(q, q), 1)


def test_peak_intensity_increases_when_spot_shrinks():
    assert peak_intensity(1e9, .001) > peak_intensity(1e9, .002)
