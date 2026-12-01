import numpy as np

from flare_reconstruction.operators import MU_0, compute_current_density, compute_divergence

# An uneven, non-square grid catches swapped axes and any assumption of uniform spacing.
R = 0.64 + 0.235 * np.linspace(0, 1, 48) ** 1.5
Z = -0.21 + 0.41 * np.linspace(0, 1, 42) ** 0.8
R_grid, Z_grid = np.meshgrid(R, Z, indexing="ij")


def test_divergence_vanishes_for_a_divergence_free_field():
    k = 3.0
    divergence = compute_divergence(k * R_grid, -2 * k * Z_grid, R, Z)
    assert divergence.shape == (46, 40)
    assert np.allclose(divergence, 0, atol=1e-9)


def test_current_density_of_a_linear_field_has_the_known_sign_and_size():
    a, b = 2.0, 5.0
    JY = compute_current_density(a * Z_grid[None], b * R_grid[None], R, Z)
    assert JY.shape == (1, 46, 40)
    assert np.allclose(JY, (a - b) / MU_0)
