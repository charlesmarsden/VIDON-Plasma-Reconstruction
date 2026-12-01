"""Finite-difference operators on the (R, Z) grid.

Fields have shape [..., R, Z]. Results are on the interior grid [..., R - 2, Z - 2],
where every centered stencil is complete.
"""

import math

MU_0 = 4e-7 * math.pi  # H/m
TESLA_PER_GAUSS = 1e-4
METERS_PER_CM = 1e-2


def derivative(values, coordinates, axis):
    """Three-point centered first derivative along `axis`, at interior points only.

    The weights allow uneven spacing and are exact for quadratics.
    """
    values = values.swapaxes(axis, -1)
    step_before = coordinates[1:-1] - coordinates[:-2]
    step_after = coordinates[2:] - coordinates[1:-1]
    result = (
        -step_after / (step_before * (step_before + step_after)) * values[..., :-2]
        + (step_after - step_before) / (step_before * step_after) * values[..., 1:-1]
        + step_before / (step_after * (step_before + step_after)) * values[..., 2:]
    )
    return result.swapaxes(axis, -1)


def compute_divergence(BR, BZ, R, Z):
    """Reduced cylindrical divergence (1/R) d(R BR)/dR + dBZ/dZ, in field units per length unit."""
    radial = derivative(R[:, None] * BR, R, axis=-2) / R[1:-1, None]
    axial = derivative(BZ, Z, axis=-1)
    return radial[..., :, 1:-1] + axial[..., 1:-1, :]


def compute_current_density(BR, BZ, R, Z):
    """Toroidal current density (dBR/dZ - dBZ/dR) / mu_0 in A/m^2, from tesla and meters."""
    dBR_dZ = derivative(BR, Z, axis=-1)
    dBZ_dR = derivative(BZ, R, axis=-2)
    return (dBR_dZ[..., 1:-1, :] - dBZ_dR[..., :, 1:-1]) / MU_0
