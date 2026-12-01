"""Rectangular grids of measurement sites on the probe shaft columns."""

import torch

SITE_COUNTS = (20, 50, 100)
GRID_SHAPES = {20: (5, 4), 50: (10, 5), 100: (10, 10)}  # site count -> (rows along R, columns along Z)
SHAFT_Z_CM = torch.arange(-18.0, 19.0, 3.0)  # the 13 probe shafts used as site columns


def grid_layouts(n_sites, R, Z):
    """Return every row-shifted grid for one site count as pixel indices [n_shifts, n_sites].

    Columns are spread evenly over the shafts and are the same in every layout. Rows are evenly spaced
    and move together by one pixel per shift. Pixel index = R index * len(Z) + Z index.
    """
    n_rows, n_columns = GRID_SHAPES[n_sites]
    shafts = SHAFT_Z_CM[torch.linspace(0, len(SHAFT_Z_CM) - 1, n_columns).round().long()].to(Z)
    columns = (Z[:, None] - shafts).abs().argmin(dim=0)
    if (Z[columns] - shafts).abs().max() > 1e-3:
        raise ValueError("the Z grid does not contain the shaft positions")
    rows = torch.arange(n_rows, device=Z.device) * len(R) // n_rows
    shifts = torch.arange(len(R) - int(rows[-1]), device=Z.device)
    return ((rows + shifts[:, None])[:, :, None] * len(Z) + columns).flatten(1)


def evaluation_shift(n_shifts):
    """Index of the centred layout, which is the one used for evaluation."""
    return (n_shifts - 1) // 2
