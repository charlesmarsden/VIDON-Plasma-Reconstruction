import torch

from flare_reconstruction.sites import GRID_SHAPES, SHAFT_Z_CM, evaluation_shift, grid_layouts

R = 64.002 + 0.5 * torch.arange(48)
Z = torch.arange(-21.0, 21.0)


def test_every_layout_is_a_full_grid_on_shaft_columns():
    for n_sites, (n_rows, n_columns) in GRID_SHAPES.items():
        layouts = grid_layouts(n_sites, R, Z)
        rows, columns = layouts // len(Z), layouts % len(Z)

        assert layouts.shape[1] == n_sites == n_rows * n_columns
        assert layouts.min() >= 0 and layouts.max() < len(R) * len(Z)
        assert torch.isin(Z[columns], SHAFT_Z_CM).all()
        for layout_rows, layout_columns in zip(rows, columns):
            assert len(layout_rows.unique()) == n_rows and len(layout_columns.unique()) == n_columns
        assert len(layouts.unique(dim=0)) == len(layouts)  # every shift is a different layout


def test_evaluation_layouts_are_centred_with_evenly_spaced_columns():
    for n_sites, expected_columns in {20: [-18, -6, 6, 18], 50: [-18, -9, 0, 9, 18]}.items():
        layouts = grid_layouts(n_sites, R, Z)
        sites = layouts[evaluation_shift(len(layouts))]
        rows = (sites // len(Z)).unique()

        assert Z[sites % len(Z)].unique().tolist() == expected_columns
        assert abs(int(rows[0]) - (len(R) - 1 - int(rows[-1]))) <= 1  # equal margins at both ends of R
