import csv

import pytest
import torch
from test_train import make_study

from flare_reconstruction.data import load_fields
from flare_reconstruction.decomposition import run_decomposition, squared_errors, trunk_space
from flare_reconstruction.models import VIDON
from flare_reconstruction.train import train


def test_errors_match_the_formulas_of_the_paper_for_a_trunk_that_is_not_orthogonal():
    torch.manual_seed(0)
    coordinates = torch.cartesian_prod(torch.linspace(-1, 1, 6), torch.linspace(-1, 1, 5))
    model = VIDON(coordinates, rank=4, n_heads=2, width=8)
    T = model.trunk(coordinates).detach().double()  # [n = 30, N = 4]
    A, B, lse_error = torch.randn(30, 21), torch.randn(21, 4), torch.randn(30, 21)  # m = 7 frames x 3 components
    projection = T @ torch.linalg.pinv(T)

    def frames(matrix):
        return matrix.float().unflatten(1, (7, 3)).transpose(0, 1)

    sums = squared_errors(frames(T @ B.double().T), frames(A), frames(lse_error), trunk_space(model))

    expected = {
        "squared_target": A.square().sum(),
        "total_error": (T @ B.double().T - A).square().sum(),
        "trunk_error": ((torch.eye(30) - projection) @ A.double()).square().sum(),
        "branch_error": (T @ (B.double().T - torch.linalg.pinv(T) @ A.double())).square().sum(),
        "lse_branch_error": (projection @ lse_error.double()).square().sum(),
    }
    for name, value in expected.items():
        assert sums[name].item() == pytest.approx(value.item(), rel=1e-4), name
    assert sums["total_error"].item() == pytest.approx((sums["trunk_error"] + sums["branch_error"]).item(), rel=1e-5)
    assert sums["mode_error"].sum().item() == pytest.approx(sums["branch_error"].item(), rel=1e-4)


def test_decomposition_of_trained_networks_satisfies_the_identities_of_the_paper(tmp_path):
    config = make_study(tmp_path)
    for trunk, use_lse in (("svd", False), ("svd", True), ("learned", False), ("attention", False)):
        train(config, trunk, use_lse, rank=3, seed=0)

    run_decomposition(config)

    def read(name, file_name):
        with (tmp_path / "runs" / name / file_name).open() as file:
            rows = list(csv.DictReader(file))
        return [{key: value if key == "split" else float(value) for key, value in row.items()} for row in rows]

    assert not (tmp_path / "runs" / "vidon_attention_rank3_seed0" / "decomposition.csv").exists()  # it has no trunk
    assert not (tmp_path / "runs" / "vidon_learned_rank3_seed0" / "modes.csv").exists()
    # the training data matrix of a network added to LSE holds the targets at the three site counts
    for name, n_matrices in (("vidon_svd_rank3_seed0", 1), ("vidon_svd_lse_rank3_seed0", 3)):
        rows, modes = read(name, "decomposition.csv"), read(name, "modes.csv")
        n_train_columns = n_matrices * rows[0]["n_columns"]
        singular = [mode["singular_value"] for mode in modes[:3]]
        assert singular == sorted(singular, reverse=True)
        for row in rows:
            row_modes = [mode for mode in modes if (mode["split"], mode["n_sites"]) == (row["split"], row["n_sites"])]
            # equation 3, and the branch error as the sum of the weighted mode losses (equations 7 and 8)
            assert row["total_error"] == pytest.approx(row["trunk_error"] + row["branch_error"], rel=1e-5)
            weighted = sum(mode["singular_value"] ** 2 * mode["mode_loss"] for mode in row_modes)
            assert row["branch_error"] == pytest.approx(row["n_columns"] / n_train_columns * weighted, rel=1e-3)
            if n_matrices == 3:  # the LSE estimate of the target of a network added to LSE is zero
                assert [mode["lse_loss"] for mode in row_modes] == [mode["base_loss"] for mode in row_modes]
        # the base loss is 1 on the training data matrix
        for mode in range(3):
            base = [row["base_loss"] for row in modes if row["split"] == "train" and row["mode"] == mode + 1]
            assert sum(base[:n_matrices]) / n_matrices == pytest.approx(1, rel=1e-4)

    # the modes of the network alone belong to the largest singular values of the normalized training fields,
    # and its trunk error on them is the energy of the singular values that were left out
    training_fields = load_fields(config, torch.device("cpu")).B["train"]
    singular = torch.linalg.svdvals(training_fields.double().transpose(2, 3).flatten(0, 2))
    assert [mode["singular_value"] for mode in read("vidon_svd_rank3_seed0", "modes.csv")[:3]] == pytest.approx(
        singular[:3].tolist(), rel=1e-4
    )
    assert read("vidon_svd_rank3_seed0", "decomposition.csv")[0]["trunk_error"] == pytest.approx(
        singular[3:].square().sum().item(), rel=1e-4
    )
