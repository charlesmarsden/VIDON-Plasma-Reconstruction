import numpy as np
import torch

from flare_reconstruction.baselines import (
    apply_lse,
    compute_covariances,
    compute_lse_operators,
    compute_spline_operator,
)


def test_lse_recovers_fields_that_follow_the_training_covariance():
    rng = np.random.default_rng(0)
    patterns = rng.normal(size=(4, 30, 3))  # every frame is a mix of four patterns over 30 pixels
    B = np.einsum("stk,kpc->stpc", rng.normal(size=(10, 6, 4)), patterns).astype(np.float32)
    sites = np.array([2, 7, 11, 19, 23, 28])
    operators = torch.tensor(compute_lse_operators(compute_covariances(B, n_folds=5), sites, regularization=1e-9))
    unseen = torch.tensor(np.einsum("bk,kpc->bpc", rng.normal(size=(3, 4)), patterns))

    estimate = apply_lse(operators, unseen[:, sites], folds=torch.tensor([0, 3, 5]))

    assert torch.allclose(estimate, unseen, atol=1e-5)


def test_each_fold_covariance_leaves_out_its_own_shots():
    B = np.random.default_rng(0).normal(size=(7, 2, 5, 3)).astype(np.float32)

    covariances = compute_covariances(B, n_folds=3)

    def direct(shots):
        x = shots.transpose(0, 1, 3, 2).reshape(-1, 15).astype(np.float64)
        return x.T @ x / len(x)

    assert covariances.shape == (4, 15, 15)
    assert np.allclose(covariances[1], direct(B[np.arange(7) % 3 != 1]))
    assert np.allclose(covariances[3], direct(B))


def test_spline_reproduces_a_linear_field():
    R, Z = np.meshgrid(64 + 0.5 * np.arange(6), np.arange(-2.0, 3.0), indexing="ij")
    coordinates = np.stack([R, Z], axis=-1).reshape(-1, 2)
    sites = np.array([0, 4, 12, 17, 25, 29])
    values = 2 * coordinates[:, 0] - 3 * coordinates[:, 1] + 1

    operator = compute_spline_operator(coordinates, sites)

    assert operator.shape == (30, 6)
    assert np.allclose(operator @ values[sites], values)
