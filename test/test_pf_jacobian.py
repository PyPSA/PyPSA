# SPDX-FileCopyrightText: PyPSA Contributors
#
# SPDX-License-Identifier: MIT

"""Unit tests for the precomputed CSR AC power-flow Jacobian helper."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, csr_matrix, hstack, vstack

from pypsa.network.power_flow import _make_pf_jacobian


def _reference_jacobian(
    Y: csc_matrix | csr_matrix,
    V: np.ndarray,
    n_pvs: int,
    distribute_slack: bool = False,
    slack_weights: np.ndarray | None = None,
) -> csr_matrix:
    n_b = Y.shape[0]
    n_pvpq = n_b - 1
    n_pq = n_b - 1 - n_pvs
    index = np.arange(n_b)
    V_diag = csr_matrix((V, (index, index)))
    V_norm_diag = csr_matrix((V / abs(V), (index, index)))
    I_diag = csr_matrix((Y @ V, (index, index)))

    dS_dVa = 1j * V_diag @ np.conj(I_diag - Y @ V_diag)
    dS_dVm = V_norm_diag @ np.conj(I_diag) + V_diag @ np.conj(Y @ V_norm_diag)

    J10 = dS_dVa[1 + n_pvs :, 1:].imag
    J11 = dS_dVm[1 + n_pvs :, 1 + n_pvs :].imag
    if distribute_slack and slack_weights is not None:
        J00 = dS_dVa[:, 1:].real
        J01 = dS_dVm[:, 1 + n_pvs :].real
        J02 = csr_matrix(slack_weights, (1, 1 + n_pvpq)).T
        J12 = csr_matrix((1, n_pq)).T
        return vstack([hstack([J00, J01, J02]), hstack([J10, J11, J12])], format="csr")
    J00 = dS_dVa[1:, 1:].real
    J01 = dS_dVm[1:, 1 + n_pvs :].real
    return vstack([hstack([J00, J01]), hstack([J10, J11])], format="csr")


@pytest.mark.parametrize("distribute_slack", [False, True])
@pytest.mark.parametrize("n_pvs", [0, 2, 5])
@pytest.mark.parametrize("zero_diag", [False, True])
def test_make_pf_jacobian_matches_reference(
    distribute_slack: bool, n_pvs: int, zero_diag: bool
) -> None:
    """Verify precomputed CSR Jacobian matches reference sparse block assembly."""
    rng = np.random.default_rng(42)
    n_b = 6
    A = rng.normal(size=(n_b, n_b)) + 1j * rng.normal(size=(n_b, n_b))
    # Keep sparse pattern (~50% entries) and test both non-zero and missing zero diagonals
    mask = rng.random((n_b, n_b)) < 0.5
    A = np.where(mask, A, 0.0)
    if zero_diag:
        A[0, 0] = 0.0
        A[3, 3] = 0.0
    Y = csc_matrix(A)
    V = rng.uniform(0.95, 1.05, n_b) * np.exp(1j * rng.uniform(-0.3, 0.3, n_b))
    slack_weights = rng.uniform(0.0, 1.0, n_b) if distribute_slack else None
    if slack_weights is not None:
        slack_weights /= slack_weights.sum()

    jac_fn = _make_pf_jacobian(Y, n_pvs=n_pvs, distribute_slack=distribute_slack)
    got = jac_fn(V, slack_weights).toarray()
    ref = _reference_jacobian(
        Y,
        V,
        n_pvs=n_pvs,
        distribute_slack=distribute_slack,
        slack_weights=slack_weights,
    ).toarray()

    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
