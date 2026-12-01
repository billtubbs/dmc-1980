"""Unit tests for src/dmc1980.py"""

import casadi as cas
import numpy as np
import pytest

from dmc1980 import (
    RecursivePredictor,
    dynamic_matrix,
    gain_matrix,
    make_control_function,
    make_cost_function,
    make_free_response_function,
    make_prediction_function,
    make_predictor_functions,
    move_suppression_weights,
    past_disturbance_matrix,
    past_inputs_matrix,
    predictor_length,
)

N, Nd, Hp, Hc, M = 12, 14, 10, 4, 1.05


@pytest.fixture
def coeffs():
    h = 1 - np.exp(-np.arange(1, N + 1) / 3)
    # Disturbance response with a 2-step dead time
    hd = np.r_[0, 0, 0.7 * (1 - np.exp(-np.arange(1, Nd - 1) / 2.5))]
    return h, hd


def h_of(h, i):
    """h(i), 1-based, h(i) = h(N) for i > N, 0 for i < 1 (reference)"""
    return 0.0 if i < 1 else h[min(i, len(h)) - 1]


def test_matrices(coeffs):
    h, hd = coeffs
    G = dynamic_matrix(h, Hp, Hc)
    assert isinstance(G, cas.DM) and G.shape == (Hp, Hc)
    G_ref = np.array(
        [
            [h_of(h, j - l + 1) for l in range(1, Hc + 1)]
            for j in range(1, Hp + 1)
        ]
    )
    assert np.array_equal(G.full(), G_ref)

    P = past_inputs_matrix(h, Hp)
    assert P.shape == (Hp, N - 1)
    # Column for du(k-i), i = N-1, ..., 1
    P_ref = np.array(
        [
            [h_of(h, j + i) - h_of(h, i) for i in range(N - 1, 0, -1)]
            for j in range(1, Hp + 1)
        ]
    )
    assert np.array_equal(P.full(), P_ref)

    Pd = past_disturbance_matrix(hd, Hp)
    assert Pd.shape == (Hp, Nd)
    # Last column is for dd(k): h_d(j)
    assert np.array_equal(
        Pd.full()[:, -1], [h_of(hd, j) for j in range(1, Hp + 1)]
    )

    lam = move_suppression_weights(G, M)
    assert lam.shape == (Hc, 1)
    assert np.allclose(lam.full().ravel(), (M - 1) * np.diag(G_ref.T @ G_ref))

    with pytest.raises(ValueError, match="Hc must not exceed Hp"):
        dynamic_matrix(h, 3, 4)


def test_free_response_forms(coeffs):
    """Standard and recursive forms give the true free response of the
    step-response model (by convolution), with a measured disturbance."""
    h, hd = coeffs
    rng = np.random.default_rng(0)
    nT = 50
    du = rng.normal(size=nT) * (rng.random(nT) < 0.3)
    dd = rng.normal(size=nT) * (rng.random(nT) < 0.3)

    def y_conv(k, du, dd):
        return sum(
            h_of(h, i) * du[k - i] + h_of(hd, i) * dd[k - i]
            for i in range(1, k + 1)
        )

    free_response = make_free_response_function(h, Hp, hd=hd)
    rp = RecursivePredictor(h, Hp, hd=hd)
    for k in range(nT - Hp):
        y_k = y_conv(k, du, dd)
        du_past = [du[k - i] if k >= i else 0 for i in range(N - 1, 0, -1)]
        dd_past = [dd[k - i] if k >= i else 0 for i in range(Nd - 1, -1, -1)]
        f_std = free_response(y_k, du_past, dd_past).full().ravel()
        f_rec = rp.correct(y_k, dd[k]).full().ravel()
        rp.update(du[k])
        # True free response: no moves from k on, no disturbance changes
        # after k
        du_f, dd_f = du.copy(), dd.copy()
        du_f[k:], dd_f[k + 1 :] = 0, 0
        f_true = [y_conv(k + j, du_f, dd_f) for j in range(1, Hp + 1)]
        assert np.allclose(f_std, f_true, rtol=0, atol=1e-12)
        assert np.allclose(f_rec, f_true, rtol=0, atol=1e-12)


def test_predictor_errors(coeffs):
    h, hd = coeffs
    with pytest.raises(ValueError, match="dd_k given"):
        RecursivePredictor(h, Hp).correct(0.0, 1.0)
    with pytest.raises(ValueError, match="dd_k is required"):
        RecursivePredictor(h, Hp, hd=hd).correct(0.0)
    assert predictor_length(h, Hp) == max(Hp + 1, N)
    assert predictor_length(h, Hp, hd) == max(Hp + 1, N, Nd + 1)


@pytest.mark.parametrize("m", [1.0, M])
def test_control_function(coeffs, m):
    """dU minimizes J: the same as the normal equations, and the gradient
    of J is zero there."""
    h, _ = coeffs
    rng = np.random.default_rng(1)
    f = rng.normal(size=Hp)
    Y_sp = np.ones(Hp)
    control = make_control_function(h, Hp, Hc, m)
    dU, du_k = control(f, Y_sp)
    assert dU.shape == (Hc, 1) and float(du_k) == float(dU[0])

    G = dynamic_matrix(h, Hp, Hc).full()
    lam = (m - 1) * np.diag(G.T @ G)
    dU_ref = np.linalg.solve(G.T @ G + np.diag(lam), G.T @ (Y_sp - f))
    # G'G is ill-conditioned without move suppression (cond. ~ 2e3)
    assert np.allclose(dU.full().ravel(), dU_ref, rtol=1e-10, atol=0)
    K = gain_matrix(G, m)
    assert np.allclose((K @ (Y_sp - f)).full().ravel(), dU_ref)

    J = make_cost_function(h, Hp, Hc, m)
    dU_sym = cas.SX.sym("dU", Hc)
    grad = cas.Function(
        "grad", [dU_sym], [cas.gradient(J(dU_sym, Y_sp, f)[0], dU_sym)]
    )
    assert np.allclose(grad(dU).full(), 0, atol=1e-10)

    # Predictions from the prediction function and the cost function
    _, Y_hat = J(dU, Y_sp, f)
    predict = make_prediction_function(h, Hp, Hc)
    assert np.allclose(predict(dU, f).full(), Y_hat.full())
    assert np.allclose(Y_hat.full().ravel(), G @ dU_ref + f)


def test_symbolic(coeffs):
    """Symbolic h, hd and m become extra function inputs and give the same
    values as the numeric ones."""
    h, hd = coeffs
    hs, hds, ms = cas.SX.sym("h", N), cas.SX.sym("hd", Nd), cas.SX.sym("m")
    rng = np.random.default_rng(2)
    f, Y_sp, dU = rng.normal(size=Hp), np.ones(Hp), rng.normal(size=Hc)

    control = make_control_function(hs, Hp, Hc, ms)
    assert control.name_in() == ["f", "Y_sp", "h", "m"]
    assert np.allclose(
        control(f, Y_sp, h, M)[0].full(),
        make_control_function(h, Hp, Hc, M)(f, Y_sp)[0].full(),
    )
    J = make_cost_function(h, Hp, Hc, ms)
    assert J.name_in() == ["dU", "Y_sp", "f", "m"]
    assert np.isclose(
        float(J(dU, Y_sp, f, M)[0]),
        float(make_cost_function(h, Hp, Hc, M)(dU, Y_sp, f)[0]),
    )
    free_response = make_free_response_function(hs, Hp, hd=hds)
    assert free_response.name_in() == ["y_k", "du_past", "dd_past", "h", "hd"]
    correct, update = make_predictor_functions(hs, Hp, hd=hds)
    assert correct.name_in() == ["Y", "y_k", "dd_k", "h", "hd"]
    assert update.name_in() == ["Y", "du_k", "h", "hd"]

    # The recursive predictor with symbolic coefficients gives expressions
    rp = RecursivePredictor(hs, Hp)
    y = cas.SX.sym("y")
    f_sym = rp.correct(y)
    assert isinstance(f_sym, cas.SX) and f_sym.shape == (Hp, 1)

    with pytest.raises(ValueError, match="not an expression"):
        make_cost_function(h, Hp, Hc, 2 * ms)
