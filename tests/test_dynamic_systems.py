"""Unit tests for src/dynamic_systems.py"""

import casadi as cas
import numpy as np
import pytest
from cas_models.discrete_time.models import (
    StateSpaceModelDT,
    StateSpaceModelDTFromABCD,
    StateSpaceModelDTTFSISO,
)
from scipy.signal import lfilter, ss2tf

from dynamic_systems import DynamicSystemDT

N_STEPS = 10

# Second-order transfer function with a delay of one time step,
# G(z) = (0.5 z + 0.2) / (z^2 - 1.2 z + 0.36)
NUM, DEN = [0.0, 0.5, 0.2], [1.0, -1.2, 0.36]


def simulate(system, U, direct_transmission=False):
    """Outputs y(0), ..., y(N-1) from inputs u(0), ..., u(N-1)."""
    system.reset()
    Y = []
    for u_k in U:
        u_k = np.atleast_1d(u_k)
        y_k = system.get_output(u_k if direct_transmission else None)
        Y.append(float(y_k))
        system.step(u_k)
    return np.array(Y)


@pytest.fixture
def u_random():
    return np.random.default_rng(0).normal(size=N_STEPS)


def test_lfilter(u_random):
    """10-step simulation gives the same outputs as scipy's lfilter."""
    dt = 0.1
    model = StateSpaceModelDTTFSISO(NUM, DEN, dt=dt)
    system = DynamicSystemDT(model, t0=2.0)
    assert not system.direct_transmission
    Y = simulate(system, u_random)
    assert np.allclose(Y, lfilter(NUM, DEN, u_random), rtol=0, atol=1e-12)
    # Time from the step count, without accumulated rounding errors
    assert system.k == N_STEPS
    assert system.t == 2.0 + N_STEPS * dt


def test_lfilter_direct_transmission(u_random):
    """Model with direct transmission: y(k) depends on u(k)."""
    num = [0.3, 0.5, 0.2]
    model = StateSpaceModelDTTFSISO(num, DEN, dt=1.0)
    system = DynamicSystemDT(model)
    assert system.direct_transmission
    Y = simulate(system, u_random, direct_transmission=True)
    assert np.allclose(Y, lfilter(num, DEN, u_random), rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="direct transmission: give u"):
        system.get_output()


def test_two_inputs_and_x0():
    """Two inputs and a non-zero initial state, compared with lfilter by
    superposition (the response to x0 is computed separately)."""
    A = np.array([[0.8, 0.1], [0.0, 0.6]])
    B = np.array([[1.0, 0.0], [0.5, 1.0]])
    C = np.array([[1.0, -1.0]])
    D = np.zeros((1, 2))
    model = StateSpaceModelDTFromABCD(A, B, C, D, dt=1.0)
    x0 = [1.0, -0.5]
    system = DynamicSystemDT(model, x0=x0)
    U = np.random.default_rng(1).normal(size=(N_STEPS, 2))
    Y = simulate(system, U)

    Y_ref = np.zeros(N_STEPS)
    for i in range(2):
        num, den = ss2tf(A, B, C, D, input=i)
        Y_ref += lfilter(num[0], den, U[:, i])
    # Free response to the initial state: C A^k x0
    Y_ref += [
        (C @ np.linalg.matrix_power(A, k) @ x0).item() for k in range(N_STEPS)
    ]
    assert np.allclose(Y, Y_ref, rtol=0, atol=1e-12)

    # reset() returns to the initial state
    system.reset()
    assert system.k == 0 and system.t == 0.0
    assert np.allclose(system.x.full().ravel(), x0)


def test_inputs():
    model = StateSpaceModelDTFromABCD(
        np.eye(2) * 0.5, np.eye(2), np.ones((1, 2)), np.zeros((1, 2)), dt=1.0
    )
    system = DynamicSystemDT(model)
    # A row vector is accepted
    system.step(np.array([[1.0, 2.0]]))
    assert np.allclose(system.x.full().ravel(), [1.0, 2.0])
    # A scalar is not broadcast to both inputs
    with pytest.raises(ValueError, match="u must be a vector of 2 elements"):
        system.step(0.5)
    with pytest.raises(ValueError, match="u must be a vector of 2 elements"):
        system.get_output([1.0, 2.0, 3.0])


def make_model_with_param(dt=1.0):
    """First-order model x(k+1) = a x(k) + u(k), y(k) = x(k), with the
    symbolic parameter a."""
    t, x, u, a = (cas.SX.sym(name) for name in ["t", "x", "u", "a"])
    F = cas.Function(
        "F", [t, x, u, a], [a * x + u], ["t", "xk", "uk", "a"], ["xkp1"]
    )
    H = cas.Function("H", [t, x, u, a], [x], ["t", "xk", "uk", "a"], ["yk"])
    return StateSpaceModelDT(F, H, n=1, dt=dt, params={"a": a})


def test_params(u_random):
    model = make_model_with_param()
    system = DynamicSystemDT(model, params={"a": 0.7})
    Y = simulate(system, u_random)
    assert np.allclose(Y, lfilter([0.0, 1.0], [1.0, -0.7], u_random))

    with pytest.raises(ValueError, match="give values for the model param"):
        DynamicSystemDT(model)
    with pytest.raises(ValueError, match="params must have values for"):
        DynamicSystemDT(model, params={"b": 0.7})
    tf_model = StateSpaceModelDTTFSISO(NUM, DEN, dt=1.0)
    with pytest.raises(ValueError, match="model has no symbolic parameters"):
        DynamicSystemDT(tf_model, params={"a": 0.7})


def test_errors():
    model = StateSpaceModelDTTFSISO(NUM, DEN, dt=1.0)
    with pytest.raises(ValueError, match="x0 must be a vector of 2 elements"):
        DynamicSystemDT(model, x0=[0.0, 0.0, 0.0])
    model_no_dt = StateSpaceModelDTTFSISO(NUM, DEN)
    with pytest.raises(ValueError, match="model has no time step"):
        DynamicSystemDT(model_no_dt)
