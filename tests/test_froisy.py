"""Tests of the plant model of Froisy's example (src/froisy.py)."""

import control
import numpy as np
import pytest

from froisy import plant_model


@pytest.mark.parametrize(
    "k1, k2, T1, T2, Ts, delay",
    [
        (1.0, 1.0, 15.0, 10.0, 1.0, 10),
        (0.8, 1.3, 5.0, 12.0, 0.5, 3),
    ],
)
def test_plant_model_step_response(k1, k2, T1, T2, Ts, delay):
    """With a zero-order hold, the sampled step response equals the
    continuous-time step response at the sample times: y1 for the first
    lag, and for y2 the two lags in series (T1 != T2), delayed."""
    P = plant_model(k1, k2, T1, T2, Ts, delay)
    assert P.nstates == 2 + delay
    assert P.dt == Ts
    nT = 60
    t = Ts * np.arange(nT)
    _, Y = control.step_response(P, T=t)
    Y = np.squeeze(Y)  # (2, nT)

    y1 = k1 * (1 - np.exp(-t / T1))
    x2 = (
        k1
        * k2
        * (1 - (T1 * np.exp(-t / T1) - T2 * np.exp(-t / T2)) / (T1 - T2))
    )
    y2 = np.r_[np.zeros(delay), x2[: nT - delay]]
    assert np.allclose(Y[0], y1)
    assert np.allclose(Y[1], y2)
