"""Tests for closed_loop: GlobPC with DMC's tuning, unfiltered bias
correction and reference models of 1 makes the same moves as DMC."""

import casadi as cas
import numpy as np
import pytest
from cas_models.control_conversion import to_control
from globpc import GlobPC, SubController

import furnace
from closed_loop import simulate_closed_loop_dmc, simulate_closed_loop_globpc
from dmc1980 import dynamic_matrix, move_suppression_weights
from dynamic_systems import DynamicSystemDT

cas.GlobalOptions.setNumpyMode(1)


@pytest.fixture(scope="module")
def setup():
    fits = furnace.fit_models()
    model_fuel_dt, model_inlet_dt = furnace.sampled_models(fits)
    return {
        "h": furnace.step_response_coeffs(model_fuel_dt),
        "hd": furnace.step_response_coeffs(model_inlet_dt),
        "G_T": to_control(model_fuel_dt),
        "G_F": to_control(model_inlet_dt),
        "plant": DynamicSystemDT(furnace.plant_model(fits)),
    }


@pytest.mark.parametrize("measured", [False, True])
def test_globpc_equals_dmc(setup, measured):
    s = setup
    Hp, Hc, m = 30, 10, 1.005
    lam = np.array(
        move_suppression_weights(dynamic_matrix(s["h"], Hp, Hc), m)
    ).ravel()
    sub = SubController(Hp=Hp, Hc=Hc, lam=lam)
    _, r, d = furnace.disturbance_test_scenario(nT=100)
    if measured:
        ctrl = GlobPC(s["G_T"], C_T=sub, G_F=s["G_F"], C_F=sub, C_R=sub)
        hd = s["hd"]
    else:
        ctrl = GlobPC(s["G_T"], C_T=sub, C_R=sub)
        hd = None
    dmc, _ = simulate_closed_loop_dmc(
        s["plant"], r, d, s["h"], Hp, Hc, m, hd=hd, lookahead=True
    )
    gpc, _ = simulate_closed_loop_globpc(
        s["plant"], ctrl, r, d, lookahead=True
    )
    # Small differences from the truncated step-response model in DMC
    np.testing.assert_allclose(gpc["u"], dmc["u"], atol=1e-3)
    np.testing.assert_allclose(gpc["y"], dmc["y"], atol=1e-3)
    # Contributions add up to u
    np.testing.assert_allclose(
        gpc["u_T"] + gpc["u_F"] + gpc["u_R"], gpc["u"], atol=1e-12
    )
