"""Furnace outlet temperature example of Cutler and Ramaker (1980):
fitted models, plant simulator and test scenarios.

The same steps as in siso-example-furnace-tc.ipynb, as functions, so
other notebooks can use them:

- fit continuous-time models to the step responses traced from Fig. D-5
  of Cutler (1983): fuel -> outlet temperature (second-order lag) and
  inlet temperature -> outlet temperature (first-order lag),
- sample them at Ts with whole-interval delays (1 for the fuel, 3 for
  the inlet temperature),
- build the plant model, the continuous-time models simulated with a
  time step of Ts / n_sub,
- define the setpoint and disturbance scenarios.
"""

import casadi as cas
import numpy as np
import pandas as pd
from cas_models.continuous_time.estimate import (
    estimate_params_and_continuous_delay,
)
from cas_models.continuous_time.models import (
    SSModelCTLinearFOSISO,
    SSModelCTLinearO2SISO,
)
from cas_models.discrete_time.models import (
    StateSpaceModelDTDelay,
    StateSpaceModelDTFromCTRK4,
)
from cas_models.discrete_time.simulate import (
    make_n_step_simulation_function_from_model,
)
from cas_models.transformations import (
    connect_systems_in_series,
    hstack_systems,
    set_param_values,
)

TS = 1  # sample interval (the actual interval isn't known)
N_SUB = 10  # time steps of the plant simulation per sample interval
FUEL_DELAY = 1  # delays in whole sample intervals
INLET_DELAY = 3

# Step-response coefficients sampled from Fig. D-5 of Cutler (1983)
STEP_COEFFS_D5 = pd.DataFrame(
    {
        "Fuel": [
            0.0,
            0.030,
            0.105,
            0.248,
            0.419,
            0.583,
            0.721,
            0.824,
            0.896,
            0.947,
            0.981,
            1.006,
            1.020,
            1.028,
        ],
        "Inlet temp.": [
            0.0,
            0.0,
            0.0,
            0.016,
            0.257,
            0.368,
            0.462,
            0.534,
            0.585,
            0.620,
            0.643,
            0.656,
            0.665,
            0.669,
        ],
    },
    index=pd.RangeIndex(0, 14, name="i"),
)


def _fit(model, name, params_init, param_bounds, delay_steps, Ts=TS):
    Y = STEP_COEFFS_D5[name].to_numpy(dtype=float).reshape(-1, 1)
    nT = Y.shape[0] - 1
    t = Ts * np.arange(nT + 1)
    U = np.ones((nT + 1, 1))
    params_est, _, _, sol = estimate_params_and_continuous_delay(
        model,
        t,
        U[:-1, :],
        Y,
        delay_steps=delay_steps,
        params_init=params_init,
        param_bounds=param_bounds,
        u_init=[0.0],
        solver_options={"print_level": 0},
        n_sub=4,
    )
    if not sol.stats()["success"]:
        raise RuntimeError(sol.stats()["return_status"])
    return set_param_values(model, params_est), params_est


def fit_models(Ts=TS):
    """Fit the continuous-time models to the step responses.

    Returns:
        dict with the fitted models "fuel" (second-order lag, O2) and
        "inlet" (first-order lag, FO), and their parameter values
        "fuel_params" and "inlet_params".
    """
    fuel, fuel_params = _fit(
        SSModelCTLinearO2SISO(name="O2"),
        "Fuel",
        {"K": 1.0, "T1": 1.0, "T2": 4.0},
        {"T1": (0.5, None), "T2": (0.5, None)},
        delay_steps=0,
        Ts=Ts,
    )
    inlet, inlet_params = _fit(
        SSModelCTLinearFOSISO(name="FO"),
        "Inlet temp.",
        {"K": 1.0, "T1": 1.0},
        {"T1": (0.5, None)},
        delay_steps=2,
        Ts=Ts,
    )
    return {
        "fuel": fuel,
        "inlet": inlet,
        "fuel_params": fuel_params,
        "inlet_params": inlet_params,
    }


def _with_delay(model_ct, dt, nk, name, in_name, out_name="temp_y"):
    return connect_systems_in_series(
        [
            StateSpaceModelDTFromCTRK4(model_ct, dt),
            StateSpaceModelDTDelay(nk, nu=model_ct.nu, dt=dt, name="delay"),
        ],
        name=name,
        verbose_names=True,
    ).rename(input_names={in_name: "u"}, output_names={"delay_y": out_name})


def sampled_models(fits, Ts=TS):
    """Discrete-time models sampled at Ts (RK4), with the delays.

    Returns:
        (model_fuel_dt, model_inlet_dt): casadi-models discrete-time
        models, fuel -> outlet temperature and inlet temperature ->
        outlet temperature.
    """
    fuel = _with_delay(fits["fuel"], Ts, FUEL_DELAY, "fuel", "O2_u")
    inlet = _with_delay(fits["inlet"], Ts, INLET_DELAY, "inlet", "FO_u")
    return fuel, inlet


def plant_model(fits, Ts=TS, n_sub=N_SUB):
    """The plant: the fitted continuous-time models simulated with a time
    step of Ts / n_sub, with inputs [fuel, inlet temperature]."""
    dt = Ts / n_sub
    fuel = _with_delay(fits["fuel"], dt, FUEL_DELAY * n_sub, "fuel", "O2_u")
    inlet = _with_delay(
        fits["inlet"], dt, INLET_DELAY * n_sub, "inlet", "FO_u"
    )
    return hstack_systems([fuel, inlet], name="plant", verbose_names=True)


def step_response_coeffs(model, nT=30, Ts=TS):
    """Step-response coefficients h(1), ..., h(nT) of a discrete-time
    model with one input."""
    simulate = make_n_step_simulation_function_from_model(model, nT)
    t = Ts * np.arange(nT + 1)
    U = np.ones((nT, 1))
    _, Y = simulate(t, U, cas.DM.zeros(model.n))
    return np.asarray(Y).ravel()[1:]


def simulate_interval(system, u, n_sub=N_SUB, columns=None):
    """Advance system by one sample interval, n_sub time steps, with the
    input u held constant. Returns a dataframe of the inputs and outputs
    at the start of each time step, indexed by time. The column names are
    the model's input and output names, unless columns is given."""
    u = np.asarray(u, dtype=float).ravel()
    times, rows = [], []
    for _ in range(n_sub):
        times.append(system.t)
        y = np.asarray(system.get_output()).ravel()
        rows.append(np.r_[u, y])
        system.step(u)
    if columns is None:
        columns = system.model.input_names + system.model.output_names
    return pd.DataFrame(rows, index=pd.Index(times, name="t"), columns=columns)


def fig5_setpoint(intervals_per_tick=2, y_tick=0.2, Ts=TS):
    """The square wave in the setpoint of Fig. 5 of the paper: 0 -> 5
    y-ticks at time 0, 5 -> 10 at 3 x-ticks and 10 -> 2.5 at 6 x-ticks,
    over 15 x-ticks (see siso-example-furnace-tc.ipynb for the assumed
    scales)."""
    k = np.arange(15 * intervals_per_tick + 1)
    t = Ts * k
    t_tick = intervals_per_tick * Ts
    r = np.zeros(t.shape)
    r[t >= 0] = 5.0 * y_tick
    r[t >= 3 * t_tick] = 10.0 * y_tick
    r[t >= 6 * t_tick] = 2.5 * y_tick
    return r


def disturbance_test_scenario(nT=100, Ts=TS):
    """Setpoint and inlet temperature for the disturbance tests: the
    setpoint follows the Fig. 5 steps, then stays at its final value; the
    inlet temperature steps up by 1 at t = 50 and back down at t = 75.

    Returns:
        t, r, d: arrays of length nT + 1.
    """
    t = Ts * np.arange(nT + 1)
    r_fig5 = fig5_setpoint(Ts=Ts)
    r = np.r_[r_fig5, np.full(nT + 1 - len(r_fig5), r_fig5[-1])]
    d = np.zeros(nT + 1)
    d[(t >= 50) & (t < 75)] = 1.0
    return t, r, d
