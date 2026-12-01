"""Closed-loop simulations of the furnace example with DMC and GlobPC.

Both functions simulate the same plant (a DynamicSystemDT simulated with
n_sub time steps per sample interval) with the same scenario, and return
results in the same form, so they can be compared directly:

- sim_results: one row per sample k = 0, ..., nT, indexed by time, with
  columns r (setpoint), y (output), y_m (measured output, if there is
  noise), u (fuel), du (move) and d (inlet temperature),
- plant_data: the plant inputs and output at every time step of the
  plant simulation, indexed by time, with columns u, d and y.
"""

import casadi as cas
import numpy as np
import pandas as pd

from dmc1980 import RecursivePredictor, make_control_function
from furnace import N_SUB, simulate_interval


def simulate_closed_loop_dmc(
    system,
    r,
    d,
    h,
    Hp,
    Hc,
    m,
    hd=None,
    v=None,
    lookahead=False,
    n_sub=N_SUB,
):
    """Closed-loop DMC of the plant with setpoint r(k) and inlet
    temperature d(k), k = 0, ..., nT (as in siso-example-furnace-tc.ipynb).

    Args:
        system (DynamicSystemDT): The plant, inputs [fuel, inlet temp.].
        r, d (array): Setpoint and inlet temperature, length nT + 1.
        h (array): Step-response coefficients of the fuel model.
        Hp, Hc (int): Prediction and control horizons.
        m (float): Main diagonal multiplier (move suppression).
        hd (array, optional): Step-response coefficients of the inlet
            temperature model. If given, the disturbance is measured and
            its effect is included in the predictions (feedforward).
        v (array, optional): Measurement noise added to the output.
        lookahead (bool): Use the future setpoints r(k+1), ..., r(k+Hp).
        n_sub (int): Plant time steps per sample interval.

    Returns:
        sim_results, plant_data (pd.DataFrame)
    """
    control = make_control_function(h, Hp, Hc, m=m)
    rp = RecursivePredictor(h, Hp, y0=0.0, hd=hd)
    r_ext = np.r_[r, np.full(Hp, r[-1])]
    Ts = system.model.dt * n_sub

    system.reset()
    u_prev, d_prev = 0.0, 0.0
    sim_results, plant_data = [], []
    nT = len(r) - 1
    for k in range(nT + 1):
        y_k = float(system.get_output())
        y_m = y_k if v is None else y_k + v[k]
        if hd is None:
            f_k = rp.correct(y_m)
        else:
            f_k = rp.correct(y_m, d[k] - d_prev)
        if lookahead:
            Y_sp = cas.DM(r_ext[k + 1 : k + 1 + Hp])
        else:
            Y_sp = r[k] * cas.DM.ones(Hp)
        _, du_k = control(f_k, Y_sp)
        du_k = float(du_k)
        u_k = u_prev + du_k
        results_k = {"t": k * Ts, "r": r[k], "y": y_k}
        if v is not None:
            results_k["y_m"] = y_m
        results_k.update({"u": u_k, "du": du_k, "d": d[k]})
        sim_results.append(results_k)
        if k == nT:
            break
        rp.update(du_k)
        plant_data.append(
            simulate_interval(
                system, [u_k, d[k]], n_sub=n_sub, columns=["u", "d", "y"]
            )
        )
        u_prev, d_prev = u_k, d[k]

    return pd.DataFrame(sim_results).set_index("t"), pd.concat(plant_data)


def simulate_closed_loop_globpc(
    system,
    ctrl,
    r,
    d,
    v=None,
    lookahead=False,
    n_sub=N_SUB,
):
    """Closed-loop GlobPC of the plant with setpoint r(k) and inlet
    temperature d(k), k = 0, ..., nT, using the controller's real-time
    methods compute and update at each sample.

    The inlet temperature is given to the controller only if it has a
    measured disturbance model (G_F). Its future values are not given,
    as in DMC (the controller holds d at its current value).

    Args:
        system (DynamicSystemDT): The plant, inputs [fuel, inlet temp.].
        ctrl (globpc.GlobPC): The controller.
        r, d (array): Setpoint and inlet temperature, length nT + 1.
        v (array, optional): Measurement noise added to the output.
        lookahead (bool): Give the controller the future setpoints.
        n_sub (int): Plant time steps per sample interval.

    Returns:
        sim_results, plant_data (pd.DataFrame). sim_results also has the
        contributions of the controllers to u (u_T, u_F, u_R) and the
        estimated effect of the unmeasured disturbances (y_R).
    """
    Ts = system.model.dt * n_sub
    measured_d = ctrl.nd > 0
    p = ctrl.params

    system.reset()
    ctrl.reset()
    u_prev = 0.0
    sim_results, plant_data = [], []
    nT = len(r) - 1
    for k in range(nT + 1):
        y_k = float(system.get_output())
        y_m = y_k if v is None else y_k + v[k]
        kwargs = {"w_future": r[k + 1 :]} if lookahead else {}
        u_k = ctrl.compute(
            [y_m], d=[d[k]] if measured_d else None, w=[r[k]], **kwargs
        )
        u_k = float(u_k[0])
        ctrl.update()
        info = ctrl.info
        results_k = {"t": k * Ts, "r": r[k], "y": y_k}
        if v is not None:
            results_k["y_m"] = y_m
        results_k.update(
            {
                "u": u_k,
                "du": u_k - u_prev,
                "d": d[k],
                "u_T": float(p.u_scale[0] * info.u_T[0]),
                "u_F": float(p.u_scale[0] * info.u_F[0]),
                "u_R": float(p.u_scale[0] * info.u_R[0]),
                "y_R": float(p.y_scale[0] * info.y_R[0]),
            }
        )
        sim_results.append(results_k)
        if k == nT:
            break
        plant_data.append(
            simulate_interval(
                system, [u_k, d[k]], n_sub=n_sub, columns=["u", "d", "y"]
            )
        )
        u_prev = u_k

    return pd.DataFrame(sim_results).set_index("t"), pd.concat(plant_data)
