"""Plant and simulation for the disturbance rejection example of Froisy
(2006), section 5.1.

The plant (Fig. 3 of the paper) is two first-order lags in series, with
a dead time in the second:

    u -> 1 / (15 s + 1) -> y1 -> exp(-10 s) / (10 s + 1) -> y2

Physically, a distillation column with steam (u) as the manipulated
input, an intermediate tray temperature (y1), measured but not
controlled, and a composition (y2), the controlled output. The
unmeasured disturbance enters at the input.

The paper doesn't give the sample time, the size of the disturbance or
the controller tuning. Here the sample time is 1 time unit, so the dead
time is 10 samples.
"""

import control
import numpy as np
import pandas as pd

TS = 1.0  # sample time
DELAY = 10  # dead time of the second lag, in samples
T1, T2 = 15.0, 10.0  # time constants of the two lags


def plant_model(k1=1.0, k2=1.0, T1=T1, T2=T2, Ts=TS, delay=DELAY):
    """Discrete-time model of the plant, outputs [y1, y2].

    The two lags are connected in series in continuous time, with x2 the
    output of the second lag before the dead time, then sampled together
    with a zero-order hold on u. Sampling each lag on its own and
    multiplying the results would assume that y1, the input to the second
    lag, is held constant between samples, which it isn't.

    In continuous time, the series connection is

        d [y1] = [-1/T1    0   ] [y1] + [k1/T1] u
        - [x2]   [k2/T2  -1/T2 ] [x2]   [  0  ]
        dt

    with outputs y1 and x2 (C = I, D = 0). The realization python-control
    builds from the transfer functions has states scaled from these, e.g.
    T1 y1 / k1. The dead time is added after sampling, as z^-delay on x2,
    so y2(k) = x2(k - delay). The model has 2 + delay states.

    Args:
        k1, k2 (float): Gains of the first and second lags (1 in the
            paper; other values give a plant-model mismatch).
        T1, T2 (float): Time constants of the first and second lags.
        Ts (float): Sample time.
        delay (int): Dead time in samples.

    Returns:
        control.StateSpace: One input (u), two outputs (y1, y2).
    """
    G1 = control.tf([k1], [T1, 1], inputs="u", outputs="y1")
    G2 = control.tf([k2], [T2, 1], inputs="y1", outputs="x2")
    lags = control.interconnect([G1, G2], inputs="u", outputs=["y1", "x2"])
    lags_d = control.c2d(lags, Ts, "zoh")

    # Dead time on the second output only: diag(1, z^-delay)
    z = control.tf([1, 0], [1], Ts)
    no_delay = control.ss([], [], [], 1.0, dt=Ts)
    delays = control.append(no_delay, control.ss(z**-delay))
    return delays * lags_d


def simulate(
    ctrl, plant, nT, p, measured=(0, 1), v=None, q=None, sensor_bias=None
):
    """Closed-loop simulation with an unmeasured disturbance at the input.

    At each sample k the controller receives the measured outputs, then
    u(k) is applied, with the disturbance p(k) added: the plant input is
    u(k) + p(k). The setpoints are 0.

    Args:
        ctrl (globpc.GlobPC): Controller, with outputs ``measured``.
        plant (control.StateSpace): Plant from ``plant_model``.
        nT (int): Number of samples.
        p (array): Input disturbance, length nT.
        measured (tuple): Indices of the plant outputs the controller
            receives: (1,) for y2 only, (0, 1) for y1 and y2.
        v (array, optional): Measurement noise, shape (nT, 2).
        q (array, optional): Disturbances added to the outputs, shape
            (nT, 2). Unlike sensor_bias, they are part of the true
            outputs.
        sensor_bias (array, optional): Bias added to the measurements,
            shape (nT, 2).

    Returns:
        pd.DataFrame: One row per sample, indexed by time, with the true
        outputs y1 and y2, their measurements y1_m and y2_m, the input u,
        the disturbance p and the contribution of the regulation
        controller u_R.
    """
    A, B, C = plant.A, plant.B, plant.C
    x = np.zeros(A.shape[0])
    ctrl.reset()
    rows = []
    measured = list(measured)
    for k in range(nT):
        y = C @ x
        if q is not None:
            y = y + q[k]
        y_m = y.copy()
        if v is not None:
            y_m = y_m + v[k]
        if sensor_bias is not None:
            y_m = y_m + sensor_bias[k]
        u = ctrl.step(y_m[measured], w=np.zeros(len(measured)))
        rows.append(
            {
                "t": k * plant.dt,
                "y1": y[0],
                "y2": y[1],
                "y1_m": y_m[0],
                "y2_m": y_m[1],
                "u": u[0],
                "p": p[k],
                "u_R": ctrl.info.u_R[0],
            }
        )
        x = A @ x + B[:, 0] * (u[0] + p[k])
    return pd.DataFrame(rows).set_index("t")
