"""Unconstrained Dynamic Matrix Control (DMC) after Cutler and Ramaker (1980).

Constructs the DMC prediction equations and the least-squares cost function
with move suppression as CasADi functions, for a single-input, single-output
process described by a truncated step-response model. Optionally, one
measured disturbance (feedforward) input d can be included, with its own
step-response coefficients h_d(i) (the b_i of eq. 3 in the paper).

The free response f can be calculated in two equivalent ways:

1. Standard form (as in DMC-equations.ipynb): from the current measurement
   y(k) and the last N-1 input moves, f = [y(k), ..., y(k)]' + P @ du_past.
   See make_free_response_function.
2. Recursive form (as in Cutler and Ramaker, 1980, p. 5): a stored vector of
   predicted outputs is corrected with the current measurement, then
   shifted forward one interval and updated with the effect of the input
   move made. See RecursivePredictor.

Notation follows DMC-equations.ipynb:

    h(i), i = 1, ..., N   step-response coefficients, with h(i) = h(N) for
                          i > N (the process is assumed to have settled).
                          In the code, h[0] is h(1).
    Hp                    prediction horizon
    Hc                    control horizon (Hc <= Hp)
    dU                    future input moves [du(k), ..., du(k+Hc-1)]
    du_past               past input moves [du(k-N+1), ..., du(k-1)]
                          (oldest first, as in the notebook)
    h_d(i), i = 1, ..., Nd
                          step-response coefficients of the measured
                          disturbance (optional), h_d(0) = 0. In the code,
                          hd[0] is h_d(1).
    dd_past               measured disturbance changes
                          [dd(k-Nd+1), ..., dd(k)] (oldest first). dd(k) =
                          d(k) - d(k-1) is known at time k, so it is
                          included. Future disturbance changes are assumed
                          to be zero.
    f                     free response [f(k+1), ..., f(k+Hp)]
    Y_hat = G @ dU + f    predicted outputs [y(k+1|k), ..., y(k+Hp|k)]
    J = (Y_sp - Y_hat)' (Y_sp - Y_hat) + dU' Lambda dU

Reference: C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control - A
Computer Control Algorithm," Proceedings of the 1980 Joint Automatic Control
Conference, San Francisco, CA, 1980.
"""

import casadi as cas
import numpy as np


def step_coeff(h, i):
    """Step-response coefficient h(i) for i >= 1 (1-based index).

    Returns h(N) for i > N, where N = len(h), i.e. the response is assumed to
    have settled after N samples. Returns 0 for i < 1.
    """
    if i < 1:
        return 0.0
    return h[min(i, len(h)) - 1]


def dynamic_matrix(h, Hp, Hc):
    """Dynamic matrix G (Hp x Hc).

    G[j-1, l-1] = h(j - l + 1) for j >= l, otherwise 0, so that the forced
    response is G @ dU.
    """
    if Hc > Hp:
        raise ValueError("control horizon Hc must not exceed Hp")
    G = np.zeros((Hp, Hc))
    for j in range(1, Hp + 1):
        for l in range(1, min(j, Hc) + 1):
            G[j - 1, l - 1] = step_coeff(h, j - l + 1)
    return G


def past_inputs_matrix(h, Hp):
    """Matrix of past-input coefficients P (Hp x (N-1)).

    Row j, column for du(k-i) contains h(j + i) - h(i), for i = N-1, ..., 1.
    Columns are ordered oldest first: du(k-N+1), ..., du(k-1).
    """
    N = len(h)
    P = np.zeros((Hp, N - 1))
    for j in range(1, Hp + 1):
        for c in range(N - 1):
            i = N - 1 - c
            P[j - 1, c] = step_coeff(h, j + i) - step_coeff(h, i)
    return P


def past_disturbance_matrix(hd, Hp):
    """Matrix of measured-disturbance coefficients P_d (Hp x Nd).

    Row j, column for dd(k-i) contains h_d(j + i) - h_d(i), for
    i = Nd-1, ..., 0, with h_d(0) = 0. Columns are ordered oldest first:
    dd(k-Nd+1), ..., dd(k). Unlike P, it includes the current change dd(k),
    which is measured at time k.
    """
    Nd = len(hd)
    Pd = np.zeros((Hp, Nd))
    for j in range(1, Hp + 1):
        for c in range(Nd):
            i = Nd - 1 - c
            Pd[j - 1, c] = step_coeff(hd, j + i) - step_coeff(hd, i)
    return Pd


def move_suppression_weights(G, m):
    """Move-suppression weights lambda_j = (m - 1) [G'G]_jj.

    Equivalent to multiplying the main diagonal of G'G by m, as described
    in Cutler and Ramaker (1980). m = 1 means no move suppression.
    """
    return (m - 1.0) * np.diag(G.T @ G)


def make_free_response_function(h, Hp, hd=None):
    """CasADi function for the free response in standard form.

    free_response(y_k, du_past) -> f, or with a measured disturbance (hd
    given), free_response(y_k, du_past, dd_past) -> f

    Inputs:
        y_k      (1 x 1) current output measurement
        du_past  ((N-1) x 1) past input moves, oldest first
        dd_past  (Nd x 1) measured disturbance changes, oldest first,
                 ending with dd(k) (only if hd is given)
    Outputs:
        f        (Hp x 1) free response
    """
    N = len(h)
    P = cas.DM(past_inputs_matrix(h, Hp))
    y_k = cas.SX.sym("y_k")
    du_past = cas.SX.sym("du_past", N - 1)
    f = y_k * cas.DM.ones(Hp) + P @ du_past
    if hd is None:
        return cas.Function(
            "free_response", [y_k, du_past], [f], ["y_k", "du_past"], ["f"]
        )
    Pd = cas.DM(past_disturbance_matrix(hd, Hp))
    dd_past = cas.SX.sym("dd_past", len(hd))
    f = f + Pd @ dd_past
    return cas.Function(
        "free_response",
        [y_k, du_past, dd_past],
        [f],
        ["y_k", "du_past", "dd_past"],
        ["f"],
    )


def make_prediction_function(h, Hp, Hc):
    """CasADi function for the predictions over the prediction horizon.

    predict(dU, f) -> Y_hat

    Inputs:
        dU       (Hc x 1) future input moves
        f        (Hp x 1) free response (from either formulation)
    Outputs:
        Y_hat    (Hp x 1) predicted outputs
    """
    G = cas.DM(dynamic_matrix(h, Hp, Hc))
    dU = cas.SX.sym("dU", Hc)
    f = cas.SX.sym("f", Hp)
    Y_hat = G @ dU + f
    return cas.Function("predict", [dU, f], [Y_hat], ["dU", "f"], ["Y_hat"])


def make_cost_function(h, Hp, Hc, m=1.0):
    """CasADi function for the DMC objective function.

    J(dU, Y_sp, f) -> (J, Y_hat)

    J = sum of squared predicted tracking errors over the prediction horizon
        + sum_j lambda_j du(k+j-1)^2,
    with lambda_j = (m - 1) [G'G]_jj (move suppression, see
    move_suppression_weights).

    Inputs:
        dU       (Hc x 1) future input moves
        Y_sp     (Hp x 1) setpoints [y_sp(k+1), ..., y_sp(k+Hp)]
        f        (Hp x 1) free response (from either formulation)
    Outputs:
        J        (1 x 1) cost
        Y_hat    (Hp x 1) predicted outputs
    """
    predict = make_prediction_function(h, Hp, Hc)
    lam = move_suppression_weights(dynamic_matrix(h, Hp, Hc), m)
    Lambda = cas.DM(np.diag(lam))

    dU = cas.SX.sym("dU", Hc)
    Y_sp = cas.SX.sym("Y_sp", Hp)
    f = cas.SX.sym("f", Hp)

    Y_hat = predict(dU, f)
    E = Y_sp - Y_hat
    J = E.T @ E + dU.T @ Lambda @ dU

    return cas.Function(
        "J", [dU, Y_sp, f], [J, Y_hat], ["dU", "Y_sp", "f"], ["J", "Y_hat"]
    )


class RecursivePredictor:
    """Free response from a stored prediction vector (recursive form).

    Implements the procedure described in Cutler and Ramaker (1980, p. 5).
    The stored vector Y holds the predicted outputs at times k, k+1, ...,
    k+L-1 based on the input moves made up to time k-1, where
    L = max(Hp + 1, N, Nd + 1) so that the responses to past changes have
    settled by the end of the vector. At each time step:

    1. correct(y_k, dd_k): the difference between the measurement y(k)
       and its prediction Y[0] is added to all the elements of Y (feedback
       for unmeasured disturbances and model errors). If a measured
       disturbance is included (hd given), the effect of its change dd(k),
       h_d(j) dd(k) on y(k+j), is then added (feedforward). The free
       response f = Y[1:Hp+1] is returned.
    2. update(du_k): the effect of the input move made, du(k), is added and
       the vector is shifted forward one interval. The last element is
       repeated, which is equivalent to assuming h(i) = h(N) for i > N.

    The vector is initialized to y0 at all times, i.e. the process is
    assumed to be at steady state, as in the paper.

    Note: the paper also adds the effect of the planned future moves to the
    stored vector, so that each new solution is a correction to the previous
    plan. That is not done here, so the result is identical to the standard
    form (make_free_response_function).
    """

    def __init__(self, h, Hp, y0=0.0, hd=None):
        self.h = np.asarray(h, dtype=float)
        self.Hp = Hp
        self.hd = None if hd is None else np.asarray(hd, dtype=float)
        Nd = 0 if hd is None else len(self.hd)
        # Nd + 1, since dd(k) acts from time k, one interval before du(k)
        self.L = max(Hp + 1, len(h), Nd + 1)
        # Step-response coefficients h(1), ..., h(L)
        self.S = np.array(
            [step_coeff(self.h, j) for j in range(1, self.L + 1)]
        )
        # Disturbance coefficients h_d(0), ..., h_d(L-1), aligned with the
        # stored predictions at times k, ..., k+L-1
        if self.hd is not None:
            self.Sd = np.array([step_coeff(self.hd, j) for j in range(self.L)])
        self.Y = np.full(self.L, float(y0))

    def correct(self, y_k, dd_k=None):
        """Correct the stored predictions with y(k), add the effect of the
        measured disturbance change dd(k) (if hd was given), and return f.
        """
        self.Y = self.Y + (y_k - self.Y[0])
        if self.hd is None:
            if dd_k is not None:
                raise ValueError("dd_k given but no hd coefficients")
        else:
            if dd_k is None:
                raise ValueError("dd_k is required when hd is given")
            self.Y = self.Y + self.Sd * dd_k
        return self.Y[1 : self.Hp + 1].copy()

    def update(self, du_k):
        """Add the effect of du(k) and shift the vector forward one interval."""
        self.Y = np.append(self.Y[1:], self.Y[-1]) + self.S * du_k
