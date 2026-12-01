"""Unconstrained Dynamic Matrix Control (DMC) after Cutler and Ramaker (1980).

Constructs the DMC prediction equations, the least-squares cost function
with move suppression and its solution in CasADi, for a single-input,
single-output process described by a truncated step-response model.
Optionally, one measured disturbance (feedforward) input d can be included,
with its own step-response coefficients h_d(i) (the b_i of eq. 3 in the
paper).

Numeric or symbolic coefficients and tuning: the step-response
coefficients h, hd and the move-suppressixon factor m can be numbers (lists,
NumPy arrays, cas.DM) or CasADi symbols (e.g. m = cas.SX.sym("m"),
h = cas.SX.sym("h", N)). The matrix functions (dynamic_matrix, ...) then
return cas.DM or symbolic expressions, and the make_..._function functions
add the symbols as extra inputs of the CasADi functions they make, after
the others, in the order h, hd, m. This allows, for example, tuning m by
optimizing a closed-loop simulation.

The free response f can be calculated in two equivalent ways:

1. Standard form (as in DMC-equations.ipynb): from the current measurement
   y(k) and the last N-1 input moves, f = [y(k), ..., y(k)]' + P @ du_past.
   See make_free_response_function.
2. Recursive form (as in Cutler and Ramaker, 1980, p. 5): a stored vector of
   predicted outputs is corrected with the current measurement, then
   shifted forward one interval and updated with the effect of the input
   move made. See make_predictor_functions and RecursivePredictor.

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
    K                     gain matrix, dU = K @ (Y_sp - f) minimizes J

Reference: C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control - A
Computer Control Algorithm," Proceedings of the 1980 Joint Automatic Control
Conference, San Francisco, CA, 1980.
"""

import casadi as cas
import numpy as np

_SYMBOLIC = (cas.SX, cas.MX)


def _as_column(x):
    """x as a CasADi column vector: a symbolic one as it is, anything
    else as a cas.DM."""
    if isinstance(x, _SYMBOLIC):
        if not x.is_column():
            raise ValueError(f"expected a column vector, not {x.shape}")
        return x
    return cas.DM(np.asarray(x, dtype=float).reshape(-1, 1))


def _as_matrix(x):
    """x as a CasADi matrix (cas.DM unless symbolic)."""
    if isinstance(x, _SYMBOLIC):
        return x
    return cas.DM(np.asarray(x, dtype=float))


def _is_symbolic(x):
    return isinstance(x, _SYMBOLIC) and not x.is_constant()


def _symbolic_args(**named):
    """The names and symbols of the arguments that are symbolic (extra
    inputs of a CasADi function), in the order given. Each must be a
    symbol (cas.SX.sym or cas.MX.sym), not an expression."""
    names, symbols = [], []
    for name, x in named.items():
        if _is_symbolic(x):
            if not x.is_valid_input():
                raise ValueError(
                    f"{name} must be numeric or a CasADi symbol "
                    f"(e.g. cas.SX.sym({name!r}, ...)), not an expression"
                )
            names.append(name)
            symbols.append(x)
    return names, symbols


def _sym(*args):
    """cas.MX.sym if any of args is MX, else cas.SX.sym (symbols can't
    be mixed)."""
    if any(isinstance(x, cas.MX) for x in args):
        return cas.MX.sym
    return cas.SX.sym


def step_coeff(h, i):
    """Step-response coefficient h(i) for i >= 1 (1-based index).

    Returns h(N) for i > N, where N = len(h), i.e. the response is assumed to
    have settled after N samples. Returns 0 for i < 1.
    """
    if i < 1:
        return 0.0
    return h[min(i, h.shape[0] if hasattr(h, "shape") else len(h)) - 1]


def dynamic_matrix(h, Hp, Hc):
    """Dynamic matrix G (Hp x Hc).

    G[j-1, l-1] = h(j - l + 1) for j >= l, otherwise 0, so that the forced
    response is G @ dU. A cas.DM, or symbolic if h is.
    """
    if Hc > Hp:
        raise ValueError("control horizon Hc must not exceed Hp")
    h = _as_column(h)
    G = type(h).zeros(Hp, Hc)
    for j in range(1, Hp + 1):
        for l in range(1, min(j, Hc) + 1):
            G[j - 1, l - 1] = step_coeff(h, j - l + 1)
    return G


def past_inputs_matrix(h, Hp):
    """Matrix of past-input coefficients P (Hp x (N-1)).

    Row j, column for du(k-i) contains h(j + i) - h(i), for i = N-1, ..., 1.
    Columns are ordered oldest first: du(k-N+1), ..., du(k-1). A cas.DM,
    or symbolic if h is.
    """
    h = _as_column(h)
    N = h.shape[0]
    P = type(h).zeros(Hp, N - 1)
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
    which is measured at time k. A cas.DM, or symbolic if hd is.
    """
    hd = _as_column(hd)
    Nd = hd.shape[0]
    Pd = type(hd).zeros(Hp, Nd)
    for j in range(1, Hp + 1):
        for c in range(Nd):
            i = Nd - 1 - c
            Pd[j - 1, c] = step_coeff(hd, j + i) - step_coeff(hd, i)
    return Pd


def move_suppression_weights(G, m):
    """Move-suppression weights lambda_j = (m - 1) [G'G]_jj (Hc x 1).

    Equivalent to multiplying the main diagonal of G'G by m, as described
    in Cutler and Ramaker (1980). m = 1 means no move suppression.
    """
    G = _as_matrix(G)
    return (m - 1.0) * cas.diag(G.T @ G)


def gain_matrix(G, m=1.0):
    """Gain matrix K = (G'G + Lambda)^-1 G' (Hc x Hp), so that the moves
    minimizing J are dU = K @ (Y_sp - f). Lambda = diag(lambda_j), see
    move_suppression_weights. Computed with cas.solve (no explicit
    inverse). Constant for given G and m, so it can be computed once.
    """
    G = _as_matrix(G)
    A = G.T @ G + cas.diag(move_suppression_weights(G, m))
    return cas.solve(A, G.T)


def make_free_response_function(h, Hp, hd=None):
    """CasADi function for the free response in standard form.

    free_response(y_k, du_past) -> f, or with a measured disturbance (hd
    given), free_response(y_k, du_past, dd_past) -> f, followed by h and
    hd as inputs if they are symbolic.

    Inputs:
        y_k      (1 x 1) current output measurement
        du_past  ((N-1) x 1) past input moves, oldest first
        dd_past  (Nd x 1) measured disturbance changes, oldest first,
                 ending with dd(k) (only if hd is given)
    Outputs:
        f        (Hp x 1) free response
    """
    h = _as_column(h)
    sym = _sym(h, hd)
    y_k = sym("y_k")
    du_past = sym("du_past", h.shape[0] - 1)
    f = y_k * cas.DM.ones(Hp) + past_inputs_matrix(h, Hp) @ du_past
    inputs, names = [y_k, du_past], ["y_k", "du_past"]
    if hd is not None:
        hd = _as_column(hd)
        dd_past = sym("dd_past", hd.shape[0])
        f = f + past_disturbance_matrix(hd, Hp) @ dd_past
        inputs.append(dd_past)
        names.append("dd_past")
    p_names, p_symbols = _symbolic_args(h=h, hd=hd)
    return cas.Function(
        "free_response", inputs + p_symbols, [f], names + p_names, ["f"]
    )


def make_prediction_function(h, Hp, Hc):
    """CasADi function for the predictions over the prediction horizon.

    predict(dU, f) -> Y_hat, followed by h as an input if it is symbolic.

    Inputs:
        dU       (Hc x 1) future input moves
        f        (Hp x 1) free response (from either formulation)
    Outputs:
        Y_hat    (Hp x 1) predicted outputs
    """
    h = _as_column(h)
    sym = _sym(h)
    dU = sym("dU", Hc)
    f = sym("f", Hp)
    Y_hat = dynamic_matrix(h, Hp, Hc) @ dU + f
    p_names, p_symbols = _symbolic_args(h=h)
    return cas.Function(
        "predict",
        [dU, f] + p_symbols,
        [Y_hat],
        ["dU", "f"] + p_names,
        ["Y_hat"],
    )


def make_cost_function(h, Hp, Hc, m=1.0):
    """CasADi function for the DMC objective function.

    J(dU, Y_sp, f) -> (J, Y_hat), followed by h and m as inputs if they
    are symbolic.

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
    h = _as_column(h)
    sym = _sym(h, m)
    dU = sym("dU", Hc)
    Y_sp = sym("Y_sp", Hp)
    f = sym("f", Hp)

    G = dynamic_matrix(h, Hp, Hc)
    lam = move_suppression_weights(G, m)
    Y_hat = G @ dU + f
    E = Y_sp - Y_hat
    J = E.T @ E + dU.T @ (lam * dU)

    p_names, p_symbols = _symbolic_args(h=h, m=m)
    return cas.Function(
        "J",
        [dU, Y_sp, f] + p_symbols,
        [J, Y_hat],
        ["dU", "Y_sp", "f"] + p_names,
        ["J", "Y_hat"],
    )


def make_control_function(h, Hp, Hc, m=1.0):
    """CasADi function for the unconstrained DMC solution.

    control(f, Y_sp) -> (dU, du_k), followed by h and m as inputs if they
    are symbolic.

    dU = K @ (Y_sp - f) minimizes J (see make_cost_function), with the gain
    matrix K = (G'G + Lambda)^-1 G' (see gain_matrix). If h and m are
    numeric, K is computed once, here, so each call is a matrix-vector
    product. Only the first move, du_k = du(k), is implemented (receding
    horizon), which only needs the first row of K.

    Inputs:
        f        (Hp x 1) free response (from either formulation)
        Y_sp     (Hp x 1) setpoints [y_sp(k+1), ..., y_sp(k+Hp)]
    Outputs:
        dU       (Hc x 1) planned input moves [du(k), ..., du(k+Hc-1)]
        du_k     (1 x 1) the move to implement now, du(k)
    """
    h = _as_column(h)
    sym = _sym(h, m)
    f = sym("f", Hp)
    Y_sp = sym("Y_sp", Hp)
    K = gain_matrix(dynamic_matrix(h, Hp, Hc), m)
    dU = K @ (Y_sp - f)
    p_names, p_symbols = _symbolic_args(h=h, m=m)
    return cas.Function(
        "control",
        [f, Y_sp] + p_symbols,
        [dU, dU[0]],
        ["f", "Y_sp"] + p_names,
        ["dU", "du_k"],
    )


def predictor_length(h, Hp, hd=None):
    """Length L of the stored prediction vector of the recursive form,
    L = max(Hp + 1, N, Nd + 1), so that the responses to past changes
    have settled by its end (Nd + 1, since dd(k) acts from time k, one
    interval before du(k))."""
    N = _as_column(h).shape[0]
    Nd = 0 if hd is None else _as_column(hd).shape[0]
    return max(Hp + 1, N, Nd + 1)


def make_predictor_functions(h, Hp, hd=None):
    """CasADi functions for the recursive form of the free response.

    correct(Y, y_k) -> (Y_corr, f), or with a measured disturbance (hd
    given), correct(Y, y_k, dd_k) -> (Y_corr, f)
    update(Y, du_k) -> Y_next
    each followed by h and hd as inputs if they are symbolic.

    Y (L x 1) holds the predicted outputs at times k, k+1, ..., k+L-1
    based on the input moves made up to time k-1 (L = predictor_length()).

    correct: the difference between the measurement y(k) and its
    prediction Y[0] is added to all the elements of Y (feedback for
    unmeasured disturbances and model errors). If a measured disturbance
    is included, the effect of its change dd(k), h_d(j) dd(k) on y(k+j),
    is then added (feedforward). Returns the corrected vector and the free
    response f = Y_corr[1:Hp+1].

    update: the effect of the input move made, du(k), is added and the
    vector is shifted forward one interval. The last element is repeated,
    which is equivalent to assuming h(i) = h(N) for i > N.

    These are pure functions (the vector is an input and an output), so a
    closed loop can be built from them symbolically.
    """
    h = _as_column(h)
    hd = None if hd is None else _as_column(hd)
    L = predictor_length(h, Hp, hd)
    sym = _sym(h, hd)
    p_names, p_symbols = _symbolic_args(h=h, hd=hd)

    # Step-response coefficients h(1), ..., h(L)
    S = cas.vertcat(*[step_coeff(h, j) for j in range(1, L + 1)])
    Y = sym("Y", L)
    y_k = sym("y_k")
    Y_corr = Y + (y_k - Y[0])
    inputs, names = [Y, y_k], ["Y", "y_k"]
    if hd is not None:
        # Disturbance coefficients h_d(0), ..., h_d(L-1), aligned with the
        # stored predictions at times k, ..., k+L-1
        Sd = cas.vertcat(*[step_coeff(hd, j) for j in range(L)])
        dd_k = sym("dd_k")
        Y_corr = Y_corr + Sd * dd_k
        inputs.append(dd_k)
        names.append("dd_k")
    correct = cas.Function(
        "correct",
        inputs + p_symbols,
        [Y_corr, Y_corr[1 : Hp + 1]],
        names + p_names,
        ["Y_corr", "f"],
    )

    du_k = sym("du_k")
    Y_next = cas.vertcat(Y[1:], Y[L - 1]) + S * du_k
    update = cas.Function(
        "update",
        [Y, du_k] + p_symbols,
        [Y_next],
        ["Y", "du_k"] + p_names,
        ["Y_next"],
    )
    return correct, update


class RecursivePredictor:
    """Free response from a stored prediction vector (recursive form).

    Implements the procedure described in Cutler and Ramaker (1980, p. 5)
    with the CasADi functions of make_predictor_functions, keeping the
    stored vector Y (L x 1, a cas.DM, or symbolic if h, hd or y0 are). At
    each time step:

    1. correct(y_k, dd_k): corrects Y with the measurement y(k) and adds
       the effect of the measured disturbance change dd(k) (if hd given).
       Returns the free response f (Hp x 1).
    2. update(du_k): adds the effect of the input move made, du(k), and
       shifts Y forward one interval.

    The vector is initialized to y0 at all times, i.e. the process is
    assumed to be at steady state, as in the paper.

    This gives the same free response as the standard form
    (make_free_response_function). The paper's step-by-step description
    also adds the effect of the planned future moves to the stored vector
    and solves for corrections to that plan; its simplified calculation,
    which computes only the first move, is the form used here. The two are
    equivalent without move suppression (m = 1), not otherwise.
    """

    def __init__(self, h, Hp, y0=0.0, hd=None):
        self.h = _as_column(h)
        self.hd = None if hd is None else _as_column(hd)
        self.Hp = Hp
        self.L = predictor_length(self.h, Hp, self.hd)
        self._correct, self._update = make_predictor_functions(
            self.h, Hp, self.hd
        )
        # Values of the symbolic coefficients, if any, for the calls
        self._p = _symbolic_args(h=self.h, hd=self.hd)[1]
        self.Y = y0 * cas.DM.ones(self.L)

    def correct(self, y_k, dd_k=None):
        """Correct the stored predictions with y(k), add the effect of the
        measured disturbance change dd(k) (if hd was given), and return f.
        """
        if self.hd is None:
            if dd_k is not None:
                raise ValueError("dd_k given but no hd coefficients")
            self.Y, f = self._correct(self.Y, y_k, *self._p)
        else:
            if dd_k is None:
                raise ValueError("dd_k is required when hd is given")
            self.Y, f = self._correct(self.Y, y_k, dd_k, *self._p)
        return f

    def update(self, du_k):
        """Add the effect of du(k) and shift the vector forward one interval."""
        self.Y = self._update(self.Y, du_k, *self._p)
