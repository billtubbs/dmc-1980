"""Step-by-step simulation of discrete-time dynamical systems.

DynamicSystemDT simulates a discrete-time state-space model one time step
at a time, so it can be used in closed-loop simulations with a controller
that computes the input at each step:

    x(k+1) = F(t(k), x(k), u(k), p)
      y(k) = H(t(k), x(k), u(k), p)

The model can be any object with the attributes F, H (CasADi functions
with arguments t, x, u and the parameters, if any), n, nu, dt and params
(a dict of symbolic parameters, empty if there are none), such as the
discrete-time models in casadi-models (cas_models.discrete_time.models).
"""

import casadi as cas


class DynamicSystemDT:
    """Simulate a discrete-time system iteratively.

    Args:
        model: Discrete-time state-space model (see module docstring).
        x0 (array, optional): Initial state, n elements. Zeros if None.
        t0 (float): Initial time.
        params (dict, optional): Values of the model parameters, by name.
            Required if the model has symbolic parameters.

    Attributes:
        k (int): Time step count since the start (or the last reset).
        t (float): Current time, t0 + k * dt.
        x (cas.DM): Current state, x(k).
        direct_transmission (bool): Whether the output depends on the
            input at the same time step.

    Example:
        >>> plant = DynamicSystemDT(model)
        >>> y_k = plant.get_output()  # y(0)
        >>> plant.step([u_k])  # advance to k = 1
    """

    def __init__(self, model, x0=None, t0=0.0, params=None):
        if model.dt is None:
            raise ValueError("model has no time step, dt")
        if x0 is None:
            x0 = cas.DM.zeros(model.n)
        else:
            x0 = cas.DM(x0)
            if x0.shape != (model.n, 1):
                raise ValueError(
                    f"x0 must be a vector of {model.n} elements, "
                    f"not {x0.shape[0]} x {x0.shape[1]}"
                )
        if params is not None:
            if not model.params:
                raise ValueError("model has no symbolic parameters")
            if set(params) != set(model.params):
                raise ValueError(
                    f"params must have values for {list(model.params)}, "
                    f"not {list(params)}"
                )
            # Re-order to match model.params
            param_values = [params[name] for name in model.params]
        elif model.params:
            raise ValueError(
                f"give values for the model parameters {list(model.params)}"
            )
        else:
            param_values = []
        # Whether the output depends on the input (direct transmission)
        x_sym = cas.SX.sym("x", model.n)
        u_sym = cas.SX.sym("u", model.nu)
        self.direct_transmission = cas.depends_on(
            model.H(t0, x_sym, u_sym, *param_values), u_sym
        )
        self.model = model
        self.x0 = x0
        self.t0 = t0
        self.params = params
        self.param_values = param_values
        self.reset()

    def reset(self):
        """Return to the initial time and state."""
        self.k = 0
        self.t = self.t0
        self.x = self.x0

    def _check_input(self, u):
        """u as a column vector of nu elements (no broadcasting of a
        scalar to all the inputs, which CasADi functions would do)."""
        u = cas.DM(u)
        nu = self.model.nu
        if u.shape == (1, nu):
            u = u.T
        if u.shape != (nu, 1):
            raise ValueError(
                f"u must be a vector of {nu} elements, "
                f"not {u.shape[0]} x {u.shape[1]}"
            )
        return u

    def step(self, u):
        """Advance one time step with input u(k): x(k) -> x(k+1)."""
        u = self._check_input(u)
        self.x = self.model.F(self.t, self.x, u, *self.param_values)
        # Time from the step count, so rounding errors don't accumulate
        self.k += 1
        self.t = self.t0 + self.k * self.model.dt

    def get_output(self, u=None):
        """Output y(k). The input u(k) is only needed if the model has
        direct transmission."""
        if u is None:
            if self.direct_transmission:
                raise ValueError("model has direct transmission: give u")
            u = cas.DM.zeros(self.model.nu)
        else:
            u = self._check_input(u)
        return self.model.H(self.t, self.x, u, *self.param_values)
