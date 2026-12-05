# dmc-1980

An implementation of the original Dynamic Matrix Control (DMC) algorithm
of Cutler and Ramaker (1980), and a replication of the simulations in
Froisy (2006) that show two drawbacks of the way DMC handles unmeasured
disturbances: its output bias update can't estimate the process's
internal state, and it passes measurement noise straight to the
controller.

The aims are:

1. To implement DMC as described in the 1980 paper (unconstrained, with
   the paper's move suppression) and reproduce the furnace example
   (Fig. 5).
2. To replicate the disturbance rejection example of Froisy (2006,
   section 5.1, Figs. 3 and 4), which compares output bias updating with
   disturbance models and state estimation, and to extend it with
   measurement noise.
3. To compare DMC with Global Predictive Control (GlobPC), using the
   [pyglobpc](https://github.com/billtubbs/pyglobpc) package, which
   reproduces DMC as a special case and also allows other disturbance
   models.

## Background and motivation

Froisy (2006, p. 1427), describing why AspenTech developed a new MPC
product, summarized the limitations of the industrial MPC of the time:

> Despite being mature, existing MPC products are not suitable for all
> applications or they do not capture all the benefits possible when
> they do apply. Compromises are inherent with finite models and/or
> finite prediction and control horizons. The typical approach of
> reconciling model predictions with measurements by simply biasing
> predictions is clearly not optimal. Shortcuts in formulating the
> “dynamic move plan” optimization due to computational complexity
> result in suboptimal control, even if an optimal estimate of the future
> process evolution were available. Of course, these are the things that
> the academic community had been saying since first dissecting early
> industrial MPC technology.

This was written in 2006 and may not reflect the industrial software
available today.

The specific motivation for this project was the point about biasing
predictions: to examine the consequences of DMC's approach to disturbance rejection,
which corrects the predictions with an output bias, the difference
between the measured and predicted output, held constant over the
prediction horizon. This *output bias update* is simple and gives
offset-free control, but it can't correct the internal state of the
process model, and it passes measurement noise straight to the control
action. Both problems can be addressed with a model of how the
disturbances enter the process, added to the process model, and a state
estimator such as a Kalman filter. The estimator uses each new
measurement to correct the internal states of the model, not just the
predicted outputs, and its tuning sets the trade-off between a fast
response to disturbances and sensitivity to measurement noise.
State-space models are the natural form for this, and this is the
approach Froisy describes.

## Notebooks

Start with [DMC-equations.ipynb](DMC-equations.ipynb). It introduces the
DMC equations from the paper, explains the notation used in the other
notebooks and the code, and summarizes how constraints were later added
to DMC.

- [siso-example-furnace-tc.ipynb](siso-example-furnace-tc.ipynb): models
  of the paper's furnace (fuel and inlet temperature to outlet
  temperature), the first DMC move decision, the setpoint tracking
  example of Fig. 5, and tests with unmeasured and measured disturbances
  and measurement noise.
- [dmc-vs-globpc-furnace.ipynb](dmc-vs-globpc-furnace.ipynb): GlobPC on
  the same furnace example. With the disturbance model
  G_R = 1/(1 − q⁻¹), it gives the same control actions as DMC; with a
  filtered bias, it's less sensitive to measurement noise.
- [froisy-disturbance-models.ipynb](froisy-disturbance-models.ipynb):
  Froisy's example, replicated with GlobPC (DMC's bias update, an input
  disturbance model, and an intermediate measurement), then repeated
  with measurement noise.

![Replication of Froisy's Fig. 4](images/froisy_fig4_replication.svg)

*Replication of Froisy's Fig. 4: response to a unit step disturbance at
the process input, with the same controller tuning in each case. DMC's
output bias update (1) only sees the disturbance when it reaches the
controlled output y₂, after the dead time, and then corrects slowly,
because it doesn't update the model's internal state. An input
disturbance model with a Kalman filter (2) estimates the disturbance
and rejects it faster. Measuring the intermediate output y₁ as well (3)
detects it almost immediately.*

## Code

The modules in [src/](src/):

- `dmc1980.py`: the DMC prediction equations, cost function and
  control law (CasADi), for one manipulated input and an optional
  measured disturbance.
- `furnace.py`: models and simulation scenarios of the furnace example.
- `froisy.py`: the plant and simulation of Froisy's example.
- `closed_loop.py`: closed-loop simulations of DMC and GlobPC.
- `dynamic_systems.py`, `plot_utils.py`: simulation and plotting
  utilities.

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -e ../pyglobpc  # for the GlobPC notebooks
pytest
```

pyglobpc isn't on PyPI yet; clone it next to this repository first.

## References

- C. R. Cutler and B. L. Ramaker, "Dynamic Matrix Control — A Computer
  Control Algorithm," *Proceedings of the 1980 Joint Automatic Control
  Conference*, San Francisco, CA, 1980, paper WP5-B.
- C. R. Cutler, *Dynamic Matrix Control: An Optimal Multivariable
  Control Algorithm with Constraints*, PhD dissertation, University of
  Houston, 1983.
- J. B. Froisy, "Model predictive control—Building a bridge between
  theory and practice," *Computers & Chemical Engineering*, 30 (2006),
  1426–1435.
- A. Desbiens, D. Hodouin and M. Milot, *Model-Based Predictive
  Control: A General Framework*, course notes for GEL-7029, Université
  Laval, 2016 (updated 2020).
