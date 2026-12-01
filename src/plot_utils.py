"""Plotting functions for the DMC example notebooks."""

import matplotlib.pyplot as plt


def make_io_plots(sim_results, plant_data, title=None):
    """Output and inputs of a closed-loop simulation.

    Args:
        sim_results (pd.DataFrame): Results at the samples, indexed by
            time, with columns r (setpoint), y (output), u (manipulated
            input) and d (disturbance input), and optionally y_m
            (measured output, with noise), which is plotted instead of y
            at the samples.
        plant_data (pd.DataFrame): Plant simulation data at every time step
            between the samples, indexed by time, with column y.
        title (str, optional): Added to the title of the outputs plot.

    Returns:
        fig, axes
    """
    t = sim_results.index

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 5.5))

    ax = axes[0]
    ax.plot(plant_data.index, plant_data["y"], color="C0", label="$y(t)$")
    if "y_m" in sim_results:
        # Measured output, with noise
        ax.plot(t, sim_results["y_m"], ".", color="C0", label="$y_m(k)$")
    else:
        ax.plot(t, sim_results["y"], ".", color="C0", label="$y(k)$")
    ax.step(
        t, sim_results["r"], ":", where="post", color="C0", label="$y_{sp}(k)$"
    )
    ax.set_ylabel("Outlet temp.")
    ax.grid(True)
    ax.legend()
    ax.set_title("Outputs" if title is None else f"Outputs, {title}")

    ax = axes[1]
    ax.step(t, sim_results["u"], where="post", label="Fuel, $u(k)$")
    ax.set_ylabel("Fuel")
    ax.grid(True)
    ax.legend()
    ax.set_title("Manipulated input")

    ax = axes[2]
    ax.step(
        t,
        sim_results["d"],
        where="post",
        color="C1",
        label="Inlet temp., $d(k)$",
    )
    ax.set_xlabel("Time interval")
    ax.set_ylabel("Inlet temp.")
    ax.grid(True)
    ax.legend()
    ax.set_title("Disturbance input")

    return fig, axes


def make_io_plots_fig5(results, plant_data, title, intervals_per_tick=None):
    """Outputs and inputs of the simulations of the Fig. 5 test in Cutler
    and Ramaker (1980), with m = 1.005 and m = 1, side by side.

    Args:
        results (dict): Results at the samples for each multiplier m, as
            dataframes indexed by the sample number k, with columns r, y
            and u.
        plant_data (dict): Plant simulation data at every time step between
            the samples for each m, as dataframes indexed by time, with
            column y.
        title (str): Added to the title of the outputs plot.
        intervals_per_tick (int, optional): Sample intervals per x-tick in
            the paper's figure. If given, there are minor x-ticks at the
            paper's ticks, and labels every 3 ticks.

    Returns:
        fig, axes
    """
    cases = [(1.005, "-", "C0"), (1.0, "--", "C1")]
    k = results[1.005].index.to_numpy()
    r = results[1.005]["r"]

    fig, axes = plt.subplots(1, 2, sharex=True, figsize=(7, 3.5))

    ax = axes[0]
    ax.step(k, r, "k:", where="post", label="Setpoint")
    for m, style, color in cases:
        data = plant_data[m]
        ax.plot(
            data.index, data["y"], style, color=color, label=f"m = {m:.3f}"
        )
        ax.plot(k, results[m]["y"], ".", color=color)
    ax.set_xlabel("Time interval")
    ax.set_ylabel("Outlet temp. (°C)")
    ax.grid(True, which="both")
    ax.legend(fontsize="small", loc="upper right")
    ax.set_title(f"Outputs, {title}")

    ax = axes[1]
    for m, style, color in cases:
        ax.step(
            k,
            results[m]["u"],
            style,
            where="post",
            color=color,
            label=f"m = {m:.3f}",
        )
    if intervals_per_tick is not None:
        # Ticks as in the paper, labels every 3 ticks
        ax.set_xticks(k[:: 3 * intervals_per_tick])
        ax.set_xticks(k[::intervals_per_tick], minor=True)
    ax.set_xlabel("Time interval")
    ax.set_ylabel("Fuel")
    ax.grid(True, which="both")
    ax.legend(fontsize="small", loc="upper right")
    ax.set_title("Inputs")

    return fig, axes


def make_comparison_plots(results, plant_data, title=None):
    """Output and inputs of closed-loop simulations with different
    controllers, on the same axes.

    Each controller has its own colour. The plant output between the
    samples is a line and the output at the samples (measured, if there
    is noise) is dots, in the same colour. The setpoint, the same for all
    the simulations, is a dotted black line.

    Args:
        results (dict): Results at the samples for each controller, as
            returned by the closed-loop simulation functions, keyed by a
            label.
        plant_data (dict): Plant data at every time step, with the same
            keys.
        title (str, optional): Added to the title of the outputs plot.

    Returns:
        fig, axes
    """
    first = next(iter(results.values()))
    t = first.index

    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 5.5))

    ax = axes[0]
    for i, (label, res) in enumerate(results.items()):
        color = f"C{i}"
        data = plant_data[label]
        ax.plot(data.index, data["y"], color=color, alpha=0.8, label=label)
        y_k = res["y_m"] if "y_m" in res else res["y"]
        ax.plot(t, y_k, ".", color=color, alpha=0.5)
    ax.step(t, first["r"], ":", where="post", color="k", label="Setpoint")
    ax.set_ylabel("Outlet temp.")
    ax.grid(True)
    ax.legend(fontsize="small")
    ax.set_title("Outputs" if title is None else f"Outputs, {title}")

    ax = axes[1]
    for i, (label, res) in enumerate(results.items()):
        ax.step(
            t, res["u"], where="post", color=f"C{i}", alpha=0.8, label=label
        )
    ax.set_ylabel("Fuel")
    ax.grid(True)
    ax.legend(fontsize="small")
    ax.set_title("Manipulated input")

    ax = axes[2]
    ax.step(t, first["d"], where="post", color="C0", label="Inlet temp., $d$")
    ax.set_xlabel("Time interval")
    ax.set_ylabel("Inlet temp.")
    ax.grid(True)
    ax.legend(fontsize="small")
    ax.set_title("Disturbance input")

    return fig, axes
