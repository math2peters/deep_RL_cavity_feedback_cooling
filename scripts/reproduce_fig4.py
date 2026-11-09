"""Draw Fig. 4 and save its numbers, from data/source_data_fig4 or a rerun (--evaluations, --friction)."""
import argparse
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
from src.evaluation.fig4 import DATA, STEP_US, load_groups, metric_mean, cooling_curve
from src.evaluation.friction import DATA as FRICTION_DATA, GRID, kernel_average, load_crossings, resample, turnover
from scripts.mpl_aps_style import TEXT_WIDTH_IN, TICK_SIZE, add_panel_label, apply_paper_style, check_lettering

FAMILIES = [("mlp", "Small MLP", "#0072B2"), ("mlp_large", "Large MLP", "#332288"), ("affine", "Affine actor", "#56B4E9"),
            ("differentiator", "Differentiator", "#009E73"), ("kalman", "Kalman filter", "#CC79A7"),
            ("particle", "Particle filter", "#D55E00")]
NO_FEEDBACK = ("none", "No feedback", "#7f7f7f")
SHORT = {"mlp": "Small\nMLP", "mlp_large": "Large\nMLP", "affine": "Affine\nactor", "differentiator": "Differ-\nentiator",
         "kalman": "Kalman\nfilter", "particle": "Particle\nfilter"}
FIGURE_POINTS = [("nominal", "Medium NL: 25 MHz", 440), ("hot_delta12p5", "High NL: 12.5 MHz", 800)]   # prepared at µK
CURVE_SCENARIO = "hot_delta12p5"
METRICS = {"energy": "Energy at 546 µs,\nsurviving atoms (µK)", "retention": "Survival (%)"}
BREAKS = {"energy": (80, 260, [100, 150, 200, 250])}
STUB = 0.25
BANDS = ((0.14, 0.16), (0.28, 0.32))   # speed bands (m/s) of the friction averages
MASS, KB, H, TRAP_DEPTH_HZ = 2.21e-25, 1.380649e-23, 6.62607015e-34, 36e6   # as in src/rl_env/environment.py


def broken_axis(ax, metric):
    low, high, ticks = BREAKS[metric]
    stub = STUB * (high - low)
    forward = lambda y: np.where(y < low, np.asarray(y) * stub / low, stub + np.asarray(y) - low)
    inverse = lambda v: np.where(v < stub, np.asarray(v) * low / stub, np.asarray(v) - stub + low)
    ax.set_yscale("function", functions=(forward, inverse))
    ax.set_ylim(0, high)
    ax.set_yticks([0] + ticks)
    # white band across the bars and a double slash on the spine mark the break
    band = (0.3 * low, 0.7 * low)
    ax.axhspan(*band, color="white", zorder=3, lw=0)
    for y in band:
        ax.plot([0], [y], transform=ax.get_yaxis_transform(), marker=[(-1, -0.5), (1, 0.5)], ms=6,
                mew=0.8, color="k", clip_on=False, zorder=4)


def energy_panel(ax, data):
    """(a) energy of surviving atoms at 546 us: medium NL as hatched bars, high NL as solid bars."""
    width = 0.38
    for i, (family, _, colour) in enumerate(FAMILIES):
        for j, (scenario, *_rest) in enumerate(FIGURE_POINTS):
            mean, err = metric_mean(data[scenario][family], "energy")
            style = {"facecolor": colour} if j else {"facecolor": "white", "hatch": "////"}
            ax.bar(i + (j-0.5)*width, mean, width*0.86, yerr=err, edgecolor=colour, linewidth=0.9, zorder=2, **style,
                   error_kw={"elinewidth": 0.6, "capsize": 1.2, "capthick": 0.6, "zorder": 2})
    broken_axis(ax, "energy")
    ax.set_xticks(range(len(FAMILIES)), [SHORT[f] for f, _, _ in FAMILIES])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel(METRICS["energy"])
    ax.set_title("Prepared at 440 µK (25 MHz) and 800 µK (12.5 MHz)", fontsize=TICK_SIZE, pad=14)


def friction_panel(ax, crossings, temperatures):
    """(c) friction opposing the motion against speed at the trap center; dots mark each turnover."""
    for j, (scenario, *_rest) in enumerate(FIGURE_POINTS):
        for family, _, colour in FAMILIES:
            speed, friction, *_ = crossings[(scenario, family)]
            mean, sem = kernel_average(speed, friction)
            ax.plot(GRID, mean, color=colour, lw=1.1, ls=(0, (3.0, 1.6)) if j == 0 else "-")
            ax.fill_between(GRID, mean-sem, mean+sem, color=colour, alpha=0.18, lw=0)
            ax.plot(*turnover(speed, friction), "o", ms=4.2, mfc=colour, mec="white", mew=0.6, zorder=5)
    ax.axhline(0, color="0.6", lw=0.5, zorder=0)
    for *_rest, prepared in FIGURE_POINTS:   # speeds at the trap center for the preparation temperatures
        speed = np.sqrt(2*KB*prepared*1e-6/MASS)
        ax.axvline(speed, color="0.45", lw=0.7, ls=(0, (4, 2.5)), zorder=1)
        ax.text(speed, 0.03, f" {prepared} µK", transform=ax.get_xaxis_transform(), rotation=90, ha="right",
                va="bottom", fontsize=TICK_SIZE, color="0.35")
    escape = np.sqrt(2*H*TRAP_DEPTH_HZ/MASS)   # axial energy equal to the full trap depth
    ax.axvline(escape, color="0.15", lw=0.9, zorder=1)
    ax.text(escape, 0.99, "Trap depth ", transform=ax.get_xaxis_transform(), rotation=90, ha="right", va="top",
            fontsize=TICK_SIZE, color="0.15")
    ax.set(xlabel="Speed at trap center (m/s)", ylabel="Friction force per\nunit mass (m/s$^2$)",
           xlim=(0, 1.04*escape), yticks=[0, 100, 200, 300, 400])
    ax.set_title(f"Atoms prepared at {temperatures[0]}–{temperatures[-1]} µK", fontsize=TICK_SIZE)


def curve_panel(ax, data):
    """(d) mean axial energy of surviving atoms versus time at the most nonlinear point."""
    groups = data[CURVE_SCENARIO]
    for family, label, colour in FAMILIES + [NO_FEEDBACK]:
        t, mean, sem = cooling_curve(groups[family])
        ax.plot(t, mean, color=colour, lw=1.0, label=label)
        ax.fill_between(t, mean - sem, mean + sem, color=colour, alpha=0.2, lw=0)
    point = next(p for p in FIGURE_POINTS if p[0] == CURVE_SCENARIO)
    ax.set_title(f"{point[1]}, {point[2]} µK", fontsize=TICK_SIZE)
    ax.axvline(20 * STEP_US / 1e3, color="0.5", lw=0.6, ls=":")
    ax.set_xlabel("Time after feedback starts (ms)")
    ax.set_ylabel("Axial energy (µK)")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    # colours follow the controller labels of (a) and (b); only the no-feedback curve is labelled here
    t_none, mean_none, _ = cooling_curve(groups["none"])
    k = np.searchsorted(t_none, 1.6)
    ax.text(t_none[k], mean_none[k] + 18, "No feedback", color=NO_FEEDBACK[2], fontsize=TICK_SIZE,
            ha="center", va="bottom")


def operations_panel(ax):
    """(b) estimated operations per control update."""
    operations = json.loads((DATA / "operations.json").read_text())
    rows = sorted((operations["controllers"][key]["ops"], label, colour) for key, label, colour in FAMILIES)
    y = np.arange(len(rows))
    ax.barh(y, [r[0] for r in rows], color=[r[2] for r in rows], height=0.6)
    for yi, (ops, _, _) in zip(y, rows):
        exponent = int(np.floor(np.log10(ops)))
        text = f"{ops:,}" if ops < 1e5 else f"{ops / 10**exponent:.0f}×10$^{{{exponent}}}$"
        ax.text(ops * 1.6, yi, text, va="center", fontsize=TICK_SIZE)
    ax.set_xscale("log")
    ax.set_xlim(1, 3e9)
    ax.set_yticks(y, [r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("Estimated operations per control update")


def friction_numbers(crossings, draws=200, seed=20261108):
    """Turnover speed, peak friction and band averages per controller, with bootstrap standard errors.

    Each draw resamples the training or filter seeds and then the episodes of each, as metric_mean does.
    """
    rng = np.random.default_rng(seed)
    numbers = {}
    for scenario, *_rest in FIGURE_POINTS:
        for family, _, _ in FAMILIES:
            speed, friction, policy, episode = crossings[(scenario, family)]
            def summary(rows):
                bands = [friction[rows][(speed[rows] >= low) & (speed[rows] < high)].mean() for low, high in BANDS]
                return [*turnover(speed[rows], friction[rows]), *bands]
            value = summary(np.arange(len(speed)))
            se = np.nanstd([summary(resample(policy, episode, rng)) for _ in range(draws)], axis=0)
            names = ["turnover_speed", "peak_friction", *(f"friction_{low}-{high}" for low, high in BANDS)]
            numbers.setdefault(scenario, {})[family] = {name: {"mean": v, "bootstrap_se": e}
                                                        for name, v, e in zip(names, value, se)}
    return numbers


def render(data, crossings, temperatures, output):
    fig = plt.figure(figsize=(TEXT_WIDTH_IN, 4.9), layout="constrained")
    grid = GridSpec(2, 2, figure=fig, height_ratios=[1.0, 1.15], width_ratios=[1.25, 1.0])
    axes = [fig.add_subplot(grid[i, j]) for i in range(2) for j in range(2)]
    energy_panel(axes[0], data)
    operations_panel(axes[1])
    friction_panel(axes[2], crossings, temperatures)
    curve_panel(axes[3], data)
    for ax, label in zip(axes, "abcd"):
        add_panel_label(ax, f"({label})")
    handles = [(Patch(facecolor="white", edgecolor="0.3", hatch="////"), Line2D([], [], color="0.3", lw=1.2, ls=(0, (3.0, 1.6)))),
               (Patch(facecolor="0.3", edgecolor="0.3"), Line2D([], [], color="0.3", lw=1.2))]
    fig.legend(handles, [p[1] for p in FIGURE_POINTS], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.8)},
               loc="outside upper center", ncols=2, frameon=False, handlelength=3.2, columnspacing=2.5)
    fig.canvas.draw()
    check_lettering(fig)
    fig.savefig(output.with_suffix(".pdf"))
    fig.savefig(output.with_suffix(".png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=Path, help="Directory of a complete rerun (scripts/evaluate_fig4.py)")
    parser.add_argument("--friction", type=Path, default=FRICTION_DATA, help="Crossings of scripts/evaluate_friction.py")
    parser.add_argument("--output", type=Path, default=ROOT/"outputs/Fig4", help="Output stem")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data, (crossings, temperatures) = load_groups(args.evaluations), load_crossings(args.friction)
    apply_paper_style()
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    render(data, crossings, temperatures, args.output)
    metrics = {s: {f: {m: dict(zip(("mean", "bootstrap_se"), metric_mean(g, m)))
                     for m in METRICS} for f, g in data[s].items()} for s, *_ in FIGURE_POINTS}
    for s, families in friction_numbers(crossings).items():
        for f, numbers in families.items():
            metrics[s][f].update(numbers)
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2)+"\n")
    print(f"Saved {args.output}.pdf, .png and .json")
