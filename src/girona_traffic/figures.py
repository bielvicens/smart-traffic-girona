"""Figures of the report: static PNGs and one short animation."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ElementTree
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from girona_traffic.analysis import seeds_of, waiting_cube
from girona_traffic.controllers import Controller
from girona_traffic.env import TrafficEnv
from girona_traffic.matrix import MATRIX
from girona_traffic.programs import read_junctions
from girona_traffic.routes import DEVELOPMENT_SEEDS
from girona_traffic.scenarios import NETWORK_FILE, TEST_SCENARIOS, Scenario
from girona_traffic.statistics import hierarchical_bootstrap
from girona_traffic.training import VALIDATION_SEEDS, run_paths

# categorical slots validated all-pairs; the fourth series is context and stays grey
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9a9a9a"
CONTROLLERS = {  # colour follows the controller in every figure
    "dqn": ("DQN", BLUE),
    "max_pressure": ("Max-pressure", ORANGE),
    "actuated": ("Actuated", AQUA),
    "fixed": ("Fixed time", GREY),
}
VARIANT_NAMES = {
    "dqn": "DQN",
    "dqn_pressure": "DQN, pressure reward",
    "dqn_normal": "DQN, normal demand only",
    "dqn_aggregated": "DQN, junction totals",
    "ppo": "Central PPO",
}
STYLE = {
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID,
    "axes.titlesize": 9,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
}
# the demo is drawn from a development seed, chosen before seeing any result
DEMO_SEED = DEVELOPMENT_SEEDS[-1]


def _save(figure, out: Path) -> None:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out)
    plt.close(figure)


def _network() -> tuple[list[np.ndarray], dict[str, np.ndarray]]:
    """Lane polylines and junction positions."""
    root = ElementTree.parse(NETWORK_FILE).getroot()

    def points(shape: str) -> np.ndarray:
        return np.array([[float(v) for v in p.split(",")[:2]] for p in shape.split()])

    lanes = [
        points(lane.get("shape"))
        for edge in root.findall("edge")
        if edge.get("function") != "internal"
        for lane in edge.findall("lane")
    ]
    positions = {
        node.get("id"): np.array([float(node.get("x")), float(node.get("y"))])
        for node in root.findall("junction")
        if node.get("x")
    }
    return lanes, positions


def _signal_positions() -> dict[str, np.ndarray]:
    """Where each controlled traffic light stands: the mean end of the lanes it stops."""
    root = ElementTree.parse(NETWORK_FILE).getroot()
    ends = {
        lane.get("id"): [float(v) for v in lane.get("shape").split()[-1].split(",")[:2]]
        for edge in root.findall("edge")
        for lane in edge.findall("lane")
    }
    return {
        junction.tls_id: np.mean([ends[link.incoming] for link in junction.links], axis=0)
        for junction in read_junctions()
    }


def network_map(out: Path) -> dict[str, int]:
    """The area with the controlled junctions numbered; returns their numbers."""
    lanes, _ = _network()
    positions = _signal_positions()
    # numbered from north to south, then from west to east
    order = sorted(positions, key=lambda tls: (-positions[tls][1], positions[tls][0]))
    labels = {tls: number for number, tls in enumerate(order, start=1)}
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(6.5, 6.5))
        axes.add_collection(LineCollection(lanes, colors=GREY, linewidths=0.7))
        for tls, number in labels.items():
            x, y = positions[tls]
            axes.scatter(x, y, s=190, color=BLUE, edgecolors="white", linewidths=1.5, zorder=3)
            axes.text(x, y, str(number), color="white", ha="center", va="center", zorder=4)
        axes.autoscale()
        axes.set_aspect("equal")
        axes.set_axis_off()
        axes.set_title("The ten controlled junctions (Girona, Gran Via / Eixample)", loc="left")
        _save(figure, out)
    return labels


def training_curves(control_dir: Path, tuning_csv: Path, control_json: Path, out: Path) -> dict:
    """Validation waiting time of every seed, one panel per variant, against the baselines."""
    curves: dict[str, list[pd.DataFrame]] = {}
    for run in MATRIX:
        curve = run_paths(run.variant, run.seed, control_dir)[0]
        if curve.exists():
            frame = pd.read_csv(curve).dropna(subset=["eval_waiting_time"])
            curves.setdefault(run.variant, []).append(frame)
    tuning = pd.read_csv(tuning_csv)
    winners = json.loads(Path(control_json).read_text(encoding="utf-8"))["baselines"]
    # the same routes as the validation of the curves
    references = {
        family: float(
            tuning[
                (tuning.family == family)
                & (tuning.config == best["config"])
                & tuning.seed.isin(VALIDATION_SEEDS)
            ].waiting_time.mean()
        )
        for family, best in winners.items()
    }
    if not curves:
        raise RuntimeError(f"No learning curves in {control_dir}.")
    with plt.rc_context(STYLE):
        columns = min(3, len(curves))
        rows = -(-len(curves) // columns)
        figure, grid = plt.subplots(
            rows, columns, figsize=(3.2 * columns + 0.6, 2.8 * rows), sharey=True, squeeze=False,
            layout="constrained",
        )
        panels = grid.ravel()
        for axes in panels[len(curves) :]:
            axes.set_axis_off()
        for axes, (variant, seeds) in zip(panels, curves.items(), strict=False):
            for frame in seeds:
                axes.plot(frame.episode, frame.eval_waiting_time, color=BLUE, lw=1.4, alpha=0.7,
                          marker="o", ms=3)
            for family, waiting in references.items():
                axes.axhline(waiting, color=CONTROLLERS[family][1], lw=1.2, zorder=1)
            plural = "" if len(seeds) == 1 else "s"
            title = f"{VARIANT_NAMES[variant]} ({len(seeds)} seed{plural})"
            axes.set_title(title, loc="left")
            axes.xaxis.set_major_locator(MaxNLocator(integer=True))
            axes.set_xlabel("Training episode")
            axes.set_yscale("log")
            axes.grid(axis="y")
        figure.supylabel("Waiting time on validation routes (s, log)", color=MUTED, fontsize=9)
        handles = [Line2D([], [], color=BLUE, marker="o", ms=3, label="Training seed")]
        handles += [
            Line2D([], [], color=CONTROLLERS[family][1], label=f"{CONTROLLERS[family][0]} (tuned)")
            for family in references
        ]
        figure.legend(handles=handles, loc="outside upper center", ncols=len(handles))
        _save(figure, out)
    seeds = {variant: len(frames) for variant, frames in curves.items()}
    return {"seeds": seeds, "baselines": references}


def scenario_waiting(table: pd.DataFrame, out: Path) -> None:
    """Waiting time per scenario of the DQN and the tuned baselines, with 95 % intervals."""
    seeds = seeds_of(table, "dqn")
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(7.5, 3.6))
        offsets = np.linspace(-0.27, 0.27, len(CONTROLLERS))
        for offset, (controller, (name, colour)) in zip(offsets, CONTROLLERS.items(), strict=True):
            waiting = waiting_cube(table, controller, seeds)
            values = np.array(
                [hierarchical_bootstrap(waiting[..., s]) for s in range(len(TEST_SCENARIOS))]
            )
            mean, low, high = values.T
            x = np.arange(len(TEST_SCENARIOS)) + offset
            axes.errorbar(x, mean, yerr=[mean - low, high - mean], fmt="o", ms=5, lw=1.5,
                          color=colour, label=name)
        axes.set_xticks(range(len(TEST_SCENARIOS)), TEST_SCENARIOS)
        axes.set_ylabel("Mean waiting time (s, log scale)")
        axes.set_yscale("log")
        axes.yaxis.set_major_formatter("{x:g}")
        axes.grid(axis="y")
        axes.legend(loc="lower left", bbox_to_anchor=(0, 1), ncols=len(CONTROLLERS))
        _save(figure, out)


def paired_difference(table: pd.DataFrame, primary: str, out: Path) -> None:
    """DQN minus the primary baseline on every demand seed."""
    seeds = seeds_of(table, "dqn")
    dqn = waiting_cube(table, "dqn", seeds).mean(axis=0)
    difference = dqn - waiting_cube(table, primary, seeds)[0]
    generator = np.random.default_rng(0)  # horizontal jitter only
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(7, 3.4))
        for index in range(len(TEST_SCENARIOS)):
            x = index + generator.uniform(-0.18, 0.18, len(seeds))
            axes.scatter(x, difference[:, index], s=14, color=BLUE, alpha=0.6, linewidths=0)
            mean = difference[:, index].mean()
            axes.hlines(mean, index - 0.3, index + 0.3, color=INK, lw=2)
        axes.axhline(0, color=MUTED, lw=1)
        axes.set_xticks(range(len(TEST_SCENARIOS)), TEST_SCENARIOS)
        axes.set_ylabel("Waiting time difference (s)")
        axes.set_title(
            f"DQN minus {CONTROLLERS[primary][0].lower()}: one point per demand seed, "
            "bar = mean; below zero the DQN waits less",
            loc="left",
        )
        axes.grid(axis="y")
        _save(figure, out)


def ablation_chart(frame: pd.DataFrame, out: Path) -> None:
    """Change of waiting time of each variant against the DQN, from the ablation table."""
    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(figsize=(6.5, 0.55 * len(frame) + 1.2))
        y = np.arange(len(frame))[::-1]
        error = [frame.change_percent - frame.low, frame.high - frame.change_percent]
        axes.errorbar(frame.change_percent, y, xerr=np.abs(error), fmt="o", ms=6, lw=1.5,
                      color=BLUE)
        for row, position in zip(frame.itertuples(), y, strict=True):
            axes.annotate(f"{row.change_percent:+.1f} %", (row.change_percent, position),
                          textcoords="offset points", xytext=(0, 7), ha="center")
        axes.axvline(0, color=MUTED, lw=1)
        axes.set_yticks(y, [VARIANT_NAMES[variant] for variant in frame.variant])
        axes.set_ylim(-0.6, len(frame) - 0.4)
        axes.set_xlabel("Change of waiting time against the DQN (%), with 95 % interval")
        axes.grid(axis="x")
        _save(figure, out)


CONFIRMATION_NAMES = {
    "dqn": "DQN of the test",
    "dqn_max_red": "DQN of the test, max red",
    "dqn_occfix": "DQN, occupancy fix",
    "dqn_occfix_max_red": "DQN, occupancy fix + max red",
    "max_pressure": "Max-pressure",
    "actuated": "Actuated",
    "fixed": "Fixed time",
}


def confirmation_chart(
    planned: pd.DataFrame, per_scenario: pd.DataFrame, collapses: pd.DataFrame, out: Path
) -> dict:
    """The confirmed controller against max-pressure, next to the gridlocks it still has."""
    primary = planned[planned.role == "primary"].iloc[0]
    rows = per_scenario[per_scenario.reference == primary.reference].set_index("scenario")
    rows = rows.loc[list(TEST_SCENARIOS)]
    labels = [*TEST_SCENARIOS, "all seven"]
    change = np.array([*rows.change_percent, primary.estimate])
    low = np.array([*rows.low, primary.low])
    high = np.array([*rows.high, primary.high])

    surge = collapses[collapses.scenario == "surge"].set_index("controller")
    surge = surge.loc[list(CONFIRMATION_NAMES)]

    with plt.rc_context(STYLE):
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(10, 3.8), layout="constrained", width_ratios=(1.15, 1)
        )
        y = np.arange(len(labels))[::-1]
        colours = [BLUE] * len(TEST_SCENARIOS) + [INK]
        for value, below, above, position, colour in zip(
            change, low, high, y, colours, strict=True
        ):
            left.errorbar(value, position, xerr=[[value - below], [above - value]], fmt="o",
                          ms=5, lw=1.5, color=colour)
        left.axvline(0, color=MUTED, lw=1)
        left.axhline(0.5, color=GRID, lw=1)
        left.set_yticks(y, labels)
        left.set_xlabel("Change of waiting time (%), geometric mean, 95 % interval")
        left.set_title("Confirmed DQN against max-pressure (below 0: less waiting)", loc="left")
        left.grid(axis="x")

        y = np.arange(len(surge))[::-1]
        share = 100 / surge.episodes
        junction = surge.started_at_junction * share
        loop = surge.started_in_loop * share
        right.barh(y, junction, color=ORANGE, label="Started at a signalised junction")
        right.barh(y, loop, left=junction, color=GREY, label="Started in the unsignalised loop")
        for position, row in zip(y, surge.itertuples(), strict=True):
            total = (row.started_at_junction + row.started_in_loop) * 100 / row.episodes
            right.annotate(f"{row.collapsed}/{row.episodes}", (total, position),
                           textcoords="offset points", xytext=(4, 0), va="center")
        right.set_yticks(y, [CONFIRMATION_NAMES[name] for name in surge.index])
        right.set_xlim(0, max(5.0, float((junction + loop).max()) * 1.25))
        right.set_xlabel("Gridlocked episodes in surge (%)")
        right.set_title("Gridlocks under the highest demand", loc="left")
        right.legend(loc="lower right", fontsize=8)
        _save(figure, out)

    return {
        "change": {label: float(value) for label, value in zip(labels, change, strict=True)},
        "surge_collapses": {
            row.Index: (int(row.started_at_junction), int(row.started_in_loop), int(row.episodes))
            for row in surge.itertuples()
        },
    }


def record_fcd(
    scenario: Scenario,
    seed: int,
    path: Path,
    *,
    begin: int,
    seconds: int,
    controller: Controller | None = None,
    program: Path | None = None,
    env: TrafficEnv | None = None,
) -> None:
    """Simulate up to `begin + seconds` and keep the vehicle positions of that window."""
    env = env or TrafficEnv()
    try:
        state = env.reset(scenario, seed, program=program, fcd=(Path(path), begin))
        while env.time < begin + seconds:
            state, _, _ = env.step(None if controller is None else controller.act(state))
    finally:
        env.close()
    tree = ElementTree.parse(path)
    for step in tree.getroot().findall("timestep"):
        if float(step.get("time")) >= begin + seconds:
            tree.getroot().remove(step)
    tree.write(path)


def _read_frames(path: Path) -> list[tuple[np.ndarray, np.ndarray]]:
    """Positions and speeds of every second."""
    frames = []
    for step in ElementTree.parse(path).getroot().findall("timestep"):
        vehicles = step.findall("vehicle")
        positions = [[float(v.get("x")), float(v.get("y"))] for v in vehicles]
        speeds = [float(v.get("speed")) for v in vehicles]
        frames.append((np.array(positions).reshape(-1, 2), np.array(speeds)))
    return frames


def demo_gif(panels: list[tuple[str, Path]], out: Path) -> None:
    """Controllers side by side on the same demand, one frame per simulated second."""
    recordings = [_read_frames(path) for _, path in panels]
    lengths = {len(frames) for frames in recordings}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError(f"Panels need the same, non-zero number of frames, got {sorted(lengths)}.")
    lanes, _ = _network()
    signals = np.array(list(_signal_positions().values()))
    low, high = signals.min(axis=0) - 80, signals.max(axis=0) + 80
    halted_speed = 0.1  # SUMO counts slower vehicles as halted

    with plt.rc_context(STYLE):
        width = 4.5
        height = width * (high[1] - low[1]) / (high[0] - low[0]) + 0.8
        figure, axes = plt.subplots(1, len(panels), figsize=(width * len(panels), height), dpi=80)
        axes = np.atleast_1d(axes)
        dots, counts = [], []
        for axis, (title, _) in zip(axes, panels, strict=True):
            axis.add_collection(LineCollection(lanes, colors=GRID, linewidths=1))
            axis.set_xlim(low[0], high[0])
            axis.set_ylim(low[1], high[1])
            axis.set_aspect("equal")
            axis.set_axis_off()
            axis.set_title(title, loc="left")
            dots.append(axis.scatter([], [], s=24, linewidths=0))
            counts.append(axis.text(0, -0.02, "", transform=axis.transAxes, color=MUTED))
        legend = [
            Line2D([], [], color=colour, marker="o", ls="", label=label)
            for colour, label in ((ORANGE, "Halted"), (BLUE, "Moving"))
        ]
        figure.legend(handles=legend, loc="lower center", ncols=2)
        figure.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.09, wspace=0.04)

        def draw(index: int):
            for frames, dot, count in zip(recordings, dots, counts, strict=True):
                positions, speeds = frames[index]
                halted = speeds < halted_speed
                dot.set_offsets(positions if len(positions) else np.empty((0, 2)))
                dot.set_color(np.where(halted, ORANGE, BLUE))
                count.set_text(f"{int(halted.sum())} halted in the network")
            return dots + counts

        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        animation = FuncAnimation(figure, draw, frames=lengths.pop())
        animation.save(out, writer=PillowWriter(fps=8), dpi=80)
        plt.close(figure)

