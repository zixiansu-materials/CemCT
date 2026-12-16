"""Estimate directional tortuosity from independent random walks."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from numba import njit
from cemct.connectivity import analyse_connectivity
from concurrent.futures import ThreadPoolExecutor


@njit(nogil=True)
def advance(mask, pos, sign, disp, initial, moves, offset, stride, msd):
    for j in range(len(moves)):
        t = offset + j
        save = t % stride == 0
        for w in range(len(pos)):
            move = moves[j, w]
            axis = move // 2
            step = 2 * (move % 2) - 1
            v = pos[w, axis] + step
            if v < 0 or v >= mask.shape[axis]:
                disp[w, axis] += step * sign[w, axis]
                sign[w, axis] *= -1
            else:
                pos[w, axis] = v
                if mask[pos[w, 0], pos[w, 1], pos[w, 2]]:
                    disp[w, axis] += step * sign[w, axis]
                else:
                    pos[w, axis] -= step
            if t == 0:
                for a in range(3):
                    initial[w, a] = disp[w, a]
            if save:
                for a in range(3):
                    delta = disp[w, a] - initial[w, a]
                    msd[t // stride, a] += delta * delta


def walk(mask, seed, steps, nw, stride):
    rng = np.random.RandomState(seed)
    coords = np.argwhere(mask)
    pos = coords[rng.choice(len(coords), nw, replace=False)].copy()
    disp = np.zeros_like(pos)
    initial = disp.copy()
    sign = np.ones_like(pos)
    msd = np.zeros((steps // stride, 3), np.int64)
    for start in range(0, steps, 64):
        n = min(64, steps - start)
        moves = np.empty((n, nw), dtype=np.uint8)
        for j in range(n):
            moves[j] = 2 * rng.randint(0, 3, nw) + rng.randint(0, 2, nw)
        advance(mask, pos, sign, disp, initial, moves, start, stride, msd)
    return msd / nw


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("labels", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
if (
    hashlib.sha256(args.labels.read_bytes()).hexdigest()
    != "82f6be5dc593fa0476784d327d7f2f63fc65bac639f0f157b129cd5a18ad2358"
):
    raise ValueError("Expected archived three-phase labels")
out = args.out
out.mkdir(parents=True, exist_ok=True)
config_path = Path(__file__).resolve().parents[1] / "experimental_parameters.json"
config = json.loads(config_path.read_text(encoding="utf-8"))
params = config["random_walk"]
steps = params["number_of_steps"]
stride = params["stride"]
seeds = params["seeds"]
if stride <= 0 or steps <= stride or steps % stride:
    raise ValueError("Use a positive stride that divides the walk into at least two intervals.")
if len(set(seeds)) != len(seeds) or len(seeds) < 2:
    raise ValueError("At least two distinct seeds are required for the sample SD.")
mask = analyse_connectivity(
    tifffile.imread(args.labels), phase_label=config["phase_label"]
)["masks"]["through_connected_any_direction"]
time = np.arange(0, steps, stride, dtype=float)


def calculate(seed):
    # Scale the axial MSD by three and convert array order ZYX to XYZ.
    return 3 * walk(mask, seed, steps, params["number_of_walkers"], stride)[:, ::-1]


with ThreadPoolExecutor(3) as pool:
    curves = list(pool.map(calculate, seeds))
stats = pd.DataFrame(
    [(time @ time) / (time @ curve) for curve in curves],
    columns=list("XYZ"),
    index=seeds,
)
stats.to_csv(out / "fig5b_by_seed.csv", index_label="seed")
d = pd.DataFrame(np.mean(curves, axis=0), columns=list("XYZ"))
d["total"] = d.mean(axis=1)
d.insert(0, "step", time.astype(int))
d.to_csv(out / "fig5b_msd.csv", index=False)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

colors = ["#2166AC", "#D55E00", "#54A24B"]
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.linewidth": 0.65,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "pdf.fonttype": 42,
    }
)
fig = plt.figure(
    figsize=(510.23622 / 72, (511.36453 - 347.88694) / 72), facecolor="white"
)
fig.text(
    0.018, 0.927, "(b) Random-walk transport", ha="left", fontsize=10, weight="bold"
)
a = fig.add_axes([0.098, 0.235, 0.389, 0.565])
b = fig.add_axes([0.602, 0.235, 0.378, 0.565])
for key, color, label in zip(
    ["total", "X", "Y", "Z"], ["#222222"] + colors, ["Total", "X", "Y", "Z"]
):
    a.plot(d.step / 1e6, d[key] / 1e5, color=color, label=label, lw=1.05)
a.set(
    xlabel="Random-walk step (millions)",
    ylabel="Scaled MSD ($10^5$ voxel$^2$)",
    xlim=(0, 1.28),
    ylim=(0, 1.5),
    xticks=[0, 0.4, 0.8, 1.2],
    yticks=[0, 0.5, 1, 1.5],
)
a.legend(
    ncol=4,
    loc="lower left",
    bbox_to_anchor=(0, 1.005),
    borderaxespad=0,
    frameon=False,
    handlelength=1.6,
    columnspacing=0.9,
    fontsize=7,
)
bars = b.bar(
    list("XYZ"),
    stats.mean(),
    yerr=stats.std(),
    color=colors,
    width=0.62,
    error_kw={"capsize": 3, "elinewidth": 0.8, "capthick": 0.8},
)
b.set(ylabel="Random-walk tortuosity (\u2212)", ylim=(0, 14), yticks=[0, 4, 8, 12])
for bar, m, s in zip(bars, stats.mean(), stats.std()):
    b.text(
        bar.get_x() + bar.get_width() / 2,
        m + s + 0.32,
        f"{m:.1f}",
        ha="center",
        fontsize=7.5,
    )
for ax in (a, b):
    ax.set_axisbelow(True)
    ax.grid(axis="y", lw=0.45, color="#dddddd")
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
fig.savefig(out / "Fig5b.pdf")
fig.savefig(out / "Fig5b.png", dpi=600)
