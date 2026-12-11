"""Rebuild Fig. 6 from CT stacks (Z,Y,X) and the fixed-threshold R5.3 results.
Run after sensitivity.py using its directional_results.csv and the same TIFF inputs.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap


p = argparse.ArgumentParser(description=__doc__)
for name in ("csv", "out"):
    p.add_argument("--" + name, type=Path, required=True)
args = p.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
from revision_inputs import DATA, load_masks
low, pore, high = load_masks()
prob = tifffile.imread(DATA / "pore_probability.tif")
data = pd.read_csv(args.csv)
z = 100
blue = "#2166ac"
orange = "#bd611c"
phase = ["#e5aa42", "#69a9c5", "#202020"]
binary = ListedColormap(["white", blue])
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titleweight": "bold",
        "axes.titlesize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.linewidth": 0.65,
    }
)


def title(ax, s):
    ax.set_title(s, loc="left", pad=5)


def show(ax, img, cmap, lo, hi):
    ax.imshow(img, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def scale(ax, um, n, color):
    from matplotlib.patches import Rectangle

    # Fixed physical length in image coordinates; opaque backing preserves contrast.
    x, y = 2.2, n - 3.0
    length = um / 0.7
    ax.add_patch(
        Rectangle(
            (x - 1.5, y - 10.6),
            23.5,
            12.0,
            facecolor="#15191c",
            edgecolor="none",
            zorder=4,
        )
    )
    ax.plot(
        [x + 3, x + 3 + length],
        [y - 0.8, y - 0.8],
        color=color,
        lw=2.8,
        solid_capstyle="butt",
        zorder=5,
    )
    ax.text(
        x + 3 + length / 2,
        y - 2.5,
        f"{um} µm",
        color=color,
        fontsize=9.5,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=5,
    )


def save(fig, n):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(
            args.out / f"Fig{n}_aligned_panels.{ext}", dpi=600, facecolor="white"
        )
    plt.close(fig)


# Same central 60 x 60 voxel crop for all four views, selected for visible threshold differences.
# Choose an illustrative ROI in the central section: among 60-pixel windows
# with 15–25% archived pores, maximise disagreement of the outer masks.
windows = [
    (y, x)
    for y in range(0, 141, 10)
    for x in range(0, 141, 10)
    if 0.15 <= pore[z, y : y + 60, x : x + 60].mean() <= 0.25
]


def uncertain_count(pos):
    y, x = pos
    region = np.s_[z, y : y + 60, x : x + 60]
    return np.count_nonzero(low[region] & ~high[region])


y, x = max(windows, key=uncertain_count)
roi = np.s_[z, y : y + 60, x : x + 60]
print("ROI zero-based Z,Y,X:", z, y, x)
fig = plt.figure(figsize=(8.45, 5.5))
top = fig.add_gridspec(
    1, 4, left=0.07, right=0.965, bottom=0.576, top=0.829, wspace=0.12
)
fig.text(
    0.046,
    0.956,
    "(a)  Pore assignment in the same CT region",
    fontsize=11,
    weight="bold",
)
fig.text(
    0.046,
    0.916,
    "Standard normal cumulative probabilities at −1 and +1 SD give cutoffs of 0.16 and 0.84.",
    fontsize=8.4,
)
for j, (img, name) in enumerate(
    [
        (prob[roi], "Weka pore\nprobability"),
        (low[roi], "Lower threshold\nP(pore) ≥ 0.16"),
        (pore[roi], "Original labels\n0.50 reference"),
        (high[roi], "Higher threshold\nP(pore) ≥ 0.84"),
    ]
):
    a = fig.add_subplot(top[0, j])
    show(a, img, "viridis" if j == 0 else binary, 0, 1)
    a.set_title(name, fontsize=8.2)
    if j == 0:
        scale(a, 10, 60, "white")
        cax = a.inset_axes([0.06, -0.15, 0.88, 0.05])
        fig.colorbar(a.images[0], cax=cax, orientation="horizontal", ticks=[0, 0.5, 1])
        cax.tick_params(labelsize=7, pad=1)
fig.text(0.046, 0.46, "(b)  Full-volume sensitivity", fontsize=10, weight="bold")
fig.text(0.508, 0.46, "(c)  Subvolume permeability", fontsize=10, weight="bold")
a = fig.add_axes([0.128, 0.143, 0.317, 0.281])
full = data[~data.case.str.startswith("octant")].set_index(["case", "axis"])
metrics = [
    ("connected_share", "X", "Spanning pore\nfraction"),
    *[("diffusion_tortuosity", ax, "τ  " + ax) for ax in "XYZ"],
    *[("k_m2", ax, "k  " + ax) for ax in "XYZ"],
]
for name, colour, symbol in [("full_low", blue, "o"), ("full_high", orange, "D")]:
    vals = [
        100 * (full.loc[(name, i), col] / full.loc[("full_original", i), col] - 1)
        for col, i, _ in metrics
    ]
    a.scatter(
        vals,
        np.arange(len(vals)),
        c=colour,
        marker=symbol,
        s=20,
        label="Lower (0.16)" if name == "full_low" else "Higher (0.84)",
        zorder=3,
    )
a.set_yticks(range(7), [m[2] for m in metrics])
a.invert_yaxis()
a.axvline(0, color=".4", lw=0.8)

a.get_yticklabels()[0].set_fontsize(7.4)
a.set_xlim(-18, 18)
a.set_xticks([-15, 0, 15])
a.set_xlabel("Change from original labels (%)")
a.legend(
    loc="lower center",
    bbox_to_anchor=(0.5, -0.48),
    ncol=2,
    frameon=False,
    fontsize=7.5,
    columnspacing=1.0,
    handletextpad=0.25,
)
a.grid(axis="x", alpha=0.18)
a = fig.add_axes([0.563, 0.143, 0.258, 0.281])
sub = data[data.case.str.startswith("octant") & data.axis.eq("Z")].sort_values("case")
assert len(sub) == 8
xx = np.arange(1, 9)
values = sub.k_m2.to_numpy() * 1e15
reference = full.loc[("full_original", "Z"), "k_m2"] * 1e15
a.axhline(reference, color="#535a60", ls=(0, (3, 2)), lw=0.8, zorder=1)
palette = [
    "#417EB0",
    "#D17943",
    "#367F75",
    "#AA638D",
    "#D6AC4F",
    "#6F72A7",
    "#75A65F",
    "#5DA2BA",
]
a.scatter(xx, values, c=palette, s=30, edgecolors="#333c44", linewidths=0.35, zorder=3)
for i, value in zip(xx, values):
    a.annotate(
        f"{value:.1f}",
        (i, value),
        xytext=(0, -5 if i in (4, 8) else 5),
        textcoords="offset points",
        ha="center",
        va="top" if i in (4, 8) else "bottom",
        fontsize=7.2,
    )
a.set(
    xlim=(0.45, 8.55),
    ylim=(0, 13),
    xticks=xx,
    yticks=[0, 3, 6, 9, 12],
    xlabel="Subvolume",
    ylabel="Z permeability (10⁻¹⁵ m²)",
)
a.grid(axis="y", color="#dce1e4", lw=0.45)
a.set_axisbelow(True)
from matplotlib.lines import Line2D

a.legend(
    [Line2D([], [], color="#535a60", lw=1, ls="--")],
    [f"Full volume: {reference:.1f} × 10⁻¹⁵ m²"],
    loc="lower center",
    bbox_to_anchor=(0.5, -0.48),
    frameon=False,
    fontsize=7.5,
)
# Single cube. A cutaway in the front-left lower cell exposes its rear neighbour.
from matplotlib.patches import Polygon
from matplotlib.colors import to_rgb

key = fig.add_axes([0.832, 0.202, 0.146, 0.187])
fig.text(0.907, 0.189, "Subvolume ID", ha="center", fontsize=7.4)
key.set(xlim=(-0.62, 3.38), ylim=(-0.58, 3.35), aspect="equal")
key.axis("off")


def project(x, y, z):
    return np.array([x + 0.60 * y, z + 0.58 * y - 0.18 * x])


def face(points, number, shade):
    xy = [project(*p) for p in points]
    rgb = np.array(to_rgb(palette[number - 1]))
    color = rgb * shade if shade <= 1 else rgb + (1 - rgb) * (shade - 1)
    key.add_patch(
        Polygon(
            xy,
            closed=True,
            facecolor=color,
            edgecolor="white",
            lw=0.75,
            joinstyle="round",
        )
    )


def label(pos, n):
    u, v = project(*pos)
    key.text(
        u,
        v,
        str(n),
        fontsize=6.7,
        weight="bold",
        ha="center",
        va="center",
        color="#172b32" if n in (5, 7, 8) else "white",
    )


for x in range(2):
    for y in range(2):
        n = 5 + x + 2 * y
        face([(x, y, 2), (x + 1, y, 2), (x + 1, y + 1, 2), (x, y + 1, 2)], n, 1.20)
for y in range(2):
    for z in range(2):
        face(
            [(2, y, z), (2, y + 1, z), (2, y + 1, z + 1), (2, y, z + 1)],
            2 + 2 * y + 4 * z,
            0.88,
        )
for x in range(2):
    for z in range(2):
        n = 1 + x + 4 * z
        face([(x, 0, z), (x + 1, 0, z), (x + 1, 0, z + 1), (x, 0, z + 1)], n, 1.0)
# Reveal the back surface through a small rectangular window; clip the
# coloured patch to the projection of cell 3 on the y=1 plane.
face([(0.01, 1, -0.00), (0.35, 1, 0), (0.35, 1, 0.37), (0.01, 1, 0.37)], 3, 1.0)
for pos, n in [
    ((0.25, 0, 0.31), 1),
    ((1.51, 0, 0.46), 2),
    ((2, 1.53, 0.49), 4),
    ((0.5, 0, 1.48), 5),
    ((1.5, 0, 1.48), 6),
    ((0.5, 1.54, 2), 7),
    ((1.5, 1.54, 2), 8),
]:
    label(pos, n)
key.annotate(
    "3",
    xy=project(0.18, 1, 0.18),
    xytext=(-0.43, 0.68),
    ha="center",
    va="center",
    fontsize=7.7,
    fontweight="bold",
    color="white",
    bbox=dict(boxstyle="circle,pad=.15", fc=palette[2], ec="white", lw=0.6),
    arrowprops=dict(arrowstyle="-", color="#254f49", lw=0.8, shrinkA=0.5, shrinkB=0),
)
save(fig, 6)
