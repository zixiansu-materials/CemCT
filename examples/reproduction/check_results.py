"""Check all plotted directional results, the three seeds and rounded reference values."""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("out", type=Path)
out = p.parse_args().out
reference = Path(__file__).resolve().parent
index = ["case", "axis"]
obs = pd.read_csv(out / "directional_results.csv").set_index(index).sort_index()
ref = pd.read_csv(reference / "reference_directional.csv").set_index(index).sort_index()
pd.testing.assert_index_equal(obs.index, ref.index)
assert len(obs) == 33
for key in ("n_total", "n_pore", "n_spanning"):
    np.testing.assert_array_equal(obs[key], ref[key])
for key in ("diffusion_tortuosity", "k_m2"):
    np.testing.assert_allclose(obs[key], ref[key], rtol=0.001, atol=0)
walk = pd.read_csv(out / "fig5b_by_seed.csv").set_index("seed")
expected = pd.read_csv(reference / "reference_walk.csv").set_index("seed")
pd.testing.assert_index_equal(walk.index, expected.index)
np.testing.assert_allclose(walk, expected, rtol=1e-10, atol=0)
np.testing.assert_array_equal(walk.mean().round(1), [10.0, 11.6, 9.5])
np.testing.assert_allclose(walk.std(ddof=1), expected.std(ddof=1), rtol=1e-9, atol=0)
table = pd.read_csv(out / "table4.csv")
expected_table = [
    [0.16, 17.9, 95.6, "9.8 / 11.0 / 9.2", "5.8 / 5.1 / 5.4"],
    [0.50, 17.5, 95.5, "10.4 / 11.7 / 9.8", "5.1 / 4.7 / 5.0"],
    [0.84, 17.2, 94.3, "11.5 / 13.1 / 10.8", "4.5 / 4.0 / 4.4"],
]
assert table.values.tolist() == expected_table, table
octants = obs[obs.index.get_level_values("case").str.startswith("octant_")]
z_permeability = octants.xs("Z", level="axis")["k_m2"] * 1e15
reference_z = ref.xs("Z", level="axis").loc[z_permeability.index, "k_m2"] * 1e15
np.testing.assert_array_equal(z_permeability.round(1), reference_z.round(1))
for values, limits in [
    (100 * octants["porosity"], [15.9, 19.2]),
    (100 * octants["connected_share"], [90.3, 95.7]),
    (octants["diffusion_tortuosity"], [5.6, 19.4]),
    (octants["k_m2"] * 1e15, [1.6, 11.0]),
]:
    np.testing.assert_array_equal(values.agg(["min", "max"]).round(1), limits)
base = obs.loc["full_original"]
for col, expected_change in [
    ("connected_share", 1.3),
    ("diffusion_tortuosity", 11.5),
    ("k_m2", 14.6),
]:
    maximum = max(
        (100 * (obs.loc[case, col] / base[col] - 1)).abs().max()
        for case in ("full_low", "full_high")
    )
    assert round(maximum, 1) == expected_change, (col, maximum)
# Verify every plotted sample independently of CSV float formatting.
from hashlib import sha256

curves = pd.read_csv(out / "fig5b_msd.csv")
np.testing.assert_array_equal(curves.step, np.arange(0, 1_280_000, 10))
np.testing.assert_allclose(curves.total, curves[list("XYZ")].mean(axis=1))
integer_sums = np.rint(curves[list("XYZ")].to_numpy() * 20_000).astype("<i8")
assert (
    sha256(integer_sums.tobytes()).hexdigest()
    == "fc5f4dea15bc1d9397ad32a58a8670758c96851eb5370c5aa794f57dd23f6bde"
)
print(
    "All 33 axis-volume pairs, Table 4, Fig. 6 maximum changes and Fig. 5b fits agree."
)
