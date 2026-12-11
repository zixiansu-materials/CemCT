"""R5.3: whole-volume threshold sensitivity and eight original-label octants."""

import argparse, hashlib, itertools, gc
from pathlib import Path
import numpy as np
import pandas as pd
import tifffile
from cemct.connectivity import analyse_connectivity
from cemct.diffusion import calculate_diffusion_tortuosity
from cemct.permeability import analyse_permeability
import openpnm as op

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
out = args.out
out.mkdir(exist_ok=True, parents=True)
from revision_inputs import load_masks
low, original, high = load_masks()
cases = [("full_original", original, 0.50), ("full_low", low, 0.16), ("full_high", high, 0.84)]
for z, y, x in itertools.product([0, 100], repeat=3):
    cases.append(
        (
            f"octant_z{z}_y{y}_x{x}",
            original[z : z + 100, y : y + 100, x : x + 100],
            None,
        )
    )

rows = []
for case, mask, threshold in cases:
    print(case, flush=True)
    labels = mask.astype(np.uint8)
    connectivity = analyse_connectivity(labels, phase_label=1)
    for axis in "XYZ":
        spanning = connectivity["masks"]["through_connected_" + axis]
        diffusion = calculate_diffusion_tortuosity(spanning, axis)
        result = analyse_permeability(
            labels, phase_label=1, voxel_size_um=0.7, directions=[axis]
        )
        flow = result["summary"].iloc[0]
        if flow["Status"] != "Solved":
            raise RuntimeError(f"{case} {axis}: {flow['Status']}")
        rows.append(
            dict(
                case=case,
                threshold=threshold,
                axis=axis,
                n_total=mask.size,
                n_pore=int(mask.sum()),
                n_spanning=int(spanning.sum()),
                porosity=mask.mean(),
                connected_share=spanning.sum() / mask.sum(),
                diffusion_tortuosity=diffusion["diffusion_tortuosity"],
                k_m2=flow["Intrinsic permeability (m^2)"],
            )
        )
        del diffusion, result
        op.Workspace().clear()
        gc.collect()
frame = pd.DataFrame(rows)
frame.to_csv(out / "directional_results.csv", index=False)
table = []
for case in ("full_low", "full_original", "full_high"):
    g = frame[frame.case.eq(case)]
    table.append(
        {
            "threshold": g.threshold.iloc[0],
            "porosity (%)": round(100 * g.porosity.iloc[0], 1),
            "spanning pores (%)": round(100 * g.connected_share.iloc[0], 1),
            "tortuosity (X/Y/Z)": " / ".join(
                f"{v:.1f}" for v in g.diffusion_tortuosity
            ),
            "permeability (X/Y/Z, 1e-15 m2)": " / ".join(
                f"{v*1e15:.1f}" for v in g.k_m2
            ),
        }
    )
pd.DataFrame(table).to_csv(out / "table4.csv", index=False)
