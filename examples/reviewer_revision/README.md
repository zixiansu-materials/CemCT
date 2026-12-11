# Reproduce the experimental transport analyses

[Download the complete v1.0.1 reproduction ZIP](https://github.com/zixiansu-materials/CemCT/releases/download/v1.0.1/CemCT_v1.0.1_reproduction.zip)

Extract the ZIP and open a terminal in the extracted `CemCT-1.0.1` directory. With Python 3.11, create a virtual environment:

```sh
python -m venv .venv
```

Activate it with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux or macOS. Then install the dependencies and run the analyses in order:

```sh
python -m pip install -c examples/reviewer_revision/constraints.txt ".[all]"
python examples/reviewer_revision/figure5b.py data/experimental/revision/original_labels.tif outputs/revision
python examples/reviewer_revision/sensitivity.py --out outputs/revision
python examples/reviewer_revision/figure6.py --csv outputs/revision/directional_results.csv --out outputs/revision
python examples/reviewer_revision/check_results.py outputs/revision
```

Use a new output directory for each run. The last command checks the calculated values against the supplied reference results.

## Segmentation inputs

The four TIFF volumes in `data/experimental/revision/` share a 200 × 200 × 200 voxel grid in Z, Y, X order with 0.7 µm isotropic spacing.

| Input | Use |
| --- | --- |
| `original_labels.tif` | Archived three-phase segmentation. Label 2 identifies pores (17.5% of the volume). These labels supply the nominal 0.50 reference, the random-walk domain and the eight subvolumes. |
| `pore_probability.tif` | Continuous Weka pore scores reconstructed from the original greyscale volume and archived labels. Used for the probability image and to derive the two alternative masks. |
| `pore_016.tif`, `pore_084.tif` | Binary pore masks obtained by applying inclusive thresholds of 0.16 and 0.84 to the scores. Pore voxels are 1 and solid voxels are 0. |

## Calculations and outputs

The random-walk calculation uses three independent seeds (91, 92 and 93), each with 20,000 walkers and 1,280,000 steps. It records axial mean-square displacement every ten steps and fits the full trajectory through the origin. The output directory contains the per-seed X, Y and Z tortuosities, the averaged displacement curves and a plot showing the mean and sample standard deviation across runs. Allow time for 76.8 billion proposed walker moves.

The sensitivity calculation evaluates diffusion and pore-network permeability on three full-volume masks and eight non-overlapping 100³ subvolumes of the archived segmentation. Six-neighbour connectivity is recalculated for each volume. Relative changes use the original full-volume result for the same axis as the denominator. Subvolume IDs run from 1 to 8 with X varying fastest. The outputs include directional results in `directional_results.csv`, a whole-volume summary with permeability in units of 10⁻¹⁵ m², and plots of threshold sensitivity and subvolume Z permeability.
