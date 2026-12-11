# Reproduce the SoftwareX revision

Run the commands below from the root of the reviewer-revisions checkout. Use Python 3.11 with a fresh virtual environment. On Windows activate it with `.venv\Scripts\activate`; on Linux use `source .venv/bin/activate`.

    python -m venv .venv
    # Activate the environment before the next command.
    python -m pip install -c examples/reviewer_revision/constraints.txt ".[all]"

## Inputs

The four complete TIFF volumes in `data/experimental/revision/` share a 200 × 200 × 200 voxel grid (Z,Y,X; 0.7 µm isotropic). The two binary masks encode pore as 1 and solid as 0. They were generated using inclusive thresholds of 0.16 and 0.84 on the reconstructed Weka pore scores. The 0.50 reference is the archived three-phase segmentation (pore label 2). Fig. 5b and all eight subvolumes use this original segmentation.

Fig. 6(a) displays the continuous Weka pore scores from `pore_probability.tif` alongside the three masks. These scores were reconstructed during revision using the original greyscale CT and archived labels.

## Commands

Run from the repository root, writing results to a new output directory.

    python examples/reviewer_revision/figure5b.py "data/experimental/revision/original_labels.tif" outputs/revision
    python examples/reviewer_revision/sensitivity.py --out outputs/revision
    python examples/reviewer_revision/figure6.py --csv outputs/revision/directional_results.csv --out outputs/revision
    python examples/reviewer_revision/check_results.py outputs/revision

Fig. 5b runs three independent ensembles (seeds 91, 92 and 93), each with 20,000 walkers and 1,280,000 steps. The streaming walk stores the axial MSD every ten steps. The full-trajectory fits use zero intercept and physical X/Y/Z order. The bars use the mean and sample SD of the three fits. The program writes per-seed fits, averaged curves and the panel. Allow time for 76.8 billion proposed walker moves.

The sensitivity calculation runs the CemCT diffusion and pore-network solvers on the original volume, the two alternative masks, and eight non-overlapping 100³ subvolumes from the original labels. Each volume has its own six-neighbour connectivity analysis. Table 4 reports whole-volume values. Fig. 6b uses the matching original axis as the denominator for relative changes. Fig. 6c shows Z-direction permeability in subvolumes numbered with X varying fastest. Permeability in Table 4 is expressed in units of 10⁻¹⁵ m².
