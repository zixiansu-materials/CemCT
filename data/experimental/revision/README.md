# Segmentation inputs for the revised case study

All four arrays share the original 200³ grid and 0.7 µm isotropic spacing. `pore_016.tif` and `pore_084.tif` are the binary masks obtained by applying thresholds ≥0.16 and ≥0.84 to the reconstructed Weka scores. `original_labels.tif` contains the archived phase labels, with pore label 2 and 17.5% porosity, used as the nominal 0.50 reference.

The continuous `pore_probability.tif` contains Weka pore scores reconstructed for the revision and supplies the first panel of Fig. 6(a).

| TIFF | SHA-256 |
|---|---|
| pore_probability.tif | `e1480e0f17face73eb83a3637070b09c778a171cc6cef4dec79b903d264def4c` |
| pore_016.tif | `6b1782a24e414d72c8c7450a0a6863d8f0158bb45eb0a80e370e32ac18dfc251` |
| original_labels.tif | `82f6be5dc593fa0476784d327d7f2f63fc65bac639f0f157b129cd5a18ad2358` |
| pore_084.tif | `3a6409cf0352423930eeea886b9a9b1b1bbc34280ff1ec1f0c6c2c242a6b8f42` |

See the [experimental data licence](../../../DATA_LICENSE.md) and [reproduction instructions](../../../examples/reviewer_revision/README.md).
