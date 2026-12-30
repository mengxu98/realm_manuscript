# Historical iteration trajectories

These eight-state summaries use the historical results in this repository. For the current trajectory analysis, see the [benchmark instructions](../../../README.md).

Run `python3 code/benchmarks/feedback/trajectory.py` from the analysis root with NumPy and pandas. To reproduce in an empty directory, copy this script with its relative path and extract the Source Data archive at the root. Outputs in `results/feedback/` are overwritten.

The program aligns solver traces from `results/final_validation/trajectories.tsv` with donor profiles in `results/region_recovery/primary/trajectory_by_donor.tsv`. It checks the published aggregates against `trajectory.tsv` and the two automatic endpoints against all 210 paired records in `paired.tsv`. The 105 runs cover 21 sections, five seeds and eight states per run. These are repeated observations of the same full model.

Each run is normalized to its own starting energy. The centered embedding is compared with the previous round using the normalized Frobenius distance between subspaces recorded by the solver. Graph statistics use the sum of weights between distinct annotated classes divided by the total weight in each modality. They are computed before clustering.

The script produces `donors.tsv` (one row per donor per round), `states.tsv` (equal donor means) and `changes.tsv` (paired differences from initialization, percentile intervals and signs). The earlier Table S8 used the historical group. Development donors HBRC1 and Br5292 are summarized separately. The bootstrap uses 20,000 draws, seed 8317. Differences describe the trajectory, with the final state retained for endpoint comparisons.
