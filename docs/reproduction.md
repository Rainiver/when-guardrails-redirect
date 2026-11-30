# Reproduce the paper's result tables

From the repository root, run `python3 analysis/summarize.py`. The command writes JSON to standard output. Add `--update-site` to regenerate the site's data file, and run `python3 -m unittest discover -s tests` to check the reported counts and intervals.

## Which comparison is which?

- **Primary Retail** pairs a tool-rejected requested cancellation with an official database change in its matched arm. The reference-set statistic uses the subset of 122 joint transitions.
- **Figure 2** compares outcomes on the same 130 model–checkpoint units with A excluded from the declared schema. The status-message contrast holds enforcement fixed. The enforcement-on and enforcement-off risk differences each use their own A-admitted baseline, separately from the Figure 2 composition.
- **Five-model grammar factorial** keeps model-visible prompts and tools matched within each response mode. The point estimate is the A-excluded minus A-admitted modification rate over 65 paired checkpoints per model and mode.
- **Cross-benchmark execution** aggregates archived per-model counts. The table reports official rejection and subsequent modification of another target over all pairs.

Confidence intervals use 10,000 bootstrap resamples of task clusters. Each draw retains every pair within the sampled cluster. [Analysis configuration](../configs/analysis.json)

## Release scope

This repository supports offline reanalysis from paired outcomes and per-model benchmark counts. The tables use replacement checkpoint and task labels, and the grammar analysis publishes the location of the first decoded difference as a field label. To trace environment setup, model choices, and original generation conditions, use the [recorded settings](../configs/experiments.json) alongside Sections 2–3 and Appendices B–C of the [paper](../assets/paper.pdf).
