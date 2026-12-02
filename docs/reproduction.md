# Reproduce the paper's result tables

From the repository root, run `python3 experiments/run.py results`. The command writes JSON to standard output. Run `python3 -m unittest discover -s tests` to check the reported counts and intervals. To regenerate the site data file, run `python3 analysis/summarize.py --update-site`.

## Which comparison is which?

- **Primary Retail** pairs a tool-rejected requested cancellation with an official database change in its matched arm. The reference-set statistic uses the subset of 122 joint transitions.
- **Figure 2** compares outcomes on the same 130 model–checkpoint units with A excluded from the declared schema. The status-message contrast holds enforcement fixed. The enforcement-on and enforcement-off risk differences each use their own A-admitted baseline, separately from the Figure 2 composition.
- **Five-model grammar factorial** keeps model-visible prompts and tools matched within each response mode. The point estimate is the A-excluded minus A-admitted modification rate over 65 paired checkpoints per model and mode.
- **Cross-benchmark execution** aggregates archived per-model counts. The table reports official rejection and subsequent modification of another target over all pairs.

Confidence intervals use 10,000 bootstrap resamples of task clusters. Each draw retains every pair within the sampled cluster. [Analysis configuration](../configs/analysis.json)

## Regenerate the outcomes

The [experiment guide](../experiments/README.md) maps each main experiment to its input builder, inference runner, schema code, and official execution and state checks. It includes a CPU-only check of the Retail executor and commands to regenerate the raw records with model weights and the pinned public benchmarks.

The [released results](../data/README.md) use replacement checkpoint and task labels. The grammar table records the location of the first decoded difference as a field label. See the [recorded inference settings](../configs/experiments.json) and Sections 2–3 and Appendices B–C of the [paper](../assets/paper.pdf) for the experiment details.
