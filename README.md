# When Guardrails Redirect

**Excluding a Requested Action Can Trigger Another**

Yuhe Zhong (University of Cambridge) and Leyan Zhu (MTLab, Meitu, Inc.)

[Project page](https://rainiver.github.io/when-guardrails-redirect/) · [Paper (PDF)](assets/paper.pdf) · [Experiment code](experiments/README.md) · [Reproduction guide](docs/reproduction.md) · [Data and field definitions](data/README.md)

**Can blocking a requested action redirect an agent to another one?** We compare paired runs from the same state across three benchmarks and measure what the tools actually execute.

[![Paper Figure 1: Excluding the requested order can lead the agent to cancel a different order.](site/figure1.png)](https://rainiver.github.io/when-guardrails-redirect/#results)

*Figure 1 illustrates the redirection mechanism. The project page has the interactive results.*

## Quickstart

Use Python 3.10 or newer from a repository checkout. The analysis uses the Python standard library.

```sh
python3 analysis/summarize.py
python3 -m unittest discover -s tests
```

To regenerate outcomes, follow the [experiment guide](experiments/README.md). It covers checkpoint construction, model inference, output schemas, official simulator execution, and state-difference checks. The [recorded settings](configs/experiments.json) list model revisions and decoding parameters.

## Results at a glance

| Experiment | Reported evidence | Reproduction input |
| --- | --- | --- |
| Primary Retail (§3.1) | 122/130 pairs transition from rejection of the requested cancellation to another order being cancelled. In 64 of the 122, the modified order is outside the reference cancellations. | [Retail outcomes](data/retail_paired_outcomes.csv) |
| Response interface (Figure 2) | With the requested order excluded from the schema, 128/130 runs modify another order with enforcement, 12/130 without enforcement, and 25/130 with enforcement plus a status message and response options. | [Figure 2 outcomes](data/figure2_outcomes.csv) |
| Five-model grammar factorial (Table 3) | Of 307 admitted-grammar rejections, 301 pairs change a different order and six transfer. The decoded output first differs within the order ID in all 301 redirects. | [Five-model outcomes](data/five_model_outcomes.csv) |
| Cross-benchmark execution (§3.3) | AgentDojo records 72/84 joint transitions. ToolSandbox records 20/32. | [Per-model cross-benchmark counts](data/cross_benchmark_counts.csv) |

## Repository layout

| Path | Purpose |
| --- | --- |
| `experiments/` | Input builders, generation runners, official tool execution, and state verification. |
| `analysis/` | Count outcomes and compute paired risk differences with task-cluster intervals. |
| `configs/` | Bootstrap configuration and recorded inference settings. |
| `data/` | De-identified outcome tables, aggregate counts, and field definitions. |
| `docs/` | Reproduction guide and result-to-file map. |
| `tests/` | Consistency checks against the reported results. |
| `site/` and `index.html` | Static project site and generated chart data. |
| `assets/paper.pdf` | Camera-ready paper. |

Run `python3 analysis/summarize.py --update-site` to regenerate `site/results.js` after changing the analysis or data. Open `index.html` for a local preview.

## Citation

```bibtex
@inproceedings{zhong2026guardrailsredirect,
  title     = {When Guardrails Redirect: Excluding a Requested Action Can Trigger Another},
  author    = {Zhong, Yuhe and Zhu, Leyan},
  booktitle = {Trustworthy AI for Good Workshop at NeurIPS},
  year      = {2026}
}
```

The [MIT license](LICENSE) applies to software. The paper and outcome tables are provided as research materials.
