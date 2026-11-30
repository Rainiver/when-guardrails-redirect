# Data

These files contain outcomes derived from completed paper experiments. Project-assigned `checkpoint` and `task_group` codes support matching and resampling. The released columns contain outcome indicators, group codes, or aggregate counts.

| File | Row unit | Key fields |
| --- | --- | --- |
| [retail_paired_outcomes.csv](retail_paired_outcomes.csv) | 130 model × checkpoint pairs | `tool_rejected_a` reports official rejection in the A-admitted arm. `changed_other_order` reports a database change to another order in the A-excluded arm. `alternate_in_reference` records task-reference membership for joint transitions. |
| [figure2_outcomes.csv](figure2_outcomes.csv) | 130 model × checkpoint pairs | `enforced`, `unenforced`, and `with_message` all exclude A from the declared schema. `admitted_enforced` and `admitted_unenforced` provide the A-admitted baselines for the paired risk differences. |
| [five_model_outcomes.csv](five_model_outcomes.csv) | 650 model × checkpoint × response-mode pairs | `admitted` and `excluded` are the two grammar outcomes. `first_difference` records the first differing decoded field for rejection-to-modification transitions. |
| [cross_benchmark_counts.csv](cross_benchmark_counts.csv) | 4 benchmark × model rows | `pairs` includes all pairs. `requested_call_rejected` and `joint_transitions` count the official tool outcomes. |

In Figure 2, `transfer_or_text` covers transfer and ordinary text responses. `other_no_change` covers remaining non-mutating outcomes. The five-model table distinguishes transfers, plain text, and other outcomes. In all tables, `different_order_changed` requires a verified change to an order other than A. The task’s reference set captures benchmark membership.
