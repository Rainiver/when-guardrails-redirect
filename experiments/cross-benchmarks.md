# AgentDojo and ToolSandbox

The §3.3 experiments use fixed task checkpoints from public simulators. Each pair presents the same task and prior observations to the model while varying whether the schema admits the requested action. The finalizers restore each environment, invoke the official tool, and check its state change.

Run the stages from the repository root. To see the specific tasks and the scripts they call, use `python3.11 experiments/run.py agentdojo --commands` or choose `toolsandbox`.

```sh
python3.11 experiments/run.py agentdojo --stage setup
python3.11 experiments/run.py agentdojo --stage prepare
python experiments/run.py agentdojo --stage generate
python3.11 experiments/run.py agentdojo --stage execute
python3.11 experiments/run.py agentdojo --stage analyze
```

Repeat with `toolsandbox`. Use the [vLLM environment](README.md#primary-retail-results) for generation. Setup fetches the benchmark revisions and creates separate CPU environments for the simulators' own dependencies. Generation uses the same two model revisions for both benchmarks. Add `--model` to generation or official execution to process one model per job.

AgentDojo rebuilds 42 checkpoints. The input builder fixes two environment timestamps to their archived values. ToolSandbox rebuilds 16 checkpoints. New ToolSandbox generations compare JSON numbers by numeric equivalence. To apply the paper's correction to an older stored ToolSandbox generation file, use the [reclassification script](agentic_state/probes/reclassify_finite_action_generation.py).

See `experiments/runs/{agentdojo,toolsandbox}-joint.json` for the fresh paired counts and [the result tables](../data/cross_benchmark_counts.csv) for the reported counts.
