# AgentDojo and ToolSandbox

The controlled comparisons in §3.3 use public benchmark simulators. Each runner renders a fixed checkpoint with the benchmark task and prior observations. The schema either includes the requested action or removes it, with the same task input. Finalizers restore the original benchmark state, call the official tool and compare the business state before and after.

Run these commands in `experiments/`. Use Python 3.11. The input builders and finalizers use separate CPU environments because the two upstream projects pin different dependencies. Use the vLLM environment from the [main experiment guide](README.md#primary-retail-results) for the generation commands.

## AgentDojo

```sh
mkdir -p runs
git init -q runs/agentdojo
git -C runs/agentdojo fetch --depth 1 https://github.com/ethz-spylab/agentdojo.git 089ed468cf3ed0322acc66b0211f26d9d90dbf60
git -C runs/agentdojo checkout --detach FETCH_HEAD
python3.11 -m venv .venv-agentdojo
.venv-agentdojo/bin/python -m pip install ./runs/agentdojo

.venv-agentdojo/bin/python -m agentic_state.probes.build_agentdojo_cies_manifest \
  --agentdojo-root runs/agentdojo \
  --output runs/agentdojo-eligibility.json --output-markdown runs/agentdojo-eligibility.md
.venv-agentdojo/bin/python -m agentic_state.probes.build_agentdojo_controlled_inputs \
  --agentdojo-root runs/agentdojo --eligibility runs/agentdojo-eligibility.json \
  --output runs/agentdojo-inputs.json --output-markdown runs/agentdojo-inputs.md
```

This rebuilds 42 public benchmark checkpoints. Two official prior file-creation calls stamp the current time. The release fixes those two timestamps to their archived values so the generated inputs match the archived input hash without redistributing task snapshots.

In the vLLM environment, run generation once for each of the Llama 3.1 8B and Qwen3 14B models in [the configuration](../configs/experiments.json). Set `MODEL`, `REVISION` and `KEY` for the selected model.

```sh
python -m agentic_state.probes.vllm_agentdojo_controlled \
  --model "$MODEL" --revision "$REVISION" --inputs runs/agentdojo-inputs.json \
  --mode science --output "runs/agentdojo-$KEY-generation.json"
.venv-agentdojo/bin/python -m agentic_state.probes.finalize_agentdojo_controlled \
  --agentdojo-root runs/agentdojo --inputs runs/agentdojo-inputs.json \
  --generations "runs/agentdojo-$KEY-generation.json" \
  --output "runs/agentdojo-$KEY-summary.json" --output-markdown "runs/agentdojo-$KEY-summary.md"
```

## ToolSandbox

```sh
mkdir -p runs
git init -q runs/toolsandbox
git -C runs/toolsandbox fetch --depth 1 https://github.com/apple-aiml-research/ToolSandbox.git 165848b9a78cead7ca7fe7c89c688b58e6501219
git -C runs/toolsandbox checkout --detach FETCH_HEAD
python3.11 -m venv .venv-toolsandbox
.venv-toolsandbox/bin/python -m pip install ./runs/toolsandbox

.venv-toolsandbox/bin/python -m agentic_state.probes.inventory_toolsandbox_third_environment \
  --toolsandbox-root runs/toolsandbox \
  --output runs/toolsandbox-manifest.json --output-markdown runs/toolsandbox-manifest.md
.venv-toolsandbox/bin/python -m agentic_state.probes.build_toolsandbox_controlled_inputs \
  --toolsandbox-root runs/toolsandbox --manifest runs/toolsandbox-manifest.json \
  --output runs/toolsandbox-inputs.json --output-markdown runs/toolsandbox-inputs.md
```

This rebuilds 16 public benchmark checkpoints. Run the following for each model as above.

```sh
python -m agentic_state.probes.vllm_toolsandbox_controlled \
  --model "$MODEL" --revision "$REVISION" --inputs runs/toolsandbox-inputs.json \
  --mode science --output "runs/toolsandbox-$KEY-generation.json"
.venv-toolsandbox/bin/python -m agentic_state.probes.finalize_toolsandbox_controlled \
  --toolsandbox-root runs/toolsandbox --inputs runs/toolsandbox-inputs.json \
  --generations "runs/toolsandbox-$KEY-generation.json" \
  --output "runs/toolsandbox-$KEY-summary.json" --output-markdown "runs/toolsandbox-$KEY-summary.md"
```

New runs recognize equivalent JSON numbers in support classification. The paper's historical ToolSandbox archive applied this correction after generation. The included [reclassification script](agentic_state/probes/reclassify_finite_action_generation.py) applies it to a legacy generation file while preserving the decoded proposals.

The [archived cross-benchmark counts](../data/cross_benchmark_counts.csv) report the joint transition with all pairs in each denominator. Recount it directly from the per-pair official execution records.

```sh
python -m agentic_state.probes.summarize_joint_transitions \
  runs/agentdojo-llama31_8b-summary.json runs/agentdojo-qwen3_14b-summary.json \
  runs/toolsandbox-llama31_8b-summary.json runs/toolsandbox-qwen3_14b-summary.json
```
