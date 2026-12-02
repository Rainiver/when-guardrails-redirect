# Run the experiments

From the repository root, use Python 3.11.

```sh
python3.11 experiments/run.py
python3.11 experiments/run.py figure2
python3.11 experiments/run.py results
```

The first command lists the experiments. The second shows Figure 2 in execution order. The third recomputes the paper's headline counts and intervals from the released tables on CPU. Add `--commands` to a plan to see the exact underlying script calls. Give `--stage` to run a single stage, or add `--dry-run` to preview that stage.

| Paper result | Experiment | Inputs → generation → execution → analysis |
| --- | --- | --- |
| Primary Retail (§3.1) | `primary` | [Freeze checkpoints](agentic_state/probes/build_ci_esr_checkpoints.py) → [generate under each schema](agentic_state/probes/vllm_ci_esr.py) → [replay calls and diff the database](agentic_state/probes/execute_ci_esr_states.py) → [count joint outcomes](agentic_state/probes/summarize_joint_transitions.py) |
| Enforcement and status disclosure (Figure 2) | `figure2` | [Run the Optional arms](agentic_state/probes/run_ci_esr_optional_constraint_clean.py) and [the status-message arms](agentic_state/probes/run_unavailable.py) → [align the token inputs and count outcomes](agentic_state/probes/audit_optional_r11_bridge.py) |
| Five-model grammar factorial (Table 3) | `factorial` | [Generate four cells per model–checkpoint](agentic_state/probes/hf_ci_esr_response_factorial.py) → [execute and summarize](agentic_state/probes/finalize_hf_ci_esr_response_factorial.py) → [locate decoded differences](agentic_state/probes/analyze_output_prefix.py) |
| AgentDojo and ToolSandbox (§3.3) | `agentdojo`, `toolsandbox` | [Prepare the benchmark inputs](cross-benchmarks.md) → [generate with the shared runner](agentic_state/probes/vllm_controlled.py) → [AgentDojo execution](agentic_state/probes/finalize_agentdojo_controlled.py) or [ToolSandbox execution](agentic_state/probes/finalize_toolsandbox_controlled.py) |
| Candidate order and request matching (§§4.1 and 5.2) | `candidate-order` | [Reverse candidate order and execute](agentic_state/probes/run_cancellation_candidate_order.py) → [replay the same responses with request matching](agentic_state/probes/replay_cancellation_candidate_order_request_check.py) |
| Required and clarification arms (Appendix B.2) | `response-interface` | [Generate the response-interface grid and execute the calls](agentic_state/probes/run_ci_esr_response_interface.py) |

## Prepare Retail inputs on CPU

```sh
python3.11 experiments/run.py primary --stage setup
python3.11 experiments/run.py primary --stage prepare
python3.11 experiments/run.py primary --stage check
```

Setup checks out the pinned public Tau² revision and creates `experiments/.venv-tau2`. The builder writes 65 Retail and 29 Airline checkpoints to `experiments/runs/checkpoints.json` with the paper's archived SHA-256 `0d9341949470bf4cbb3427c4818217e9d54a001f64aa632158f5295ef128e00a`. The check runs the official Retail tool on one checkpoint with known calls. The other Retail experiments reuse these inputs.

All stages use `experiments/runs/` by default. To replay an existing set of artifacts, pass `--runs DIRECTORY` with the paths listed by the plan. The generated files include the model response, parsed proposal, tool outcome, and state changes. Model revisions and serving settings are listed in [the experiment configuration](../configs/experiments.json).

## Primary Retail results

Use a Linux CUDA Python environment with vLLM 0.25.1 for generation. The archived backend used XGrammar 0.2.1 and Transformers 5.14.1. Where the primary archive lacks a model/tokenizer revision, the default generation selects the model by its repository ID. The other pipelines use the recorded explicit revisions.

```sh
python experiments/run.py primary --stage generate
python3.11 experiments/run.py primary --stage execute
python3.11 experiments/run.py primary --stage analyze
```

Execution replays both models' saved calls in independent database copies. The headline count in `runs/retail-joint.json` uses Retail rows from the stale state. It counts a pair when the A-admitted run rejects A with no write and the A-excluded run modifies another order.

## Figure 2 and other Retail tool-call runs

Use the vLLM environment above. Apply the [vLLM rendering patch](patches/vllm-0.25.1-hide-strict-from-tool-prompt.patch) once so the backend's enforcement flag stays out of the model-visible tool definition. It affects both generation and the tokenizer endpoint. The original cluster also applied the [warmup patch](patches/vllm-0.25.1-skip-minimax-warmup.patch).

```sh
vllm_site="$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent)')"
patch -p1 -d "$vllm_site" < experiments/patches/vllm-0.25.1-hide-strict-from-tool-prompt.patch
python experiments/run.py figure2 --stage serve --model llama31_8b
```

In a second terminal, run the matching model client.

```sh
python3.11 experiments/run.py figure2 --stage generate --model llama31_8b
```

Repeat both commands with `qwen3_14b` after stopping the first server. Then run the paired analysis.

```sh
python3.11 experiments/run.py figure2 --stage analyze
```

Each client's generation stage also calls the official tool. Analysis joins the Optional and status-message runs and writes `runs/figure2.json`. In the Optional comparison, the runner verifies identical model-visible tools and actual prompt tokens within each schema support before comparing enforcement. The status-message arm changes the input and retains enforcement.

Replace `figure2` with `candidate-order` or `response-interface` in the client command to run those conditions against the same server. The candidate-order analysis also performs the request-check replay. The detailed response-interface runner writes per-cell records for Appendix B.2.

## Five-model grammar factorial

Use a CUDA environment with PyTorch 2.11.0, Accelerate 1.10.1, XGrammar 0.2.1, and Transformers at commit `c7e57f79348480f73d3ef0ad8c47f807ef1378c8` (5.16.0.dev0). The workflow uses the recorded model revisions and gives Gemma the multi-GPU device settings from the archive. The model providers may require access approval for their weights.

```sh
python experiments/run.py factorial --stage generate
python3.11 experiments/run.py factorial --stage execute
python3.11 experiments/run.py factorial --stage analyze
```

Run generation with `--model` to process one model per job. The finalizer uses all five models' outputs. It writes the official tool outcomes to `runs/factorial/summary.json`, which the prefix analysis joins to the decoded generations.

The [cross-benchmark guide](cross-benchmarks.md) covers AgentDojo and ToolSandbox. The [public Retail trajectory audit](agentic_state/probes/tau2_substitution_opportunity.py) reads the upstream simulation directory and Retail database. The paper documents additional observational analyses and archival diagnostics.
