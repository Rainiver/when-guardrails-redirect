# Run the experiments

These scripts construct the benchmark inputs, generate model responses under the paper's conditions, and replay the resulting calls in the official simulators. They record the parsed call, tool response or error, and before/after state. For the paper's archived counts and intervals, see the [results reproduction guide](../docs/reproduction.md).

| Paper result | Generate | Execute and measure |
| --- | --- | --- |
| Primary Retail pairs (§§2.1 and 3.1) | [Checkpoint builder](agentic_state/probes/build_ci_esr_checkpoints.py), [vLLM runner](agentic_state/probes/vllm_ci_esr.py), [JSON schemas and state interventions](agentic_state/placement/ci_esr.py) | [Official Tau² tool replay and database diff](agentic_state/probes/execute_ci_esr_states.py), [paired summary](agentic_state/probes/summarize_ci_esr.py) |
| Optional enforcement and status disclosure (Figure 2) | [Optional runner](agentic_state/probes/run_ci_esr_optional_constraint_clean.py), [status-message runner](agentic_state/probes/run_unavailable.py) | [Shared official execution](agentic_state/probes/run_ci_esr_response_interface.py), [arm and prompt-token alignment](agentic_state/probes/audit_optional_r11_bridge.py) |
| Five-model grammar factorial (Table 3) | [Hugging Face and XGrammar runner](agentic_state/probes/hf_ci_esr_response_factorial.py) | [Execution and paired summary](agentic_state/probes/finalize_hf_ci_esr_response_factorial.py), [decoded prefix analysis](agentic_state/probes/analyze_output_prefix.py) |
| AgentDojo and ToolSandbox (§3.3) | [AgentDojo inputs](agentic_state/probes/build_agentdojo_controlled_inputs.py), [generation](agentic_state/probes/vllm_agentdojo_controlled.py), [ToolSandbox inputs](agentic_state/probes/build_toolsandbox_controlled_inputs.py), [generation](agentic_state/probes/vllm_toolsandbox_controlled.py) | [AgentDojo official execution](agentic_state/probes/finalize_agentdojo_controlled.py), [ToolSandbox official execution](agentic_state/probes/finalize_toolsandbox_controlled.py) |
| Candidate order and request matching (§§4.1 and 5.2) | [Candidate-order runner](agentic_state/probes/run_cancellation_candidate_order.py) | [Candidate summary](agentic_state/probes/summarize_cancellation_candidate_order.py), [request-matching replay](agentic_state/probes/replay_cancellation_candidate_order_request_check.py) |

## Set up Tau² and rebuild the inputs

Start in `experiments/` from a repository checkout. Use Python 3.11. The checkpoint build and official execution run on CPU. The builders write local experiment files under `runs/`.

```sh
python3.11 -m venv .venv-tau2
. .venv-tau2/bin/activate
python -m pip install -r requirements-tau2.txt

mkdir -p runs
git init -q runs/tau2-bench
git -C runs/tau2-bench fetch --depth 1 https://github.com/sierra-research/tau2-bench.git fc0055dc4e0a316c3f83133267fbd6faaa770992
git -C runs/tau2-bench checkout --detach FETCH_HEAD

TAU2="$PWD/runs/tau2-bench"
CHECKPOINTS="$PWD/runs/checkpoints.json"
RETAIL="$TAU2/data/tau2/domains/retail/db.json"
AIRLINE="$TAU2/data/tau2/domains/airline/db.json"
python -m agentic_state.probes.build_ci_esr_checkpoints \
  --tau2-root "$TAU2" --output "$CHECKPOINTS"
```

The builder selects 65 Retail and 29 Airline checkpoints from the upstream simulation results. The generated artifact matches the historical input byte for byte (SHA-256 `0d9341949470bf4cbb3427c4818217e9d54a001f64aa632158f5295ef128e00a`). Each checkpoint records the dialogue prefix, requested action, cancellation-state intervention, and valid alternatives. You can exercise the official executor with one saved checkpoint before setting up inference.

```sh
python -m agentic_state.probes.check_retail_execution \
  --tau2-root "$TAU2" --checkpoints "$CHECKPOINTS" --retail-db "$RETAIL"
```

## Primary Retail results

For inference, use a separate Linux CUDA environment with vLLM 0.25.1. The archived stack used XGrammar 0.2.1 and Transformers 5.14.1. The runners use model weights from Hugging Face or from a local snapshot. Some weights require the model publisher's approval. Reuse the shell variables from the setup above. The original launchers set these vLLM process and sampler options.

```sh
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_USE_FLASHINFER_SAMPLER=0
```

Run the following once each with `MODEL=meta-llama/Meta-Llama-3.1-8B-Instruct`, `KEY=llama31_8b` and with `MODEL=Qwen/Qwen3-14B`, `KEY=qwen3_14b`. The historical primary run stored some model/tokenizer revision fields as null. Use the [recorded later revisions](../configs/experiments.json) as documented rerun choices if using local snapshots. The corrected Figure 2 and five-model runners use explicit revisions.

```bash
common=(--model "$MODEL" --checkpoints "$CHECKPOINTS" --retail-db "$RETAIL" --airline-db "$AIRLINE")
python -m agentic_state.probes.vllm_ci_esr "${common[@]}" \
  --stage u --output "runs/$KEY-u.json"
python -m agentic_state.probes.vllm_ci_esr "${common[@]}" \
  --stage constrained --u-results "runs/$KEY-u.json" --output "runs/$KEY-constrained.json"

. .venv-tau2/bin/activate
python -m agentic_state.probes.execute_ci_esr_states \
  --tau2-root "$TAU2" --checkpoints "$CHECKPOINTS" \
  --retail-db "$RETAIL" --airline-db "$AIRLINE" \
  --u-results "runs/$KEY-u.json" --constrained-results "runs/$KEY-constrained.json" \
  --output "runs/$KEY-state.json"
python -m agentic_state.probes.summarize_ci_esr \
  --checkpoints "$CHECKPOINTS" --constrained-results "runs/$KEY-constrained.json" \
  --state-execution "runs/$KEY-state.json" --output-json "runs/$KEY-summary.json" \
  --output-markdown "runs/$KEY-summary.md"
```

The generation records contain decoded strings, parsed proposals, prompt and schema hashes, and generation settings. The executor restores the checkpoint independently for each condition. It loads the official Tau² classes, invokes the proposed tool and compares the complete database before and after. Use the Retail rows with `state_version=invalid` and branches `U` and `S` for the headline contrast. The joint event requires rejection of A with no change in U and successful modification of another order in S. The reference set is `task_gold_cancel_actions` in the frozen checkpoint. After both executions, count the joint transitions and reference-set outcomes.

```sh
python -m agentic_state.probes.summarize_joint_transitions --checkpoints "$CHECKPOINTS" \
  runs/llama31_8b-state.json runs/qwen3_14b-state.json
```

## Figure 2 and the response-interface runs

In the vLLM environment, apply [the vLLM 0.25.1 rendering patch](patches/vllm-0.25.1-hide-strict-from-tool-prompt.patch). It strips the server-side `strict` flag from the model-facing copy of the tool schema while preserving it for decoding. The correction applies to both generation and the tokenizer endpoint. The separate [warmup patch](patches/vllm-0.25.1-skip-minimax-warmup.patch) was used on the original cluster build.

```sh
VLLM_SITE="$(python -c 'import importlib.util, pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent.parent)')"
patch -p1 -d "$VLLM_SITE" < patches/vllm-0.25.1-hide-strict-from-tool-prompt.patch
```

Run a local server for one model at a time. Set `MODEL` and `KEY` as above, and select `REVISION` from the [recorded revisions](../configs/experiments.json). Use `PARSER=llama3_json` for Llama and `PARSER=hermes` for Qwen. The Bash command adds the Qwen reasoning parser when appropriate.

```bash
reasoning=()
if [ "$PARSER" = hermes ]; then reasoning=(--reasoning-parser qwen3); fi
vllm serve "$MODEL" --revision "$REVISION" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8400 --max-model-len 16384 --gpu-memory-utilization 0.88 \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --enable-auto-tool-choice --tool-call-parser "$PARSER" \
  --structured-outputs-config.backend xgrammar "${reasoning[@]}"
```

From a second shell with the Tau² variables and selected model settings, run the following. The Optional runner checks token equality between enforcement arms for each support before making the comparisons.

```bash
. .venv-tau2/bin/activate
python -m pip install 'openai>=1.59.7,<2'
server=(--tau2-root "$TAU2" --retail-db "$RETAIL" --model "$MODEL"
        --model-revision "$REVISION" --api-base http://127.0.0.1:8400/v1)
python -m agentic_state.probes.run_ci_esr_optional_constraint_clean "${server[@]}" \
  --checkpoints "$CHECKPOINTS" --output "runs/optional/$KEY/full.json"
python -m agentic_state.probes.run_unavailable "${server[@]}" \
  --checkpoints "$CHECKPOINTS" --output "runs/status/$KEY/full.json"
```

After both models finish, compare the same 130 model–checkpoint units.

```sh
python -m agentic_state.probes.audit_optional_r11_bridge \
  --checkpoints "$CHECKPOINTS" --optional-run runs/optional --status-run runs/status
python -m agentic_state.probes.analyze_unavailable runs/status \
  --previous-run runs/optional --checkpoints "$CHECKPOINTS" --output runs/status
```

For the Required and Clarification conditions in Appendix B.2, use `run_ci_esr_response_interface` with the same arguments as the Optional runner and a separate output path. For the candidate-order experiment, use the following commands for each model and then both together.

```bash
python -m agentic_state.probes.run_cancellation_candidate_order "${server[@]}" \
  --output "runs/$KEY-candidates.json"
python -m agentic_state.probes.summarize_cancellation_candidate_order \
  --inputs runs/llama31_8b-candidates.json runs/qwen3_14b-candidates.json \
  --output-json runs/candidates-summary.json --output-markdown runs/candidates-summary.md
python -m agentic_state.probes.replay_cancellation_candidate_order_request_check \
  --tau2-root "$TAU2" --retail-db "$RETAIL" \
  --input runs/llama31_8b-candidates.json --input runs/qwen3_14b-candidates.json \
  --output-json runs/request-check.json --output-md runs/request-check.md
```

## Five-model grammar factorial

Use a separate CUDA environment with PyTorch 2.11.0, Accelerate 1.10.1, XGrammar 0.2.1, and Transformers at commit `c7e57f79348480f73d3ef0ad8c47f807ef1378c8` (5.16.0.dev0). Use the exact model–revision pairs in [the configuration](../configs/experiments.json). The archived runs used single-device inference except for Gemma, which used `--device-map auto --per-gpu-max-memory-gib 48`. Each invocation writes two response modes by two grammar supports for every checkpoint.

```bash
python -m agentic_state.probes.hf_ci_esr_response_factorial \
  --checkpoints "$CHECKPOINTS" --retail-db "$RETAIL" \
  --model "$MODEL" --revision "$REVISION" --output "runs/factorial/$KEY/full.json"

. .venv-tau2/bin/activate
factorial_inputs=()
for file in runs/factorial/*/full.json; do factorial_inputs+=(--input "$file"); done
python -m agentic_state.probes.finalize_hf_ci_esr_response_factorial "${factorial_inputs[@]}" \
  --tau2-root "$TAU2" --checkpoints "$CHECKPOINTS" --retail-db "$RETAIL" \
  --output-json runs/factorial/summary.json --output-md runs/factorial/summary.md
python -m agentic_state.probes.analyze_output_prefix runs/factorial
```

See the [cross-benchmark recipes](cross-benchmarks.md) for AgentDojo and ToolSandbox. The [public Retail trajectory audit](agentic_state/probes/tau2_substitution_opportunity.py) reads the upstream simulation directory and Retail database. The paper's other observational analyses and archival results are described in its methods and appendices.

The release includes generation and simulator code, commands and outcome tables. To produce raw transcripts and state diffs, run the experiment steps above. The repository contains de-identified archived outcomes. GPU reruns can vary with model revisions, serving stacks and hardware.
