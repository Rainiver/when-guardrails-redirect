"""Plan and run the paper's experiments using their original stage scripts."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


EXPERIMENTS = Path(__file__).resolve().parent
ROOT = EXPERIMENTS.parent
PRIMARY_MODELS = ("llama31_8b", "qwen3_14b")
API_BASE = "http://127.0.0.1:8400/v1"
BENCHMARK_SOURCES = {
    "tau2": ("tau2-bench", "https://github.com/sierra-research/tau2-bench.git",
             "fc0055dc4e0a316c3f83133267fbd6faaa770992"),
    "agentdojo": ("agentdojo", "https://github.com/ethz-spylab/agentdojo.git",
                  "089ed468cf3ed0322acc66b0211f26d9d90dbf60"),
    "toolsandbox": ("toolsandbox", "https://github.com/apple-aiml-research/ToolSandbox.git",
                    "165848b9a78cead7ca7fe7c89c688b58e6501219"),
}


@dataclass
class Step:
    stage: str
    description: str
    command: list[str]
    report: Path | None = None

    def display(self) -> str:
        command = shlex.join(self.command)
        if self.report:
            command += " > " + shlex.quote(str(self.report))
        return command


class Workflow:
    def __init__(self, args, settings):
        self.runs = args.runs.resolve()
        self.models = settings["models"]
        self.selected_model = args.model
        self.api_base = args.api_base
        self.steps: list[Step] = []
        self.tau2 = self.runs / "tau2-bench"
        self.checkpoints = self.runs / "checkpoints.json"
        self.retail = self.tau2 / "data/tau2/domains/retail/db.json"
        self.airline = self.tau2 / "data/tau2/domains/airline/db.json"

    def probe(self, stage, description, module, *args, environment=None, report=None):
        interpreter = EXPERIMENTS / f".venv-{environment}" / "bin/python"
        python = str(interpreter) if environment and interpreter.is_file() else sys.executable
        command = [python, "-m", f"agentic_state.probes.{module}", *map(str, args)]
        self.steps.append(Step(stage, description, command, report))

    def model_keys(self, keys):
        return (self.selected_model,) if self.selected_model else keys

    def setup(self, benchmark):
        directory, upstream, revision = BENCHMARK_SOURCES[benchmark]
        checkout = self.runs / directory
        head = ""
        if (checkout / ".git").exists():
            head = subprocess.run(
                ["git", "-C", str(checkout), "rev-parse", "--verify", "HEAD"],
                capture_output=True, text=True,
            ).stdout.strip()
        else:
            self.steps.append(Step("setup", f"Initialize {benchmark} checkout", ["git", "init", "-q", str(checkout)]))
        if head and head != revision:
            raise ValueError(f"{checkout} must be at commit {revision}; use a fresh --runs directory for setup")
        if not head:
            git = ["git", "-C", str(checkout)]
            self.steps.append(Step("setup", f"Fetch the pinned {benchmark} revision",
                                   [*git, "fetch", "--depth", "1", upstream, revision]))
            self.steps.append(Step("setup", f"Check out the pinned {benchmark} revision",
                                   [*git, "checkout", "--detach", revision]))
        environment = EXPERIMENTS / f".venv-{benchmark}"
        python = environment / "bin/python"
        if not python.is_file():
            self.steps.append(Step("setup", f"Create the {benchmark} CPU environment",
                                   [sys.executable, "-m", "venv", str(environment)]))
        requirements = ["-r", "requirements-tau2.txt", "openai>=1.59.7,<2"] if benchmark == "tau2" else [str(checkout)]
        self.steps.append(Step("setup", f"Install the {benchmark} CPU dependencies",
                               [str(python), "-m", "pip", "install", *requirements]))

    def tau2_inputs(self):
        self.probe("prepare", "Build frozen checkpoints from the pinned Tau² simulations",
                   "build_ci_esr_checkpoints", "--tau2-root", self.tau2,
                   "--output", self.checkpoints, environment="tau2")

    def serve(self, key):
        model = self.models[key]
        command = [
            str(Path(sys.executable).with_name("vllm")), "serve", model["id"],
            "--revision", model["revision"], "--served-model-name", model["id"],
            "--host", "127.0.0.1", "--port", "8400", "--max-model-len", "16384",
            "--gpu-memory-utilization", "0.88", "--default-chat-template-kwargs",
            '{"enable_thinking": false}', "--enable-auto-tool-choice",
            "--tool-call-parser", model["tool_parser"], "--structured-outputs-config.backend", "xgrammar",
        ]
        if "reasoning_parser" in model:
            command += ["--reasoning-parser", model["reasoning_parser"]]
        self.steps.append(Step("serve", f"Start the patched vLLM server for {key}", command))

    def primary(self):
        self.tau2_inputs()
        self.probe("check", "Check state changes for one Retail checkpoint with known calls",
                   "check_retail_execution", "--tau2-root", self.tau2, "--checkpoints", self.checkpoints,
                   "--retail-db", self.retail, environment="tau2")
        databases = ("--checkpoints", self.checkpoints, "--retail-db", self.retail, "--airline-db", self.airline)
        for key in self.model_keys(PRIMARY_MODELS):
            model = self.models[key]["id"]
            baseline = self.runs / f"{key}-u.json"
            constrained = self.runs / f"{key}-constrained.json"
            executed = self.runs / f"{key}-state.json"
            self.probe("generate", f"{key}: generate with A admitted", "vllm_ci_esr",
                       *databases, "--model", model, "--stage", "u", "--output", baseline)
            self.probe("generate", f"{key}: generate with filtered and intent-bound schemas", "vllm_ci_esr",
                       *databases, "--model", model, "--stage", "constrained",
                       "--u-results", baseline, "--output", constrained)
            self.probe("execute", f"{key}: replay the calls and compare the official database",
                       "execute_ci_esr_states", "--tau2-root", self.tau2, *databases,
                       "--u-results", baseline, "--constrained-results", constrained,
                       "--output", executed, environment="tau2")
            self.probe("analyze", f"{key}: summarize all paired branches", "summarize_ci_esr",
                       "--checkpoints", self.checkpoints, "--constrained-results", constrained,
                       "--state-execution", executed, "--output-json", self.runs / f"{key}-summary.json",
                       "--output-markdown", self.runs / f"{key}-summary.md", environment="tau2")
        self.probe("analyze", "Recount the main Retail transitions and reference-set membership",
                   "summarize_joint_transitions", "--checkpoints", self.checkpoints,
                   *(self.runs / f"{key}-state.json" for key in PRIMARY_MODELS),
                   report=self.runs / "retail-joint.json")

    def retail_server(self, experiment):
        if experiment != "candidate-order":
            self.tau2_inputs()
        for key in self.model_keys(PRIMARY_MODELS):
            self.serve(key)
            model = self.models[key]
            server = ("--tau2-root", self.tau2, "--retail-db", self.retail, "--model", model["id"],
                      "--model-revision", model["revision"], "--api-base", self.api_base)
            if experiment == "figure2":
                self.probe("generate", f"{key}: generate and execute the paired enforcement conditions",
                           "run_ci_esr_optional_constraint_clean", *server, "--checkpoints", self.checkpoints,
                           "--output", self.runs / "optional" / key / "full.json", environment="tau2")
                self.probe("generate", f"{key}: generate and execute the status-disclosure conditions",
                           "run_unavailable", *server, "--checkpoints", self.checkpoints,
                           "--output", self.runs / "status" / key / "full.json", environment="tau2")
            elif experiment == "response-interface":
                self.probe("generate", f"{key}: generate and execute the response-interface grid",
                           "run_ci_esr_response_interface", *server, "--checkpoints", self.checkpoints,
                           "--output", self.runs / "response-interface" / key / "full.json", environment="tau2")
            else:
                self.probe("generate", f"{key}: reverse candidate order and execute each call",
                           "run_cancellation_candidate_order", *server,
                           "--output", self.runs / f"{key}-candidates.json", environment="tau2")
        if experiment == "figure2":
            self.probe("analyze", "Align both runs by checkpoint and recount Figure 2", "audit_optional_r11_bridge",
                       "--checkpoints", self.checkpoints, "--optional-run", self.runs / "optional",
                       "--status-run", self.runs / "status", report=self.runs / "figure2.json")
            self.probe("analyze", "Summarize the status-message contrast and positive controls",
                       "analyze_unavailable", self.runs / "status", "--previous-run", self.runs / "optional",
                       "--checkpoints", self.checkpoints, "--output", self.runs / "status")
        if experiment == "candidate-order":
            inputs = [self.runs / f"{key}-candidates.json" for key in PRIMARY_MODELS]
            self.probe("analyze", "Summarize the paired candidate-order effects", "summarize_cancellation_candidate_order",
                       "--inputs", *inputs, "--output-json", self.runs / "candidates-summary.json",
                       "--output-markdown", self.runs / "candidates-summary.md")
            self.probe("analyze", "Replay cached calls with strict request matching",
                       "replay_cancellation_candidate_order_request_check", "--tau2-root", self.tau2,
                       "--retail-db", self.retail, "--input", inputs[0], "--input", inputs[1],
                       "--output-json", self.runs / "request-check.json",
                       "--output-md", self.runs / "request-check.md", environment="tau2")

    def factorial(self):
        self.tau2_inputs()
        folder = self.runs / "factorial"
        common = ("--checkpoints", self.checkpoints, "--retail-db", self.retail)
        for key in self.model_keys(tuple(self.models)):
            model = self.models[key]
            device = []
            if "device_map" in model:
                device = ["--device-map", model["device_map"],
                          "--per-gpu-max-memory-gib", model["per_gpu_max_memory_gib"]]
            self.probe("generate", f"{key}: generate all four grammar and response conditions",
                       "hf_ci_esr_response_factorial", *common, "--model", model["id"],
                       "--revision", model["revision"], *device, "--output", folder / key / "full.json")
        inputs = [arg for key in self.models for arg in ("--input", folder / key / "full.json")]
        self.probe("execute", "Replay and aggregate all five models in the official Retail tool",
                   "finalize_hf_ci_esr_response_factorial", "--tau2-root", self.tau2, *common, *inputs,
                   "--output-json", folder / "summary.json", "--output-md", folder / "summary.md", environment="tau2")
        self.probe("analyze", "Locate the first difference in the decoded paired responses",
                   "analyze_output_prefix", folder, report=folder / "decoded-prefix.json")

    def benchmark(self, benchmark):
        root = self.runs / benchmark
        options = (f"--{benchmark}-root", root)
        manifest_builder, manifest_type = {
            "agentdojo": ("build_agentdojo_cies_manifest", "eligibility"),
            "toolsandbox": ("inventory_toolsandbox_third_environment", "manifest"),
        }[benchmark]
        manifest = self.runs / f"{benchmark}-{manifest_type}.json"
        inputs = self.runs / f"{benchmark}-inputs.json"
        self.probe("prepare", f"Inventory the {benchmark} checkpoints", manifest_builder, *options,
                   "--output", manifest, "--output-markdown", manifest.with_suffix(".md"), environment=benchmark)
        self.probe("prepare", f"Materialize the {benchmark} inputs", f"build_{benchmark}_controlled_inputs", *options,
                   f"--{manifest_type}", manifest, "--output", inputs,
                   "--output-markdown", inputs.with_suffix(".md"), environment=benchmark)
        for key in self.model_keys(PRIMARY_MODELS):
            model = self.models[key]
            generation = self.runs / f"{benchmark}-{key}-generation.json"
            report = self.runs / f"{benchmark}-{key}-summary.json"
            self.probe("generate", f"{key}: generate the paired {benchmark} calls", f"vllm_{benchmark}_controlled",
                       "--model", model["id"], "--revision", model["revision"], "--inputs", inputs,
                       "--mode", "science", "--output", generation)
            self.probe("execute", f"{key}: check effects in the official {benchmark} simulator",
                       f"finalize_{benchmark}_controlled", *options, "--inputs", inputs, "--generations", generation,
                       "--output", report, "--output-markdown", report.with_suffix(".md"), environment=benchmark)
        self.probe("analyze", f"Recount the {benchmark} transitions", "summarize_joint_transitions",
                   *(self.runs / f"{benchmark}-{key}-summary.json" for key in PRIMARY_MODELS),
                   report=self.runs / f"{benchmark}-joint.json")


DESCRIPTIONS = {
    "primary": "Retail main paired result (§3.1)",
    "figure2": "Decoder enforcement and status disclosure (Figure 2)",
    "factorial": "Five-model grammar factorial (Table 3)",
    "agentdojo": "AgentDojo official state effects (§3.3)",
    "toolsandbox": "ToolSandbox official state effects (§3.3)",
    "candidate-order": "Candidate ordering and request-check replay (§§4.1 and 5.2)",
    "response-interface": "Required and clarification conditions (Appendix B.2)",
    "results": "Recompute headline results from the released outcome tables",
}


def main():
    config = json.loads((ROOT / "configs" / "experiments.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", nargs="?", choices=DESCRIPTIONS, help="omit to list experiments")
    parser.add_argument("--stage", choices=("setup", "prepare", "check", "serve", "generate", "execute", "analyze"),
                        help="run only this stage; omit to show the plan")
    parser.add_argument("--model", choices=config["models"], help="select one model for serving, generation, or replay")
    parser.add_argument("--runs", type=Path, default=EXPERIMENTS / "runs", help="directory containing inputs and run outputs")
    parser.add_argument("--api-base", default=API_BASE, help="vLLM endpoint for Retail tool-call experiments")
    parser.add_argument("--commands", action="store_true", help="include exact shell commands in the plan")
    parser.add_argument("--dry-run", action="store_true", help="show the selected stage without executing it")
    args = parser.parse_args()
    experiment = args.experiment
    if not experiment:
        if args.stage or args.model:
            parser.error("select an experiment first")
        for key, description in DESCRIPTIONS.items():
            print(f"{key:20} {description}")
        return
    if experiment == "results":
        if args.stage or args.model:
            parser.error("results takes no stage or model")
        subprocess.run([sys.executable, str(ROOT / "analysis" / "summarize.py")], check=True)
        return

    if args.model and experiment != "factorial" and args.model not in PRIMARY_MODELS:
        parser.error("this experiment uses llama31_8b and qwen3_14b")
    if args.model and args.stage not in (None, "generate", "execute", "serve"):
        parser.error("--model applies to serving, generation, or per-model execution")
    if args.stage in {"serve", "generate"} and experiment in {"figure2", "candidate-order", "response-interface"} and not args.model:
        parser.error("choose the model served by the endpoint with --model")
    if args.model and args.stage == "execute" and experiment == "factorial":
        parser.error("factorial execution aggregates all five models")

    workflow = Workflow(args, config)
    if args.stage == "setup":
        benchmark = experiment if experiment in {"agentdojo", "toolsandbox"} else "tau2"
        try:
            workflow.setup(benchmark)
        except ValueError as error:
            parser.error(str(error))
    elif experiment == "primary":
        workflow.primary()
    elif experiment == "factorial":
        workflow.factorial()
    elif experiment in {"agentdojo", "toolsandbox"}:
        workflow.benchmark(experiment)
    else:
        workflow.retail_server(experiment)

    selected = [step for step in workflow.steps if not args.stage or step.stage == args.stage]
    if not selected:
        parser.error(f"{experiment} has no {args.stage} stage")
    if not args.stage or args.dry_run:
        print(DESCRIPTIONS[experiment])
        if args.commands:
            print(f"Working directory: {EXPERIMENTS}")
        for step in selected:
            print(f"[{step.stage}] {step.description}")
            if args.commands:
                print(f"  {step.display()}")
        return

    if args.stage in {"serve", "generate"}:
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    for step in selected:
        print(f"[{step.stage}] {step.description}", file=sys.stderr, flush=True)
        if step.report:
            output = subprocess.check_output(step.command, cwd=EXPERIMENTS)
            step.report.parent.mkdir(parents=True, exist_ok=True)
            step.report.write_bytes(output)
            print(step.report)
        else:
            subprocess.run(step.command, cwd=EXPERIMENTS, check=True)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        raise SystemExit(error.returncode)
    except FileNotFoundError as error:
        raise SystemExit(str(error))
