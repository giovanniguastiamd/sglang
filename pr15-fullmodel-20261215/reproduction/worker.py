"""One finite TP1 full-model run; probe and timing use separate processes.

Only the native benchmark measurement routine performs timing. Probe timings
are deliberately discarded. No process/container termination is implemented.
"""
import argparse
import collections
import dataclasses
import functools
import hashlib
import importlib.metadata
import inspect
import json
import os
import sys
from pathlib import Path

from hc_parity_observer import HCParityObserver

from common import check_checkout, digest, read_json, selected, validate_plan, write_json


def resolved_graph_config(config):
    """Export effective fields; config.to_dict() intentionally omits defaults."""
    return dataclasses.asdict(config)


def capture_size(original_capture, instance, args, kwargs):
    bound = inspect.signature(original_capture).bind(instance, *args, **kwargs)
    return int(bound.arguments["size"])


def validate_capture_api(original_capture):
    # Exercise the actual imported signature before any model weights are loaded.
    sentinel = object()
    signature = inspect.signature(original_capture)
    for size in (1, 64, 65, 128):
        assert capture_size(original_capture, sentinel, (size, sentinel), {}) == size
        assert capture_size(original_capture, sentinel, (),
                            {"size": size, "forward": sentinel}) == size
    return {"capture_signature": str(signature), "positional_and_keyword_sizes": [1, 64, 65, 128]}


def run(args):
    plan = validate_plan(read_json(args.plan))
    root = Path(args.plan).resolve().parent
    manifest = read_json(root / "source_manifest.json")
    checkout = check_checkout(args.checkout, args.arm, manifest)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(checkout / "python"))
    # Import only after CPU checks and argument parsing.
    import numpy as np
    import torch
    from sglang.benchmark import model_batch as bm
    from sglang.kernels.ops.gemm import hc_fused_flydsl as hc
    from sglang.srt.arg_groups.model_override_base import resolving_view
    from sglang.srt.runtime_context import get_exec

    if torch.cuda.device_count() != 1:
        raise ValueError("Expose exactly one exclusively assigned MI355X")
    props = torch.cuda.get_device_properties(0)
    if "MI355" not in props.name or "gfx950" not in str(getattr(props, "gcnArchName", "")):
        raise ValueError("Expected MI355X/gfx950")
    actual_uuid = str(getattr(props, "uuid", ""))
    # ROCm releases expose UUID differently; require the same representation in
    # the runtime contract, verified from the assigned physical GPU beforehand.
    if not actual_uuid or actual_uuid != plan["runtime"]["gpu_uuid"]:
        raise ValueError(f"Same-process GPU identity mismatch: {actual_uuid!r}")
    source_paths = [Path(inspect.getfile(x)).resolve() for x in (bm, hc)]
    for source in source_paths:
        if not source.is_relative_to(checkout):
            raise ValueError(f"Imported installed engine instead of checkout: {source}")
    torch.manual_seed(plan["seed"])
    np.random.seed(plan["seed"])
    torch.cuda.manual_seed_all(plan["seed"])
    state = {
        "schema": 1, "state": "starting", "mode": args.mode,
        "arm": args.arm, "round": args.round, "position": args.position,
        "plan_sha256": digest(args.plan), "base_sha": plan["base_sha"],
        "model_revision": plan["model_revision"], "samples": [],
        "inputs": {}, "outputs": [], "hc_captures": [], "forwards": [],
        "runtime": {"torch": torch.__version__, "hip": torch.version.hip,
                    "gpu": props.name, "arch": str(props.gcnArchName),
                    "gpu_uuid": actual_uuid, "image_digest": plan["runtime"]["image_digest"],
                    "environment": {k: os.environ.get(k) for k in plan["fixed_environment"]}},
        "source_hashes": {str(p.relative_to(checkout)): digest(p) for p in source_paths},
    }
    relevant = {k: v for k, v in os.environ.items()
                if k.startswith(("SGLANG_", "AITER_", "TORCH_", "PYTORCH_", "HIP_", "ROCR_", "CUDA_"))
                or k in ("GPU_ARCHS", "OMP_NUM_THREADS")}
    relevant.pop("TORCH_EXTENSIONS_DIR", None)  # per-process writable cache
    # Hash values without publishing possible sensitive environment contents.
    state["runtime"]["relevant_environment_names"] = sorted(relevant)
    state["runtime"]["relevant_environment_sha256"] = hashlib.sha256(
        json.dumps(relevant, sort_keys=True).encode()).hexdigest()
    model_path = Path(plan["runtime"]["model_path"])
    state["runtime"]["model_metadata_hashes"] = {name: digest(model_path/name)
        for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json")
        if (model_path/name).is_file()}
    for package in ("aiter", "flydsl", "transformers", "numpy"):
        try:
            state["runtime"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            state["runtime"][package] = None
    context = {"purpose": "setup", "phase": "setup", "batch_size": None}
    captures = collections.Counter()

    def save():
        state["hc_captures"] = [dict(json.loads(k), count=v) for k, v in captures.items()]
        write_json(output / "result.json", state)

    def synthetic(bs, il, custom_inputs=None, output_len=16):
        values = np.random.default_rng(plan["seed"] + bs * 10000 + il).integers(
            0, 10000, size=(bs, il), dtype=np.int32
        ).tolist()
        state["inputs"][str(bs)] = hashlib.sha256(
            json.dumps(values, separators=(",", ":")).encode()
        ).hexdigest()
        return native_synthetic(bs, il, values, output_len)

    native_synthetic = bm.prepare_synthetic_inputs_for_latency_test
    bm.prepare_synthetic_inputs_for_latency_test = synthetic
    parity = HCParityObserver(context, output, state) if args.mode == "probe" and args.arm == "B" else None
    if args.mode == "probe":
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

        original_mix = hc.hc_fused_mix
        original_capture = DecodeCudaGraphRunner.capture_one_shape
        original_forward = ModelRunner.forward
        state["hook_api_validation"] = validate_capture_api(original_capture)
        save()

        @functools.wraps(original_capture)
        def capture_one_shape(self, *a, **kw):
            context["capture_bs"] = capture_size(original_capture, self, a, kw)
            if parity is not None: parity.begin_capture(context["capture_bs"])
            try:
                return original_capture(self, *a, **kw)
            finally:
                if parity is not None: parity.end_capture()
                context.pop("capture_bs", None)

        @functools.wraps(original_mix)
        def mix(h, weights, sumsq=None):
            capturing = bool(torch.cuda.is_current_stream_capturing())
            rows, k = map(int, h.shape)
            key = dict(context, rows=rows, k=k, rank=int(weights.r), ni=int(weights.ni),
                       dtype=str(h.dtype), provided_sumsq=sumsq is not None,
                       graph_capture=capturing,
                       selected=selected(rows, k, weights.r, weights.ni, str(h.dtype), sumsq is not None))
            if args.arm == "B":
                real_selection = list(hc._select_load_ahead(
                    rows, k, weights.r, weights.ni, h.dtype, sumsq is not None
                ))
                if real_selection != key["selected"]:
                    raise ValueError("Candidate selector differs from prepared contract")
            captures[json.dumps(key, sort_keys=True)] += 1
            result = original_mix(h, weights, sumsq)
            if parity is not None: parity.observe("mix", (h, sumsq), result, weights)
            return result

        @functools.wraps(original_forward)
        def forward(self, batch, *a, **kw):
            result = original_forward(self, batch, *a, **kw)
            if context["purpose"] == "measured":
                graph = getattr(self, "decode_cuda_graph_runner", None)
                state["forwards"].append(dict(
                    context, actual_batch=int(batch.batch_size),
                    is_decode=bool(batch.forward_mode.is_decode()),
                    used_graph=bool(result.can_run_graph),
                    replay_bucket=int(graph.bs) if graph is not None and result.can_run_graph else None,
                ))
            return result

        DecodeCudaGraphRunner.capture_one_shape = capture_one_shape
        hc.hc_fused_mix = mix
        ModelRunner.forward = forward

        if parity is not None:
            original_inject = hc.hc_apply_inject
            def inject(h, y, g):
                result = original_inject(h, y, g)
                parity.observe("inject", (h, y, g), result)
                return result
            hc.hc_apply_inject = inject


        def observe_phase(original, label):
            @functools.wraps(original)
            def observed(*a, **kw):
                context["phase"] = label
                result = original(*a, **kw)
                if context["purpose"] == "measured":
                    tokens = result[0].detach().cpu().tolist()
                    logits = result[1].detach().contiguous()
                    if not bool(torch.isfinite(logits).all()):
                        raise ValueError("Non-finite logits")
                    raw = logits.view(torch.uint8).cpu().numpy().tobytes()
                    state["outputs"].append(dict(context, tokens=tokens,
                        logits_sha256=hashlib.sha256(raw).hexdigest()))
                return result
            return observed

        bm.extend = observe_phase(bm.extend, "prefill")
        bm.decode = observe_phase(bm.decode, "decode")

    def latency(server_args, port_args, bench_args, gpu_id, tp_rank):
        cfg = resolving_view(server_args)
        runner, tokenizer, rank_print = bm._load_rank_model(
            server_args, port_args, gpu_id, tp_rank, set_cpu_affinity=False
        )
        native_runner = runner.torch_runner
        resolved_graph = resolved_graph_config(get_exec().graph.cuda_graph_config)
        state["resolved"] = {
            "graph": resolved_graph,
            "max_total_num_tokens": int(native_runner.max_total_num_tokens),
            "decode_graph_captured": bool(native_runner.decode_cuda_graph_captured),
            "decode_capture_bs": list(native_runner.decode_cuda_graph_capture_bs),
            "max_running_requests": int(cfg.max_running_requests),
            "tp_size": int(cfg.tp_size), "model_path": str(cfg.model_path),
            "quantization": str(cfg.quantization), "mamba_ssm_dtype": str(cfg.mamba_ssm_dtype),
        }
        if resolved_graph["decode"]["backend"] != "full" or not native_runner.decode_cuda_graph_captured:
            raise ValueError("Full decode graph was not captured")
        if native_runner.max_total_num_tokens < max(plan["batch_sizes"]) * (plan["input_len"] + plan["output_len"]):
            raise ValueError("Effective token capacity cannot hold every case")
        state["instance_ports"] = {"nccl_port": int(port_args.nccl_port)}
        state["state"] = "running"
        save()
        # Reverse the case order in alternating positions. Both arms see both
        # orders within each ABBA block, independently of the model RNG seed.
        batches = list(plan["batch_sizes"])
        if args.position % 2:
            batches.reverse()
        for bs in batches:
            repeats = 1 if args.mode == "probe" else plan["case_repeats"]
            for attempt in range(plan["case_warmups"] + repeats):
                purpose = "warmup" if attempt < plan["case_warmups"] else "measured"
                context.update(purpose=purpose, batch_size=bs, phase="prefill", repeat=attempt-plan["case_warmups"])
                reqs = synthetic(bs, plan["input_len"], output_len=plan["output_len"])
                compiled_before = len(hc._compiled)
                result = bm.latency_test_run_once(
                    bench_args, runner, rank_print, reqs, bs,
                    plan["input_len"], plan["output_len"], profile=False,
                )
                if result is None:
                    raise ValueError(f"Native benchmark skipped batch {bs}")
                compiled_after = len(hc._compiled)
                if purpose == "measured" and compiled_before != compiled_after:
                    raise ValueError(f"Late HC compilation during measured batch {bs}")
                if purpose == "measured" and args.mode == "performance":
                    state["samples"].append(dict(result, repeat=context["repeat"],
                                                 compiled_before=compiled_before, compiled_after=compiled_after))
                if purpose == "measured" and parity is not None:
                    parity.check_case(bs, state["forwards"])
                # After the native timer finished; probe data never enter samples.
                save()
        state["max_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
        state["max_reserved_bytes"] = int(torch.cuda.max_memory_reserved())

    bm.latency_test = latency
    native_args = [
        "--model-path", plan["runtime"]["model_path"], "--revision", plan["model_revision"],
        "--tp-size", "1", "--random-seed", str(plan["seed"]),
        "--mem-fraction-static", str(plan["mem_fraction_static"]),
        "--context-length", str(plan["context_length"]),
        "--max-total-tokens", str(plan["max_total_tokens"]),
        "--max-running-requests", str(plan["max_running_requests"]),
        "--cuda-graph-config", json.dumps(plan["cuda_graph_config"]),
        "--quantization", "quark", "--mamba-ssm-dtype", "bfloat16", "--trust-remote-code",
        "--batch-size", *map(str, plan["batch_sizes"]),
        "--input-len", str(plan["input_len"]), "--output-len", str(plan["output_len"]),
        "--result-filename", str(output / "native-unused.jsonl"),
    ]
    native_args += ["--max-mamba-cache-size", str(plan["max_mamba_cache_size"])]
    # PortArgs.init_new chooses a free NCCL port below the ephemeral range.
    state["native_arguments"] = native_args
    parser = argparse.ArgumentParser()
    bm.ServerArgs.add_cli_args(parser)
    bm.ModelBatchArgs.add_cli_args(parser)
    parsed = parser.parse_args(native_args)
    try:
        save()
        bm.main(bm.ServerArgs.from_cli_args(parsed), bm.ModelBatchArgs.from_cli_args(parsed))
        state["state"] = "complete"
    except BaseException as error:
        state.update(state="failed", error=repr(error))
        raise
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--checkout", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--arm", required=True, choices=["A", "B"])
    parser.add_argument("--mode", required=True, choices=["probe", "performance"])
    parser.add_argument("--round", type=int, default=-1)
    parser.add_argument("--position", type=int, default=0)
    run(parser.parse_args())
