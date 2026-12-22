"""`suc` command-line entry point."""

from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="suc")
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("bench", help="run a Phase 0 baseline benchmark from a YAML config")
    bench.add_argument("config")
    analyze = sub.add_parser("analyze", help="run the Phase 1 weight-structure analysis from a YAML config")
    analyze.add_argument("config")
    spectra = sub.add_parser("analyze-spectra", help="LittleBit L0: singular spectra, decay exponent and low-rank "
                                                     "binary break-even of every eligible linear (or a synthetic run)")
    spectra.add_argument("config")
    lrb = sub.add_parser("analyze-lrb", help="LittleBit L1: per-tensor survey (rel. MSE / substitution KL) or encode "
                                             "timing of the low-rank binary codec lrb")
    lrb.add_argument("config")
    qat = sub.add_parser("build-qat-corpus", help="LittleBit L2: build (or resume) the disjoint QAT token corpus "
                                                  "(CPU only)")
    qat.add_argument("config")
    dev = sub.add_parser("eval-domains", help="QAT v2: per-domain PPL / KL / top-1 of a model vs its BF16 reference "
                                              "on the held-out per-domain eval set (reference targets on disk)")
    dev.add_argument("config")
    lqat = sub.add_parser("qat", help="LittleBit L2: block-streamed latent QAT (+ e2e KL) of a model, resumable")
    lqat.add_argument("config")
    lqat.add_argument("--init-only", action="store_true", help="only precompute the lrb init cache (CPU device)")
    calibrate = sub.add_parser("calibrate", help="run Phase 2 calibration and sensitivity from a YAML config")
    calibrate.add_argument("config")
    quantize = sub.add_parser("quantize", help="quality track: encode a model with each codec and evaluate it")
    quantize.add_argument("config")
    allocate = sub.add_parser("allocate", help="Phase 7: Fisher-guided greedy allocation, validated on the full model")
    allocate.add_argument("config")
    compress = sub.add_parser("compress", help="unattended pipeline: HF checkpoint -> SUC1 file + quality report "
                                               "(resumable; rerun the same config to continue)")
    compress.add_argument("config")
    ev = sub.add_parser("eval", help="answer a test suite with SUC1 (C++ / Python) and reference systems, grade it "
                                     "and compare with a reference system (JSON + markdown)")
    ev.add_argument("config", nargs="?")
    ev.add_argument("--regrade", metavar="RESULT_JSON", help="re-grade a stored suc eval result (no model)")
    perf = sub.add_parser("perf", help="prefill / TTFT / decode speed and memory of several systems in one session "
                                       "(JSON + markdown)")
    perf.add_argument("config")
    perf.add_argument("--compare-to", metavar="RESULT_JSON", help="previous suc perf result to compare row by row")
    queue = sub.add_parser("queue", help="unattended multi-model queue: HF check -> disk space -> download -> verify "
                                         "-> suc compress -> report, resumable (docs/queue.md)")
    queue.add_argument("queue_file")
    queue.add_argument("--once", action="store_true", help="exit when only models awaiting a decision remain")
    queue.add_argument("--dry-run", action="store_true", help="HF check + space estimate + config per model, no download")
    queue.add_argument("--status", action="store_true", help="print SUMMARY.md of the queue")
    queue.add_argument("--stop", action="store_true", help="SIGTERM the running orchestrator of this queue")
    repack = sub.add_parser("repack", help="rewrite a SUC1 file with its raw lookup tables (qwen4_exp n-gram shards) "
                                           "as row-wise affine; every other tensor copied byte for byte")
    repack.add_argument("source")
    repack.add_argument("output")
    repack.add_argument("--bits", type=int, default=4, choices=(2, 4, 8))
    repack.add_argument("--scale-dtype", default="f16", choices=("f16", "bf16"))
    repack.add_argument("--no-verify", action="store_true", help="skip the checksum / byte-identity / row checks")
    repack.add_argument("--output-dir", default="experiments/results", help="where the result JSON is written")
    gen = sub.add_parser("generate", help="greedy generation from a SUC1 file (Python/MLX runtime) with load time, "
                                          "memory and speed")
    gen.add_argument("file")
    gen.add_argument("--prompt")
    gen.add_argument("--tokens", help="comma-separated prompt token ids (no tokenizer needed)")
    gen.add_argument("--steps", type=int, default=32)
    gen.add_argument("--tokenizer", help="tokenizer directory or HF id (default: the model named in the file)")
    gen.add_argument("--chat", action="store_true", help="wrap the prompt in the chat template")
    gen.add_argument("--decoded-head", action="store_true",
                     help="decode an affine embedding / LM head to the model dtype instead of running from codes")
    gen.add_argument("--separate", action="store_true", help="one module per projection (no grouping / fusion)")
    gen.add_argument("--expert-budget", type=float, default=None,
                     help="stream the routed experts from the file through an expert cache of this many bytes "
                          "(suc.runtime.expert_streaming; e.g. 100e9)")
    gen.add_argument("--hot-experts", default="auto",
                     help="hot_experts.json of the compress run to pin (default: the one next to the SUC1 file)")
    gen.add_argument("--json", dest="json_out")
    args = parser.parse_args(argv)

    if args.command == "bench":
        from suc.cli.bench import run

        print(run(args.config))
    elif args.command == "analyze":
        from suc.analysis.weights import run_analysis

        for path in run_analysis(args.config):
            print(path)
    elif args.command == "analyze-spectra":
        from suc.analysis.spectra import run_spectra

        print(run_spectra(args.config))
    elif args.command == "analyze-lrb":
        from suc.analysis.lrb_survey import run_lrb

        print(run_lrb(args.config))
    elif args.command == "build-qat-corpus":
        from suc.data.qat_corpus import run_qat_corpus

        print(run_qat_corpus(args.config))
    elif args.command == "eval-domains":
        from suc.evaluation.domain_eval import run_domain_eval

        print(run_domain_eval(args.config))
    elif args.command == "qat":
        from suc.quant.qat_run import run_latent_qat

        print(run_latent_qat(args.config, init_only=args.init_only))
    elif args.command == "calibrate":
        from suc.analysis.calibrate import run_calibration

        print(run_calibration(args.config))
    elif args.command == "quantize":
        from suc.quant.run import run_quantize

        print(run_quantize(args.config))
    elif args.command == "allocate":
        from suc.allocation.run import run_allocate

        print(run_allocate(args.config))
    elif args.command == "compress":
        from suc.pipeline.compress import run_compress

        print(run_compress(args.config))
    elif args.command == "eval":
        if args.regrade:
            from suc.cli.eval import regrade

            raise SystemExit(regrade(args.regrade))
        if not args.config:
            parser.error("suc eval: a config (or --regrade RESULT_JSON) is required")
        from suc.cli.eval import run as run_eval

        print(run_eval(args.config))
    elif args.command == "perf":
        from suc.cli.perf import run as run_perf

        print(run_perf(args.config, compare_to=args.compare_to))
    elif args.command == "repack":
        from suc.io.repack import repack_cli

        print(repack_cli(args.source, args.output, bits=args.bits, scale_dtype=args.scale_dtype,
                         verify=not args.no_verify, output_dir=args.output_dir))
    elif args.command == "generate":
        import json

        from suc.cli.generate import run as run_generate

        rec = run_generate(args.file, prompt=args.prompt, tokens=args.tokens, steps=args.steps,
                           tokenizer=args.tokenizer, affine_modules=not args.decoded_head, group=not args.separate,
                           chat=args.chat, json_out=args.json_out, expert_budget=args.expert_budget,
                           hot_experts=None if args.hot_experts == "none" else args.hot_experts)
        print(json.dumps(rec, indent=2, sort_keys=True))
    elif args.command == "queue":
        from suc.orchestrate.cli import main as run_queue

        raise SystemExit(run_queue(args.queue_file, once=args.once, dry=args.dry_run, show_status=args.status,
                                   stop=args.stop))


if __name__ == "__main__":
    main()
