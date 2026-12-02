import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from aggregate_results import read_csv
from benchmark_config import DATASET_SPECS, get_dataset_spec
from benchmark_metrics import METHOD_ORDER


PROJECT_ROOT = Path(__file__).resolve().parent


def parse_seeds(value):
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if not seeds:
        raise argparse.ArgumentTypeError("At least one seed is required")
    if len(seeds) != len(set(seeds)):
        raise argparse.ArgumentTypeError("Seeds must be unique")
    return seeds


def tail_text(path, limit=80):
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except FileNotFoundError:
        return ""
    return "\n".join(lines[-limit:])


def run_stage(
    name, script, script_args, logs_dir, marker_dir, env, resume,
    required_paths=(), reuse_existing=False,
):
    logs_dir.mkdir(parents=True, exist_ok=True)
    marker_dir.mkdir(parents=True, exist_ok=True)
    marker = marker_dir / f"{name}.json"
    if resume and marker.is_file():
        print(f"[suite] skip completed stage: {name}", flush=True)
        return
    if (
        resume
        and reuse_existing
        and required_paths
        and all(path.is_file() and path.stat().st_size > 0 for path in required_paths)
    ):
        marker.write_text(
            json.dumps({
                "stage": name,
                "reused_existing": True,
                "required_paths": [str(path) for path in required_paths],
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"[suite] reuse existing checkpoint for stage: {name}",
            flush=True,
        )
        return

    log_path = logs_dir / f"{name}.log"
    command = [sys.executable, str(PROJECT_ROOT / script), *script_args]
    print(f"[suite] start {name}", flush=True)
    print(f"[suite] log {log_path}", flush=True)
    start = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write(
            f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] "
            f"{' '.join(command)}\n"
        )
        log.flush()
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if result.returncode != 0:
        print(tail_text(log_path), flush=True)
        raise RuntimeError(
            f"Stage {name} failed with exit code {result.returncode}"
        )
    elapsed = time.time() - start
    marker.write_text(
        json.dumps({
            "stage": name,
            "command": command,
            "elapsed_seconds": elapsed,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"[suite] finish {name} in {elapsed / 60.0:.1f} min", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_SPECS), default="nyuv2"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--seeds", required=True, type=parse_seeds)
    parser.add_argument(
        "--split_manifest", default=None,
        help=(
            "Optional split JSON. If omitted, NYUv2 uses the checked-in seed-0 "
            "manifest and other datasets use output_root/calibration_split.json."
        ),
    )
    parser.add_argument("--split_seed", type=int, default=0)
    parser.add_argument("--calibration_fraction", type=float, default=0.10)
    parser.add_argument("--init_encoder", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--distill_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--distill_lr", type=float, default=1e-3)
    parser.add_argument("--encoder_distill_lr", type=float, default=1e-4)
    parser.add_argument("--intermediate_weight", type=float, default=0.2)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--val_every", type=int, default=10)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device", choices=["cpu", "mps", "cuda", "auto"], default="cuda"
    )
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument(
        "--gpu_memory_fraction", type=float, default=0.90,
        help="Fraction of the selected NVIDIA GPU's memory allowed by PyTorch."
    )
    parser.add_argument(
        "--image_normalization",
        choices=["imagenet", "none"],
        default="imagenet",
    )
    parser.add_argument(
        "--image_size", type=int, default=512,
        help="Square input size for raw PASCAL-Context; ignored by NYUv2."
    )
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--reuse_existing_checkpoints",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Treat an existing stage output as complete even if its completion "
            "marker is absent."
        ),
    )
    parser.add_argument(
        "--dry_run", action=argparse.BooleanOptionalAction, default=False
    )
    args = parser.parse_args()

    spec = get_dataset_spec(args.dataset)
    tasks = list(spec.tasks)
    if args.epochs < 1 or args.distill_epochs < 1:
        parser.error("Epoch budgets must be positive")
    if args.val_every < 1:
        parser.error("--val_every must be positive")
    if not 0.0 < args.calibration_fraction < 0.5:
        parser.error("--calibration_fraction must be between 0 and 0.5")

    data_root = Path(args.data_root).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    if args.split_manifest:
        split_manifest = Path(args.split_manifest).expanduser().resolve()
    elif args.dataset == "nyuv2":
        split_manifest = (PROJECT_ROOT / "splits/nyuv2_seed0_10pct.json").resolve()
    else:
        split_manifest = output_root / "calibration_split.json"

    if not args.dry_run:
        if not data_root.is_dir():
            parser.error(f"Data root does not exist: {data_root}")
        output_root.mkdir(parents=True, exist_ok=True)
        if not split_manifest.is_file():
            split_manifest.parent.mkdir(parents=True, exist_ok=True)
            split_command = [
                sys.executable,
                str(PROJECT_ROOT / "make_calibration_split.py"),
                "--dataset", args.dataset,
                "--data_root", str(data_root),
                "--out", str(split_manifest),
                "--fraction", str(args.calibration_fraction),
                "--seed", str(args.split_seed),
            ]
            print(
                f"[suite] create split manifest: {' '.join(split_command)}",
                flush=True,
            )
            subprocess.run(split_command, cwd=PROJECT_ROOT, check=True)
        if not split_manifest.is_file():
            parser.error(f"Split manifest was not created: {split_manifest}")

    manifest = {
        "dataset": spec.display_name,
        "dataset_key": spec.key,
        "data_root": str(data_root),
        "split_manifest": str(split_manifest),
        "split_seed": args.split_seed,
        "calibration_fraction": args.calibration_fraction,
        "seeds": args.seeds,
        "seed_selection": "randomly sampled from 1..9999 with secrets.SystemRandom",
        "epochs": args.epochs,
        "distill_epochs": args.distill_epochs,
        "tasks": tasks,
        "task_channels": dict(spec.task_channels),
        "primary_metrics": list(spec.primary_metrics),
        "methods": list(METHOD_ORDER),
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "distill_learning_rate": args.distill_lr,
        "encoder_distill_learning_rate": args.encoder_distill_lr,
        "device": args.device,
        "amp": args.amp,
        "amp_dtype": "float16" if args.amp else None,
        "gpu_memory_fraction": args.gpu_memory_fraction,
        "reuse_existing_checkpoints": args.reuse_existing_checkpoints,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "distillation_protocol": (
            "No calibration labels and no BN recalibration; output KD for "
            "EncoderAvg+OutputKD, and layer3/layer4 feature KD plus output "
            "KD for EncoderAvg+IntermediateKD+OutputKD."
        ),
    }
    if not args.dry_run:
        (output_root / "experiment_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1",
        "PYTORCH_ENABLE_MPS_FALLBACK": "1",
        "PYTORCH_CUDA_ALLOC_CONF": env.get(
            "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
        ),
        "OMP_NUM_THREADS": str(args.cpu_threads),
        "MKL_NUM_THREADS": str(args.cpu_threads),
        "OPENBLAS_NUM_THREADS": str(args.cpu_threads),
        "NUMEXPR_NUM_THREADS": str(args.cpu_threads),
    })
    amp_flag = "--amp" if args.amp else "--no-amp"

    common_train = [
        "--dataset", args.dataset,
        "--data_root", str(data_root),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--workers", str(args.workers),
        "--device", args.device,
        "--cpu_threads", str(args.cpu_threads),
        "--gpu_memory_fraction", str(args.gpu_memory_fraction),
        "--image_normalization", args.image_normalization,
        "--image_size", str(args.image_size),
        "--val_every", str(args.val_every),
        "--lr", str(args.lr),
        "--weight_decay", str(args.weight_decay),
        "--split_manifest", str(split_manifest),
        amp_flag,
    ]

    for seed in args.seeds:
        seed_dir = output_root / f"seed_{seed}"
        logs_dir = seed_dir / "logs"
        marker_dir = seed_dir / ".completed"
        if not args.dry_run:
            logs_dir.mkdir(parents=True, exist_ok=True)
            marker_dir.mkdir(parents=True, exist_ok=True)
            seed_dir.mkdir(parents=True, exist_ok=True)

        if args.init_encoder:
            source = Path(args.init_encoder).expanduser().resolve()
            if not source.is_file():
                parser.error(f"Initial encoder does not exist: {source}")
            destination = seed_dir / "init_encoder.pth"
            if not args.dry_run and not destination.exists():
                shutil.copy2(source, destination)

        seed_common = [
            *common_train,
            "--out_dir", str(seed_dir),
            "--seed", str(seed),
        ]
        stage_outputs = {}
        stages = []
        for index, task in enumerate(tasks, start=1):
            stage_name = f"{index:02d}_stl_{task}"
            stage_outputs[stage_name] = [
                seed_dir / ("stl_" + task) / "best.pth",
            ]
            stages.append((
                stage_name,
                "train.py",
                ["--mode", "stl", "--task", task, *seed_common],
            ))

        mtl_stage = f"{len(tasks) + 1:02d}_mtl"
        stage_outputs[mtl_stage] = [seed_dir / "mtl" / "best.pth"]
        stages.append((
            mtl_stage,
            "train.py",
            ["--mode", "mtl", *seed_common],
        ))

        average_stage = f"{len(tasks) + 2:02d}_encoder_average"
        stage_outputs[average_stage] = [seed_dir / "merged_average.pth"]
        stages.append((
            average_stage,
            "merge_average.py",
            [
                "--dataset", args.dataset,
                "--run_dir", str(seed_dir),
                "--out", str(seed_dir / "merged_average.pth"),
            ],
        ))

        zero_supervision_args = []
        supervision_flags = {
            "segmentation": "--seg_sup_weight",
            "human_parts": "--human_parts_sup_weight",
            "depth": "--depth_sup_weight",
            "normal": "--normal_sup_weight",
            "saliency": "--saliency_sup_weight",
            "edge": "--edge_sup_weight",
        }
        for task in tasks:
            zero_supervision_args.extend([supervision_flags[task], "0"])

        output_stage = f"{len(tasks) + 3:02d}_output_distillation"
        stage_outputs[output_stage] = [
            seed_dir / "merged_output_distilled.pth"
        ]
        stages.append((
            output_stage,
            "distill_heads.py",
            [
                "--dataset", args.dataset,
                "--data_root", str(data_root),
                "--run_dir", str(seed_dir),
                "--split_manifest", str(split_manifest),
                "--merged", str(seed_dir / "merged_average.pth"),
                "--out", str(seed_dir / "merged_output_distilled.pth"),
                "--epochs", str(args.distill_epochs),
                "--batch_size", str(args.batch_size),
                "--lr", str(args.distill_lr),
                "--weight_decay", str(args.weight_decay),
                "--train_scope", "heads",
                "--no-recalibrate_bn",
                *zero_supervision_args,
                "--method_name",
                "encoder_average_output_distillation",
                "--workers", str(args.workers),
                "--device", args.device,
                "--cpu_threads", str(args.cpu_threads),
                "--gpu_memory_fraction", str(args.gpu_memory_fraction),
                "--image_normalization", args.image_normalization,
                "--image_size", str(args.image_size),
                "--seed", str(seed),
                "--val_every", str(args.val_every),
                amp_flag,
            ],
        ))

        intermediate_stage = (
            f"{len(tasks) + 4:02d}_intermediate_output_distillation"
        )
        stage_outputs[intermediate_stage] = [
            seed_dir / "merged_intermediate_distilled.pth"
        ]
        stages.append((
            intermediate_stage,
            "distill_heads.py",
            [
                "--dataset", args.dataset,
                "--data_root", str(data_root),
                "--run_dir", str(seed_dir),
                "--split_manifest", str(split_manifest),
                "--merged", str(seed_dir / "merged_average.pth"),
                "--out",
                str(seed_dir / "merged_intermediate_distilled.pth"),
                "--epochs", str(args.distill_epochs),
                "--batch_size", str(args.batch_size),
                "--lr", str(args.distill_lr),
                "--weight_decay", str(args.weight_decay),
                "--train_scope", "encoder_heads",
                "--encoder_layers", "layer3,layer4",
                "--encoder_lr", str(args.encoder_distill_lr),
                "--intermediate_weight", str(args.intermediate_weight),
                "--no-recalibrate_bn",
                *zero_supervision_args,
                "--method_name",
                "encoder_average_intermediate_output_distillation",
                "--workers", str(args.workers),
                "--device", args.device,
                "--cpu_threads", str(args.cpu_threads),
                "--gpu_memory_fraction", str(args.gpu_memory_fraction),
                "--image_normalization", args.image_normalization,
                "--image_size", str(args.image_size),
                "--seed", str(seed),
                "--val_every", str(args.val_every),
                amp_flag,
            ],
        ))

        evaluation_stage = f"{len(tasks) + 5:02d}_evaluate_five_methods"
        stage_outputs[evaluation_stage] = [
            seed_dir / "benchmark_results.csv"
        ]
        stages.append((
            evaluation_stage,
            "evaluate.py",
            [
                "--dataset", args.dataset,
                "--data_root", str(data_root),
                "--run_dir", str(seed_dir),
                "--merged", str(seed_dir / "merged_average.pth"),
                "--output_distilled",
                str(seed_dir / "merged_output_distilled.pth"),
                "--intermediate_distilled",
                str(seed_dir / "merged_intermediate_distilled.pth"),
                "--batch_size", str(args.eval_batch_size),
                "--workers", str(args.workers),
                "--device", args.device,
                "--cpu_threads", str(args.cpu_threads),
                "--gpu_memory_fraction", str(args.gpu_memory_fraction),
                "--image_normalization", args.image_normalization,
                "--image_size", str(args.image_size),
                amp_flag,
                "--seed", str(seed),
                "--csv", str(seed_dir / "benchmark_results.csv"),
                "--task_csv",
                str(seed_dir / "benchmark_task_results.csv"),
            ],
        ))

        for stage_name, script, stage_args in stages:
            if args.dry_run:
                print(
                    f"[suite] dry run {seed}/{stage_name}: "
                    f"{script} {' '.join(stage_args)}"
                )
                continue
            run_stage(
                stage_name,
                script,
                stage_args,
                logs_dir,
                marker_dir,
                env,
                args.resume,
                required_paths=stage_outputs.get(stage_name, ()),
                reuse_existing=args.reuse_existing_checkpoints,
            )

    if args.dry_run:
        return

    for seed in args.seeds:
        result_path = output_root / f"seed_{seed}" / "benchmark_results.csv"
        result = read_csv(result_path, dataset=args.dataset)
        missing = set(METHOD_ORDER) - set(result)
        if missing:
            raise RuntimeError(
                f"Seed {seed} result is missing methods: {sorted(missing)}"
            )

    aggregate_args = [
        "--dataset", args.dataset,
        "--run_root", str(output_root),
        "--seeds", ",".join(str(seed) for seed in args.seeds),
        "--epochs", str(args.epochs),
    ]
    run_stage(
        f"{len(tasks) + 6:02d}_aggregate_results",
        "aggregate_results.py",
        aggregate_args,
        output_root / "logs",
        output_root / ".completed",
        env,
        args.resume,
    )
    print(
        f"[suite] complete: {output_root / 'three_seed_report.md'}",
        flush=True,
    )


if __name__ == "__main__":
    main()
