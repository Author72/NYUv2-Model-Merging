import argparse
import csv
import gc
import os

import torch
from torch.utils.data import DataLoader

from benchmark_config import DATASET_SPECS, get_dataset_spec
from benchmark_metrics import METHOD_ORDER, delta_m_pct
from dataset_registry import make_dataset
from models import MultiTaskModel
from runtime import (
    configure_device,
    device_memory_gb,
    release_accelerator_cache,
    shutdown_loader,
)
from train import evaluate


def load_model(path, dataset, tasks, task_channels, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_tasks = checkpoint.get("tasks")
    if checkpoint_tasks != tasks:
        raise RuntimeError(
            f"{path} task list {checkpoint_tasks} does not match {tasks}"
        )
    checkpoint_dataset = checkpoint.get("dataset")
    if checkpoint_dataset not in (None, dataset):
        raise RuntimeError(
            f"{path} belongs to dataset={checkpoint_dataset}, not {dataset}"
        )
    model = MultiTaskModel(
        tasks,
        pretrained_encoder=False,
        task_channels=task_channels,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.to(device), checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", choices=sorted(DATASET_SPECS), default="nyuv2"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--mode", choices=["all"], default="all")
    parser.add_argument("--run_dir", default="./runs")
    parser.add_argument("--merged", default="./runs/merged_average.pth")
    parser.add_argument("--distilled", default=None)
    parser.add_argument("--output_distilled", default=None)
    parser.add_argument("--intermediate_distilled", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--device", choices=["cpu", "mps", "cuda", "auto"], default="cuda"
    )
    parser.add_argument("--cpu_threads", type=int, default=8)
    parser.add_argument(
        "--gpu_memory_fraction", type=float, default=0.90,
        help="PyTorch CUDA allocator cap; ignored on CPU and MPS."
    )
    parser.add_argument(
        "--image_normalization", choices=["imagenet", "none"],
        default="imagenet",
        help="Must match the normalization used during training."
    )
    parser.add_argument("--image_size", type=int, default=512)
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True,
        help="Use FP16 autocast on CUDA or MPS."
    )
    parser.add_argument("--csv", default="./runs/benchmark_results.csv")
    parser.add_argument(
        "--task_csv", default=None,
        help="Optional diagnostic CSV with one row per method and task."
    )
    args = parser.parse_args()

    spec = get_dataset_spec(args.dataset)
    tasks = list(spec.tasks)
    task_channels = spec.task_channels
    primary_metrics = spec.primary_metrics
    device = configure_device(
        args.device, args.cpu_threads, args.gpu_memory_fraction
    )
    use_amp = args.amp and device.type in ("cuda", "mps")
    print(
        f"[resource] device={device}; dataset={args.dataset}; "
        f"tasks={tasks}; threads={args.cpu_threads}; "
        f"batch_size={args.batch_size}; workers={args.workers}; amp={use_amp}"
    )
    dataset = make_dataset(
        args.dataset,
        args.data_root,
        "val",
        image_normalization=args.image_normalization,
        image_size=args.image_size,
        tasks=tasks,
    )
    loader_options = {}
    if args.workers > 0:
        loader_options = {
            "prefetch_factor": 4,
            "persistent_workers": True,
        }
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        **loader_options,
    )

    method_rows = []
    task_rows = []

    def add_method_metrics(method, metrics):
        method_rows.append({
            "method": method,
            "task": "all",
            "seed": args.seed,
            **{metric: metrics[metric] for metric in primary_metrics},
        })

    def evaluate_checkpoint(path, evaluated_tasks, method_name):
        model, _ = load_model(
            path, args.dataset, evaluated_tasks, task_channels, device
        )
        metrics = evaluate(
            model, loader, evaluated_tasks, device, use_amp=use_amp
        )
        for task in evaluated_tasks:
            task_rows.append({
                "method": method_name,
                "task": task,
                "seed": args.seed,
                **metrics,
            })
        del model
        gc.collect()
        release_accelerator_cache(device)
        return metrics

    # STL: one independently trained expert per task.
    stl_method_metrics = {}
    for task in tasks:
        path = os.path.join(args.run_dir, "stl_" + task, "best.pth")
        metrics = evaluate_checkpoint(path, [task], "STL")
        stl_method_metrics.update({
            metric: metrics[metric]
            for metric in primary_metrics
            if metric in metrics
        })
        print("STL", task, metrics)
    missing_stl = set(primary_metrics) - set(stl_method_metrics)
    if missing_stl:
        raise RuntimeError(f"Missing STL baseline metrics: {sorted(missing_stl)}")
    add_method_metrics("STL", stl_method_metrics)

    def evaluate_main_method(method, path):
        metrics = evaluate_checkpoint(path, tasks, method)
        add_method_metrics(method, metrics)
        print(method, metrics)

    evaluate_main_method(
        "MTL", os.path.join(args.run_dir, "mtl", "best.pth")
    )
    evaluate_main_method("EncoderAvg", args.merged)

    # This optional diagnostic is the supervised head-distillation baseline and
    # is not one of the five final methods.
    if args.distilled:
        evaluate_checkpoint(args.distilled, tasks, "EncoderAvg+KD")

    if args.output_distilled:
        evaluate_main_method(
            "EncoderAvg+OutputKD", args.output_distilled
        )

    if args.intermediate_distilled:
        evaluate_main_method(
            "EncoderAvg+IntermediateKD+OutputKD",
            args.intermediate_distilled,
        )

    stl_metrics = next(
        row for row in method_rows if row["method"] == "STL"
    )
    for row in method_rows:
        row["delta_m_pct"] = delta_m_pct(
            row,
            stl_metrics,
            metric_names=primary_metrics,
            directions=spec.metric_directions,
        )

    present_methods = [row["method"] for row in method_rows]
    method_rows.sort(key=lambda row: METHOD_ORDER.index(row["method"]))
    os.makedirs(os.path.dirname(os.path.abspath(args.csv)), exist_ok=True)
    columns = ["method", "task", "seed", *primary_metrics, "delta_m_pct"]
    with open(args.csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(method_rows)

    task_csv_path = args.task_csv or os.path.join(
        os.path.dirname(os.path.abspath(args.csv)),
        "benchmark_task_results.csv",
    )
    task_columns = sorted({key for row in task_rows for key in row})
    with open(task_csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=task_columns)
        writer.writeheader()
        writer.writerows(task_rows)

    shutdown_loader(loader)
    allocated, driver = device_memory_gb(device)
    print(
        f"[resource] final device memory: allocated={allocated:.2f} GB; "
        f"driver={driver:.2f} GB"
    )
    print(f"Evaluated methods: {', '.join(present_methods)}")
    print(
        "delta_m_pct = mean relative improvement over STL across the primary "
        "metrics; positive values are better."
    )
    print(f"Saved benchmark CSV: {args.csv}")
    print(f"Saved per-task diagnostic CSV: {task_csv_path}")


if __name__ == "__main__":
    main()
