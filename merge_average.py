import argparse
import os
import torch
from benchmark_config import DATASET_SPECS, get_dataset_spec
from models import MultiTaskModel

def load_checkpoint(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)

def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset", choices=sorted(DATASET_SPECS), default="nyuv2"
    )
    p.add_argument("--run_dir", default="./runs",
                   help="Directory containing stl_segmentation/best.pth etc.")
    p.add_argument("--out", default="./runs/merged_average.pth")
    args = p.parse_args()

    spec = get_dataset_spec(args.dataset)
    tasks = list(spec.tasks)
    ckpts = {}
    for task in tasks:
        path = os.path.join(args.run_dir, "stl_" + task, "best.pth")
        ckpts[task] = load_checkpoint(path)
        if ckpts[task].get("tasks") != [task]:
            raise RuntimeError(f"{path} is not a {task} STL checkpoint")
        checkpoint_dataset = ckpts[task].get("dataset")
        if checkpoint_dataset not in (None, args.dataset):
            raise RuntimeError(
                f"{path} belongs to dataset={checkpoint_dataset}, "
                f"but merging dataset={args.dataset}"
            )

    common_config = ckpts[tasks[0]].get("config", {})
    for task in tasks[1:]:
        config = ckpts[task].get("config", {})
        for key in ("dataset", "image_normalization"):
            if config.get(key) != common_config.get(key):
                raise RuntimeError(
                    f"Checkpoint configuration mismatch for {key}: {task}"
                )

    # Checkpoint keys are encoder.* and heads.<task>.*
    enc_states = [ckpts[t]["model"] for t in tasks]
    merged_state = {}

    reference_keys = [k for k in enc_states[0] if k.startswith("encoder.")]
    for key in reference_keys:
        tensors = [state[key] for state in enc_states]
        for i, tensor in enumerate(tensors[1:], start=1):
            if tensor.shape != tensors[0].shape:
                raise RuntimeError(f"Encoder tensor shape mismatch for {key}")
        if tensors[0].is_floating_point():
            merged_state[key] = torch.stack(
                [x.float() for x in tensors], dim=0
            ).mean(dim=0).to(tensors[0].dtype)
        else:
            # Integer buffers such as num_batches_tracked cannot be averaged.
            merged_state[key] = torch.stack(tensors, dim=0).max(dim=0).values

    # Keep each task expert's own task-specific head.
    for task in tasks:
        state = ckpts[task]["model"]
        prefix = f"heads.{task}."
        head_keys = [k for k in state if k.startswith(prefix)]
        if not head_keys:
            raise RuntimeError(f"No task head {prefix} found in {task} checkpoint")
        for key in head_keys:
            merged_state[key] = state[key]

    model = MultiTaskModel(
        tasks,
        pretrained_encoder=False,
        task_channels=spec.task_channels,
    )
    missing, unexpected = model.load_state_dict(merged_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys when assembling merged model: {unexpected}")
    if missing:
        raise RuntimeError(f"Missing keys when assembling merged model: {missing}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "tasks": tasks,
        "dataset": args.dataset,
        "method": "encoder_weight_average",
        "config": common_config,
        "source_checkpoints": {
            task: os.path.join(args.run_dir, "stl_" + task, "best.pth")
            for task in tasks
        },
    }, args.out)
    print(f"Saved merged model to: {args.out}")
    print("Encoder floating tensors were averaged; integer buffers used elementwise max.")
    print("Task heads were copied from their corresponding STL experts.")

if __name__ == "__main__":
    main()
