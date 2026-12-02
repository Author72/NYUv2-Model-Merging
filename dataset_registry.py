from nyuv2_dataset import NYUv2
from pascal_context_dataset import PascalContext


DATASET_CLASSES = {
    "nyuv2": NYUv2,
    "pascal_context": PascalContext,
}


def make_dataset(
    dataset_name,
    root,
    split="train",
    image_normalization="imagenet",
    indices=None,
    image_size=None,
    tasks=None,
):
    try:
        dataset_class = DATASET_CLASSES[dataset_name]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset: {dataset_name}") from exc
    dataset_kwargs = {
        "split": split,
        "image_normalization": image_normalization,
        "indices": indices,
    }
    if dataset_name == "pascal_context" and image_size is not None:
        dataset_kwargs["image_size"] = image_size
    if dataset_name == "pascal_context" and tasks is not None:
        dataset_kwargs["tasks"] = tasks
    return dataset_class(root, **dataset_kwargs)
