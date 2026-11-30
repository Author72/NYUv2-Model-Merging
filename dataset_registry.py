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
):
    try:
        dataset_class = DATASET_CLASSES[dataset_name]
    except KeyError as exc:
        raise ValueError(f"Unknown dataset: {dataset_name}") from exc
    return dataset_class(
        root,
        split=split,
        image_normalization=image_normalization,
        indices=indices,
    )
