from dataclasses import dataclass
from types import MappingProxyType


METHOD_ORDER = (
    "STL",
    "MTL",
    "EncoderAvg",
    "EncoderAvg+OutputKD",
    "EncoderAvg+IntermediateKD+OutputKD",
)


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    display_name: str
    tasks: tuple
    task_channels: MappingProxyType
    primary_metrics: tuple
    metric_directions: MappingProxyType


NYUV2_SPEC = DatasetSpec(
    key="nyuv2",
    display_name="NYUv2",
    tasks=("segmentation", "depth", "normal"),
    task_channels=MappingProxyType({
        "segmentation": 13,
        "depth": 1,
        "normal": 3,
    }),
    primary_metrics=(
        "seg_mIoU",
        "seg_pixAcc",
        "depth_abs_err",
        "depth_rel_err",
        "normal_mean",
        "normal_median",
    ),
    metric_directions=MappingProxyType({
        "seg_mIoU": 1.0,
        "seg_pixAcc": 1.0,
        "depth_abs_err": -1.0,
        "depth_rel_err": -1.0,
        "normal_mean": -1.0,
        "normal_median": -1.0,
    }),
)


PASCAL_CONTEXT_SPEC = DatasetSpec(
    key="pascal_context",
    display_name="PASCAL-Context",
    tasks=("segmentation", "human_parts", "normal", "saliency", "edge"),
    task_channels=MappingProxyType({
        "segmentation": 21,
        "human_parts": 7,
        "normal": 3,
        "saliency": 1,
        "edge": 1,
    }),
    primary_metrics=(
        "seg_mIoU",
        "human_parts_mIoU",
        "normal_mean",
        "saliency_mIoU",
        "edge_f1",
    ),
    metric_directions=MappingProxyType({
        "seg_mIoU": 1.0,
        "human_parts_mIoU": 1.0,
        "normal_mean": -1.0,
        "saliency_mIoU": 1.0,
        "edge_f1": 1.0,
    }),
)


DATASET_SPECS = MappingProxyType({
    NYUV2_SPEC.key: NYUV2_SPEC,
    PASCAL_CONTEXT_SPEC.key: PASCAL_CONTEXT_SPEC,
})


def get_dataset_spec(name):
    try:
        return DATASET_SPECS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unknown dataset {name!r}; choose one of: {choices}") from exc
