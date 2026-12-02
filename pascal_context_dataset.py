import os
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.io import loadmat
from torch.utils.data import Dataset

from nyuv2_dataset import IMAGE_NET_MEAN, IMAGE_NET_STD
from pascal_context_metadata import (
    HUMAN_PART_TO_CLASS,
    NORMAL_VALID_CONTEXT_CLASS_IDS,
)

try:
    from skimage.morphology import thin as _skimage_thin
except ImportError:
    _skimage_thin = None


PASCAL_CONTEXT_SPLIT_FILES = {
    "train": "train",
    "trainval": "trainval",
    "val": "val",
    "test": "test_new",
}


def resolve_pascal_context_root(root):
    """Accept either the downloaded parent directory or PASCAL_MT itself."""
    root = Path(root).expanduser().resolve()
    candidate = root / "PASCAL_MT"
    if (candidate / "ImageSets" / "Context").is_dir():
        return candidate
    if (root / "ImageSets" / "Context").is_dir():
        return root
    return root


def read_pascal_context_split(root, split):
    if split not in PASCAL_CONTEXT_SPLIT_FILES:
        raise ValueError(
            f"Unknown PASCAL-Context split {split!r}; "
            f"choose one of {sorted(PASCAL_CONTEXT_SPLIT_FILES)}"
        )
    raw_root = resolve_pascal_context_root(root)
    split_file = (
        raw_root
        / "ImageSets"
        / "Context"
        / f"{PASCAL_CONTEXT_SPLIT_FILES[split]}.txt"
    )
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing PASCAL-Context split file: {split_file}")
    names = [
        line.strip() for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not names:
        raise RuntimeError(f"No image names found in {split_file}")
    if len(names) != len(set(names)):
        raise RuntimeError(f"Duplicate image names found in {split_file}")
    return names


def _thin_binary(mask):
    """Vectorized Zhang-Suen fallback when scikit-image is unavailable."""
    image = np.asarray(mask, dtype=np.uint8).copy()
    while True:
        changed = False
        for phase in (0, 1):
            padded = np.pad(image, 1, mode="constant")
            p2 = padded[:-2, 1:-1]
            p3 = padded[:-2, 2:]
            p4 = padded[1:-1, 2:]
            p5 = padded[2:, 2:]
            p6 = padded[2:, 1:-1]
            p7 = padded[2:, :-2]
            p8 = padded[1:-1, :-2]
            p9 = padded[:-2, :-2]
            neighbours = (p2, p3, p4, p5, p6, p7, p8, p9)
            count = sum(neighbours)
            transitions = sum(
                (neighbours[index] == 0)
                & (neighbours[(index + 1) % len(neighbours)] == 1)
                for index in range(len(neighbours))
            )
            if phase == 0:
                side_condition = (
                    (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
                )
            else:
                side_condition = (
                    (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
                )
            remove = (
                (image == 1)
                & (count >= 2)
                & (count <= 6)
                & (transitions == 1)
                & side_condition
            )
            if remove.any():
                image[remove] = 0
                changed = True
        if not changed:
            return image.astype(np.float32)


def _thin(mask):
    if _skimage_thin is not None:
        return _skimage_thin(mask).astype(np.float32)
    return _thin_binary(mask)


class PascalContext(Dataset):
    """PASCAL-Context reader for the original PASCAL_MT release.

    The adapter reads the three source components directly:

    * VOC2010 JPEG images;
    * PASCAL-Context and PASCAL VOC semantic annotations;
    * distilled normals/saliency and the PASCAL-part MAT annotations.

    It also retains support for an already converted ``train/val/*.npy``
    benchmark layout. No download or preprocessing output is created.
    """

    IMAGE_CANDIDATES = ("image", "images")
    TASK_PATH_CANDIDATES = {
        "segmentation": ("context", "semantic", "label"),
        "human_parts": (
            "annotations/human_parts",
            "annotations/parts",
            "human_parts",
            "parts",
        ),
        "normal": ("annotations/normal", "normal"),
        "saliency": ("annotations/saliency", "annotations/sal", "saliency", "sal"),
        "edge": ("annotations/edge", "edge"),
    }

    def __init__(
        self,
        root,
        split="train",
        image_normalization="imagenet",
        indices=None,
        image_size=512,
        tasks=None,
    ):
        if image_normalization not in ("imagenet", "none"):
            raise ValueError(
                "image_normalization must be either 'imagenet' or 'none'"
            )
        self.requested_root = Path(root).expanduser().resolve()
        self.root = resolve_pascal_context_root(self.requested_root)
        self.split = split
        self.image_normalization = image_normalization
        self.image_size = self._normalize_image_size(image_size)
        valid_tasks = (
            "segmentation", "human_parts", "normal", "saliency", "edge"
        )
        self.tasks = tuple(valid_tasks if tasks is None else tasks)
        unknown_tasks = set(self.tasks) - set(valid_tasks)
        if unknown_tasks:
            raise ValueError(f"Unknown PASCAL-Context tasks: {sorted(unknown_tasks)}")
        if not self.tasks:
            raise ValueError("At least one PASCAL-Context task is required")
        self.raw_layout = (self.root / "ImageSets" / "Context").is_dir()
        self.base = self.root / split

        if self.raw_layout:
            self._init_raw()
        else:
            self.root = str(self.root)
            self.base = os.path.join(str(self.root), split)
            self._init_npy(indices)

    @staticmethod
    def _normalize_image_size(image_size):
        if image_size is None:
            return None
        if isinstance(image_size, int):
            return (image_size, image_size)
        if len(image_size) != 2:
            raise ValueError("image_size must be an integer or (height, width)")
        return tuple(int(value) for value in image_size)

    def _init_raw(self):
        names = read_pascal_context_split(self.root, self.split)
        if self.split != "train" and self.split not in ("val", "test"):
            raise ValueError(
                "PASCAL-Context split manifests may use train, val, or test"
            )
        self.names = names
        self.indices = None
        self.files = names
        self.raw_paths = {}

        for name in self.names:
            image_path = self.root / "JPEGImages" / f"{name}.jpg"
            context_path = self.root / "pascal-context" / "trainval" / f"{name}.mat"
            parts_path = self.root / "human_parts" / f"{name}.mat"
            normal_path = self.root / "normals_distill" / f"{name}.png"
            saliency_path = self.root / "sal_distill" / f"{name}.png"
            semseg_voc = self.root / "semseg" / "VOC12" / f"{name}.png"
            semseg_context = (
                self.root / "semseg" / "pascal-context" / f"{name}.png"
            )
            semseg_path = semseg_voc if semseg_voc.is_file() else semseg_context

            required = {"image": image_path}
            if "segmentation" in self.tasks:
                required["semantic"] = semseg_path
            if "human_parts" in self.tasks:
                required["human_parts"] = parts_path
            if "normal" in self.tasks:
                required["context"] = context_path
                required["normal"] = normal_path
            if "saliency" in self.tasks:
                required["saliency"] = saliency_path
            if "edge" in self.tasks:
                required["context"] = context_path
            missing = [
                str(label)
                for label, path in required.items()
                if not path.is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"Missing PASCAL-Context sources for {name}: {missing}"
                )
            self.raw_paths[name] = required

    def _init_npy(self, indices):
        if not os.path.isdir(self.base):
            raise FileNotFoundError(
                f"Missing PASCAL-Context split directory: {self.base}\n"
                "Point --data_root at the original PASCAL_MT directory or a "
                "prepared train/val/*.npy benchmark copy."
            )
        self.image_dir = self._resolve_dir(self.IMAGE_CANDIDATES, "image")
        self.task_dirs = {
            task: self._resolve_dir(paths, task)
            for task, paths in self.TASK_PATH_CANDIDATES.items()
            if task in self.tasks
        }
        available = sorted(
            (
                name for name in os.listdir(self.image_dir)
                if name.endswith(".npy")
            ),
            key=lambda name: int(os.path.splitext(name)[0]),
        )
        if not available:
            raise RuntimeError(f"No .npy images found in {self.image_dir}")
        available_indices = [int(os.path.splitext(name)[0]) for name in available]
        if available_indices != list(range(len(available_indices))):
            raise RuntimeError(
                f"{self.split}/image filenames must be contiguous 0.npy ... "
                "N-1.npy"
            )

        if indices is None:
            self.indices = available_indices
        else:
            self.indices = [int(index) for index in indices]
            if len(set(self.indices)) != len(self.indices):
                raise ValueError(f"{self.split} indices contain duplicates")
            invalid = [
                index for index in self.indices
                if index not in set(available_indices)
            ]
            if invalid:
                raise IndexError(f"{self.split} indices out of range: {invalid[:10]}")
        self.names = [str(index) for index in self.indices]
        self.files = [f"{index}.npy" for index in self.indices]

    def _resolve_dir(self, candidates, description):
        for relative in candidates:
            path = os.path.join(self.base, relative)
            if os.path.isdir(path):
                return path
        expected = os.path.join(self.base, candidates[0])
        accepted = ", ".join(candidates)
        raise FileNotFoundError(
            f"Missing PASCAL-Context {description} directory. Expected "
            f"{expected}; accepted relative paths: {accepted}."
        )

    def __len__(self):
        return len(self.files)

    @staticmethod
    def _to_chw(array, expected_channels=None):
        array = np.asarray(array)
        if array.ndim == 2:
            array = array[..., None]
        if array.ndim != 3:
            raise ValueError(f"Expected HWC/CHW array, got shape {array.shape}")
        if expected_channels is not None and array.shape[-1] != expected_channels:
            if array.shape[0] == expected_channels:
                array = np.moveaxis(array, 0, -1)
            else:
                raise ValueError(
                    f"Expected {expected_channels} channels, got {array.shape}"
                )
        return torch.from_numpy(
            np.ascontiguousarray(np.moveaxis(array, -1, 0))
        ).float()

    @staticmethod
    def _index_label(array):
        array = np.asarray(array)
        if array.ndim == 3:
            if array.shape[-1] == 1:
                array = array[..., 0]
            elif array.shape[0] == 1:
                array = array[0]
            else:
                raise ValueError(
                    f"Expected a single-channel label array, got {array.shape}"
                )
        label = torch.from_numpy(np.ascontiguousarray(array)).long()
        return label.masked_fill(label == 255, -1)

    @staticmethod
    def _binary_label(array):
        array = np.asarray(array)
        if array.ndim == 3:
            if array.shape[-1] == 1:
                array = array[..., 0]
            elif array.shape[0] == 1:
                array = array[0]
            else:
                raise ValueError(
                    f"Expected a single-channel binary array, got {array.shape}"
                )
        invalid = (array < 0) | (array == 255)
        label = (array > 0.5).astype(np.float32)
        label[invalid] = -1.0
        return torch.from_numpy(np.ascontiguousarray(label)).unsqueeze(0)

    def _resize(self, array, interpolation):
        if self.image_size is None:
            return array
        height, width = self.image_size
        if array.shape[:2] == (height, width):
            return array
        return cv2.resize(
            array,
            (width, height),
            interpolation=interpolation,
        )

    def _load_image(self, path):
        image = np.asarray(Image.open(path).convert("RGB"))
        image = self._resize(image, cv2.INTER_CUBIC).astype(np.float32) / 255.0
        image = torch.from_numpy(np.ascontiguousarray(np.moveaxis(image, -1, 0)))
        if self.image_normalization == "imagenet":
            image = (image - IMAGE_NET_MEAN) / IMAGE_NET_STD
        return image.float()

    def _load_semantic(self, path):
        label = np.asarray(Image.open(path)).astype(np.int64)
        label = self._resize(label, cv2.INTER_NEAREST)
        label[label == 255] = -1
        valid = label >= 0
        invalid = label[valid]
        if invalid.size and (invalid.min() < 0 or invalid.max() > 20):
            raise ValueError(
                f"PASCAL semantic labels must be mapped to 0..20 or 255, "
                f"found range {invalid.min()}..{invalid.max()} in {path}"
            )
        return torch.from_numpy(np.ascontiguousarray(label)).long()

    def _load_human_parts(self, path, image_shape):
        annotation = loadmat(
            path,
            squeeze_me=True,
            struct_as_record=False,
        )["anno"]
        target = np.zeros(image_shape, dtype=np.int64)
        has_parts = False

        for obj in np.atleast_1d(annotation.objects):
            if int(obj.class_ind) != 15:
                continue
            parts = np.atleast_1d(obj.parts)
            if parts.size == 0 or not hasattr(parts[0], "part_name"):
                continue
            for part in parts:
                name = str(part.part_name)
                if name not in HUMAN_PART_TO_CLASS:
                    continue
                mask = np.asarray(part.mask).astype(bool)
                if mask.shape != target.shape:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (target.shape[1], target.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                if mask.any():
                    target[mask] = HUMAN_PART_TO_CLASS[name]
                    has_parts = True

        if not has_parts:
            target.fill(-1)
        target = self._resize(target, cv2.INTER_NEAREST)
        return torch.from_numpy(np.ascontiguousarray(target)).long()

    def _load_normals(self, context_path, normal_path):
        rgb = np.asarray(Image.open(normal_path).convert("RGB")).astype(np.float32)
        normals = rgb / 127.5 - 1.0
        label_map = loadmat(context_path)["LabelMap"]
        valid = np.isin(label_map, tuple(NORMAL_VALID_CONTEXT_CLASS_IDS))
        normals[~valid] = 0.0
        normals = self._resize(normals, cv2.INTER_CUBIC)
        valid = self._resize(valid.astype(np.uint8), cv2.INTER_NEAREST).astype(bool)
        norm = np.linalg.norm(normals, axis=2, keepdims=True)
        normals = normals / np.maximum(norm, 1e-6)
        normals[(norm[..., 0] <= 1e-6) | (~valid)] = 0.0
        return torch.from_numpy(
            np.ascontiguousarray(np.moveaxis(normals, -1, 0))
        ).float()

    def _load_edge(self, context_path):
        label_map = loadmat(context_path)["LabelMap"]
        laplacian = cv2.Laplacian(label_map, cv2.CV_64F)
        edge = _thin(np.abs(laplacian) > 0)
        edge = self._resize(edge, cv2.INTER_NEAREST)
        return torch.from_numpy(np.ascontiguousarray(edge)).unsqueeze(0)

    def _load_saliency(self, path):
        saliency = np.asarray(Image.open(path).convert("L")).astype(np.float32)
        saliency = self._resize(saliency, cv2.INTER_NEAREST)
        saliency = (saliency / 255.0 > 0.5).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(saliency)).unsqueeze(0)

    def __getitem__(self, index):
        if self.raw_layout:
            name = self.names[index]
            paths = self.raw_paths[name]
            image = self._load_image(paths["image"])
            image_shape = tuple(image.shape[-2:])
            targets = {}
            if "segmentation" in self.tasks:
                targets["segmentation"] = self._load_semantic(paths["semantic"])
            if "human_parts" in self.tasks:
                targets["human_parts"] = self._load_human_parts(
                    paths["human_parts"], image_shape
                )
            if "normal" in self.tasks:
                targets["normal"] = self._load_normals(
                    paths["context"], paths["normal"]
                )
            if "saliency" in self.tasks:
                targets["saliency"] = self._load_saliency(paths["saliency"])
            if "edge" in self.tasks:
                targets["edge"] = self._load_edge(paths["context"])
            return image, targets

        stem = os.path.splitext(self.files[index])[0]

        def load(path):
            return np.load(
                os.path.join(path, stem + ".npy"),
                allow_pickle=False,
            )

        image = self._to_chw(load(self.image_dir), 3)
        if image.max() > 1.5:
            image = image / 255.0
        if self.image_normalization == "imagenet":
            image = (image - IMAGE_NET_MEAN) / IMAGE_NET_STD

        targets = {}
        for task in self.tasks:
            value = load(self.task_dirs[task])
            if task in ("segmentation", "human_parts"):
                targets[task] = self._index_label(value)
            elif task == "normal":
                targets[task] = self._to_chw(value, 3)
            else:
                targets[task] = self._binary_label(value)
        return image, targets
