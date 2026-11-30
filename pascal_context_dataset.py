import os

import numpy as np
import torch
from torch.utils.data import Dataset

from nyuv2_dataset import IMAGE_NET_MEAN, IMAGE_NET_STD


class PascalContext(Dataset):
    """Benchmark-ready PASCAL-Context arrays.

    The source dataset has three parts: original images, context
    annotations, and the additional annotations used by multi-task learning.
    A prepared split uses this layout:

      root/{train,val}/image/0.npy
      root/{train,val}/context/0.npy
      root/{train,val}/annotations/human_parts/0.npy
      root/{train,val}/annotations/normal/0.npy
      root/{train,val}/annotations/saliency/0.npy
      root/{train,val}/annotations/edge/0.npy

    Arrays are HWC or CHW and share the same file stem. Context and human
    part labels are indexed 0..20 and 0..6 (with -1/255 for ignore). Normal
    arrays have three channels, while saliency and edge arrays are binary.
    The adapter aliases common LibMTL folder names such as ``label``, ``parts``,
    ``sal``, and flat task folders, so no dataset files need to be copied or
    renamed merely to add this benchmark.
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
    ):
        if image_normalization not in ("imagenet", "none"):
            raise ValueError(
                "image_normalization must be either 'imagenet' or 'none'"
            )
        self.root = os.path.expanduser(root)
        self.split = split
        self.image_normalization = image_normalization
        self.base = os.path.join(self.root, split)
        if not os.path.isdir(self.base):
            raise FileNotFoundError(
                f"Missing PASCAL-Context split directory: {self.base}\n"
                "The repository never downloads PASCAL-Context. Point "
                "--data_root at a mounted or pre-existing benchmark copy."
            )

        self.image_dir = self._resolve_dir(self.IMAGE_CANDIDATES, "image")
        self.task_dirs = {
            task: self._resolve_dir(paths, task)
            for task, paths in self.TASK_PATH_CANDIDATES.items()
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
                f"{split}/image filenames must be contiguous 0.npy ... "
                "N-1.npy"
            )

        if indices is None:
            self.indices = available_indices
        else:
            self.indices = [int(index) for index in indices]
            if len(set(self.indices)) != len(self.indices):
                raise ValueError(f"{split} indices contain duplicates")
            available_set = set(available_indices)
            invalid = [index for index in self.indices if index not in available_set]
            if invalid:
                raise IndexError(f"{split} indices out of range: {invalid[:10]}")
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
        return torch.from_numpy(np.ascontiguousarray(np.moveaxis(array, -1, 0))).float()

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

    def __getitem__(self, index):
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

        return image, {
            "segmentation": self._index_label(load(self.task_dirs["segmentation"])),
            "human_parts": self._index_label(load(self.task_dirs["human_parts"])),
            "normal": self._to_chw(load(self.task_dirs["normal"]), 3),
            "saliency": self._binary_label(load(self.task_dirs["saliency"])),
            "edge": self._binary_label(load(self.task_dirs["edge"])),
        }
