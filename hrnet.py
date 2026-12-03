"""HRNet-W18 encoder used by the NYUv2 benchmark.

The stage definition follows the MIT-licensed official HRNet image
classification implementation.
"""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.hub import load_state_dict_from_url


HRNET_W18_WEIGHTS_URL = (
    "https://github.com/HRNet/HRNet-Image-Classification/releases/download/"
    "PretrainedWeights/HRNet_W18_C_pretrained.pth"
)


def _structural_key_context(key):
    parts = key.split(".")
    if "fuse_layers" in parts:
        index = parts.index("fuse_layers")
        if index + 3 >= len(parts):
            return None
        try:
            output_branch = int(parts[index + 1])
            input_branch = int(parts[index + 2])
        except ValueError:
            return None
        return (
            "fusion",
            tuple(parts[:index]),
            output_branch,
            input_branch,
            parts[-1],
        )
    if parts[0].startswith("transition") and len(parts) >= 3:
        try:
            branch = int(parts[1])
        except ValueError:
            return None
        return ("transition", parts[0], branch, parts[-1])
    return None


def _align_unmatched_structural_keys(checkpoint_state, model_state):
    """Align legacy fusion/transition nesting using branch and tensor shape."""
    aligned = dict(checkpoint_state)
    consumed = set()
    for model_key, model_value in model_state.items():
        context = _structural_key_context(model_key)
        if context is None or model_key in aligned:
            continue
        candidates = [
            (key, value)
            for key, value in checkpoint_state.items()
            if key not in model_state
            and _structural_key_context(key) == context
            and tuple(value.shape) == tuple(model_value.shape)
        ]
        if len(candidates) == 1:
            checkpoint_key, value = candidates[0]
            aligned[model_key] = value
            consumed.add(checkpoint_key)
    return {
        key: value
        for key, value in aligned.items()
        if key in model_state or key not in consumed
    }


def conv3x3(in_channels, out_channels, stride=1):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(in_channels, channels, stride)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(channels, channels)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_channels, channels, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(
            channels, channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(channels)
        self.conv3 = nn.Conv2d(
            channels, channels * self.expansion, 1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class HighResolutionModule(nn.Module):
    """One HRNet multi-branch fusion module."""

    def __init__(self, num_channels, num_input_channels, num_blocks):
        super().__init__()
        self.num_branches = len(num_channels)
        self.num_channels = list(num_channels)
        self.num_input_channels = list(num_input_channels)
        self._branch_channels = list(num_input_channels)
        self.branches = nn.ModuleList(
            self._make_branch(
                num_input_channels[index],
                num_channels[index],
                num_blocks[index],
            )
            for index in range(self.num_branches)
        )
        self.fuse_layers = self._make_fuse_layers()
        self.relu = nn.ReLU(inplace=True)

    @staticmethod
    def _make_branch(in_channels, channels, num_blocks):
        layers = [BasicBlock(in_channels, channels)]
        layers.extend(
            BasicBlock(channels, channels) for _ in range(num_blocks - 1)
        )
        return nn.Sequential(*layers)

    def _make_fuse_layers(self):
        if self.num_branches == 1:
            return None

        fuse_layers = []
        for output_branch in range(self.num_branches):
            branches = []
            for input_branch in range(self.num_branches):
                if input_branch > output_branch:
                    branches.append(
                        nn.Sequential(
                            nn.Conv2d(
                                self._branch_channels[input_branch],
                                self._branch_channels[output_branch],
                                1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(
                                self._branch_channels[output_branch]
                            ),
                        )
                    )
                elif input_branch == output_branch:
                    branches.append(nn.Identity())
                else:
                    layers = []
                    path_length = output_branch - input_branch
                    for step in range(path_length):
                        last_step = step == path_length - 1
                        out_channels = (
                            self._branch_channels[output_branch]
                            if last_step
                            else self._branch_channels[input_branch]
                        )
                        layers.append(
                            nn.Sequential(
                                nn.Conv2d(
                                    self._branch_channels[input_branch],
                                    out_channels,
                                    3,
                                    stride=2,
                                    padding=1,
                                    bias=False,
                                ),
                                nn.BatchNorm2d(out_channels),
                                *([] if last_step else [nn.ReLU(inplace=True)]),
                            )
                        )
                    branches.append(nn.Sequential(*layers))
            fuse_layers.append(nn.ModuleList(branches))
        return nn.ModuleList(fuse_layers)

    def forward(self, inputs):
        outputs = [
            branch(value)
            for branch, value in zip(self.branches, inputs)
        ]
        if self.num_branches == 1:
            return outputs

        fused = []
        for output_branch, layers in enumerate(self.fuse_layers):
            value = (
                outputs[output_branch]
                if output_branch == 0
                else layers[0](outputs[0])
            )
            for input_branch in range(1, self.num_branches):
                branch_value = layers[input_branch](outputs[input_branch])
                if input_branch > output_branch:
                    branch_value = F.interpolate(
                        branch_value,
                        size=outputs[output_branch].shape[-2:],
                        mode="bilinear",
                        align_corners=False,
                    )
                value = value + branch_value
            fused.append(self.relu(value))
        return fused


class MultiScaleFusion(nn.Module):
    """Compress HRNet branches to a shared stride-16 representation."""

    def __init__(self, input_channels, target_branch, output_channels=256):
        super().__init__()
        self.target_branch = target_branch
        base_channels, remainder = divmod(
            output_channels, len(input_channels)
        )
        projected_channels = [
            base_channels + (index < remainder)
            for index in range(len(input_channels))
        ]
        self.projections = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(channels, projected, 1, bias=False),
                nn.BatchNorm2d(projected),
                nn.ReLU(inplace=True),
            )
            for channels, projected in zip(
                input_channels, projected_channels
            )
        )
        self.project = nn.Sequential(
            nn.Conv2d(output_channels, output_channels, 1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )
        self.out_channels = output_channels

    def forward(self, features):
        target_size = features[self.target_branch].shape[-2:]
        projected = []
        for feature, projection in zip(features, self.projections):
            feature = projection(feature)
            if feature.shape[-2:] != target_size:
                if feature.shape[-2] >= target_size[0] and (
                    feature.shape[-1] >= target_size[1]
                ):
                    feature = F.adaptive_avg_pool2d(feature, target_size)
                else:
                    feature = F.interpolate(
                        feature,
                        size=target_size,
                        mode="bilinear",
                        align_corners=False,
                    )
            projected.append(feature)
        return self.project(torch.cat(projected, dim=1))


class StageWithFusion(nn.Module):
    def __init__(self, stage, input_channels, target_branch, output_channels=256):
        super().__init__()
        self.stage = stage
        self.fuse = MultiScaleFusion(
            input_channels, target_branch, output_channels
        )
        self.out_channels = output_channels

    def forward(self, inputs):
        branches = self.stage(inputs)
        return branches, self.fuse(branches)


class HRNetW18Encoder(nn.Module):
    """ImageNet HRNet-W18 with a stride-16 multi-scale output."""

    def __init__(self, pretrained=False):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_bottleneck_layer(64, 64, blocks=4)

        self.transition1 = self._make_transition_layer([256], [18, 36])
        self.layer2 = self._make_high_resolution_stage(
            num_modules=1,
            num_channels=[18, 36],
            num_input_channels=[18, 36],
            num_blocks=[4, 4],
        )

        self.transition2 = self._make_transition_layer([18, 36], [18, 36, 72])
        stage3 = self._make_high_resolution_stage(
            num_modules=4,
            num_channels=[18, 36, 72],
            num_input_channels=[18, 36, 72],
            num_blocks=[4, 4, 4],
        )
        self.layer3 = StageWithFusion(
            stage3, [18, 36, 72], target_branch=2
        )

        self.transition3 = self._make_transition_layer(
            [18, 36, 72], [18, 36, 72, 144]
        )
        stage4 = self._make_high_resolution_stage(
            num_modules=3,
            num_channels=[18, 36, 72, 144],
            num_input_channels=[18, 36, 72, 144],
            num_blocks=[4, 4, 4, 4],
        )
        self.layer4 = StageWithFusion(
            stage4, [18, 36, 72, 144], target_branch=2
        )
        self.out_channels = self.layer4.out_channels

        if pretrained:
            self._load_imagenet_weights()

    @staticmethod
    def _make_bottleneck_layer(in_channels, channels, blocks):
        downsample = nn.Sequential(
            nn.Conv2d(in_channels, channels * 4, 1, bias=False),
            nn.BatchNorm2d(channels * 4),
        )
        layers = [
            Bottleneck(in_channels, channels, downsample=downsample)
        ]
        layers.extend(
            Bottleneck(channels * 4, channels) for _ in range(blocks - 1)
        )
        return nn.Sequential(*layers)

    @staticmethod
    def _make_transition_layer(input_channels, output_channels):
        layers = []
        for index, channels in enumerate(output_channels):
            if index < len(input_channels):
                if input_channels[index] == channels:
                    layers.append(nn.Identity())
                else:
                    layers.append(
                        nn.Sequential(
                            nn.Conv2d(
                                input_channels[index], channels, 3, padding=1,
                                bias=False,
                            ),
                            nn.BatchNorm2d(channels),
                            nn.ReLU(inplace=True),
                        )
                    )
            else:
                layer_channels = input_channels[-1]
                downsample_steps = []
                for step in range(index + 1 - len(input_channels)):
                    out_channels = (
                        channels
                        if step == index - len(input_channels)
                        else layer_channels
                    )
                    downsample_steps.append(
                        nn.Sequential(
                            nn.Conv2d(
                                layer_channels, out_channels, 3, stride=2,
                                padding=1, bias=False,
                            ),
                            nn.BatchNorm2d(out_channels),
                            nn.ReLU(inplace=True),
                        )
                    )
                    layer_channels = out_channels
                layers.append(nn.Sequential(*downsample_steps))
        return nn.ModuleList(layers)

    @staticmethod
    def _make_high_resolution_stage(
        num_modules, num_channels, num_input_channels, num_blocks
    ):
        modules = []
        current_channels = list(num_input_channels)
        for _ in range(num_modules):
            module = HighResolutionModule(
                num_channels, current_channels, num_blocks
            )
            modules.append(module)
            current_channels = list(num_channels)
        return nn.Sequential(*modules)

    def forward(self, x, return_intermediate=False):
        x = self.stem(x)
        x = self.layer1(x)

        branches = [
            transition(x) for transition in self.transition1
        ]
        branches = self.layer2(branches)

        stage_inputs = [
            (
                transition(branches[index])
                if index < len(branches)
                else transition(branches[-1])
            )
            for index, transition in enumerate(self.transition2)
        ]
        layer3_branches, layer3 = self.layer3(stage_inputs)

        stage_inputs = [
            (
                transition(layer3_branches[index])
                if index < len(layer3_branches)
                else transition(layer3_branches[-1])
            )
            for index, transition in enumerate(self.transition3)
        ]
        _, layer4 = self.layer4(stage_inputs)

        if return_intermediate:
            return layer4, {"layer3": layer3, "layer4": layer4}
        return layer4

    def _load_imagenet_weights(self):
        weights_path = os.environ.get("HRNET_W18_WEIGHTS_PATH")
        if weights_path:
            state_dict = torch.load(
                os.path.expanduser(weights_path),
                map_location="cpu",
                weights_only=True,
            )
        else:
            state_dict = load_state_dict_from_url(
                HRNET_W18_WEIGHTS_URL,
                map_location="cpu",
            )

        for wrapper in ("state_dict", "model"):
            if wrapper in state_dict and isinstance(
                state_dict[wrapper], dict
            ):
                state_dict = state_dict[wrapper]
                break

        remapped = {}
        stem_keys = {
            "conv1.": "stem.0.",
            "bn1.": "stem.1.",
            "conv2.": "stem.3.",
            "bn2.": "stem.4.",
        }
        for key, value in state_dict.items():
            if key.startswith(
                (
                    "classifier.",
                    "last_layer.",
                    "incre_modules.",
                    "downsamp_modules.",
                    "final_layer.",
                )
            ):
                continue
            for official_prefix, local_prefix in stem_keys.items():
                if key.startswith(official_prefix):
                    key = local_prefix + key.removeprefix(official_prefix)
                    break
            if key.startswith("stage2."):
                key = "layer2." + key.removeprefix("stage2.")
            elif key.startswith("stage3."):
                key = "layer3.stage." + key.removeprefix("stage3.")
            elif key.startswith("stage4."):
                key = "layer4.stage." + key.removeprefix("stage4.")
            remapped[key] = value

        model_state = self.state_dict()
        remapped = _align_unmatched_structural_keys(remapped, model_state)
        expected = {
            key
            for key in model_state
            if not key.startswith(("layer3.fuse.", "layer4.fuse."))
            # Older official checkpoints do not store this BN counter.
            and not key.endswith(".num_batches_tracked")
        }
        missing = expected - set(remapped)
        missing_required = {
            key for key in missing if ".fuse_layers." not in key
        }
        missing_fusion = missing - missing_required
        if missing_required:
            preview = ", ".join(sorted(missing_required)[:8])
            raise RuntimeError(
                "HRNet-W18 ImageNet weights do not match the encoder. "
                f"Missing {len(missing_required)} required keys, including: "
                f"{preview}"
            )
        if missing_fusion:
            print(
                "[hrnet] initialize "
                f"{len(missing_fusion)} internal fusion tensors that are "
                "absent from this checkpoint format"
            )
        incompatible = self.load_state_dict(remapped, strict=False)
        unexpected_missing = {
            key
            for key in incompatible.missing_keys
            if not key.startswith(("layer3.fuse.", "layer4.fuse."))
            and not key.endswith(".num_batches_tracked")
            and ".fuse_layers." not in key
        }
        if unexpected_missing:
            preview = ", ".join(sorted(unexpected_missing)[:8])
            raise RuntimeError(
                "HRNet-W18 ImageNet weights were only partially loaded. "
                f"Missing {len(unexpected_missing)} required keys, including: "
                f"{preview}"
            )
        unexpected_required = {
            key
            for key in incompatible.unexpected_keys
            if ".fuse_layers." not in key
        }
        if unexpected_required:
            raise RuntimeError(
                "Unexpected HRNet-W18 pretrained keys: "
                f"{sorted(unexpected_required)[:8]}"
            )
