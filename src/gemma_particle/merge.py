"""Single-file independent routed unions for raw Gemma attention sliders."""

from copy import deepcopy
from pathlib import Path
import json
import math

import torch
from torch import nn
from safetensors import safe_open
from safetensors.torch import load_file


MODEL = "gemma-4"


def _cohort(path, model):
    from .runtime import file_hash

    if model != MODEL or Path(path).name != "native.safetensors":
        raise ValueError("Gemma merge requires a native.safetensors checkpoint")
    meta = json.loads(Path(path).with_name("native.json").read_text())
    if (
        meta.get("schema") != "gemma4-native-slider-v1"
        or meta.get("weights") != "raw"
        or "ema_decay" not in meta
        or meta["ema_decay"] is not None
        or meta.get("sha256") != file_hash(path)
        or not meta.get("model_identity")
        or type(meta.get("rank")) is not int
        or meta["rank"] <= 0
        or not math.isfinite(meta["alpha"])
        or len(meta["bank_shape"]) != 2
    ):
        raise ValueError("Invalid Gemma native checkpoint receipt")
    with safe_open(path, framework="pt", device="cpu") as fp:
        shapes = {key: fp.get_slice(key).get_shape() for key in fp.keys()}
        if shapes.get("particles") != meta["bank_shape"] or not any(
            key.endswith(".lora_up.weight") for key in shapes
        ):
            raise ValueError("Invalid Gemma particle bank or branch set")
        if any(v.get_dtype() != "F32" for v in (fp.get_slice(k) for k in fp.keys())):
            raise ValueError("Gemma native sliders require FP32 weights")
        if any(not fp.get_tensor(k).isfinite().all() for k in fp.keys()):
            raise ValueError("Nonfinite Gemma particle weights")
    return {
        **{key: meta[key] for key in ("model_identity", "rank", "alpha", "bank_shape")},
        "shapes": shapes,
    }


def merge(request):
    from particle_slider_merging.union import write_union

    return write_union(
        request,
        validate=_cohort,
        companions=lambda path: [path.with_name("native.json")],
    )


class _Branch(nn.Module):
    def __init__(self, template):
        super().__init__()
        self.lora_down = deepcopy(template.lora_down)
        self.lora_up = deepcopy(template.lora_up)
        self.bridge = deepcopy(template.bridge)

    def forward(self, x, particles):
        features = self.lora_down(x.to(self.lora_down.weight))
        return self.lora_up(self.bridge(features, particles)).to(x)


class _Leaf(nn.Module):
    def __init__(self, slider, path):
        super().__init__()
        self.register_buffer("particles", torch.empty_like(slider.particles))
        self.adapters = nn.ModuleDict(
            {k: _Branch(v) for k, v in slider.adapters.items()}
        )
        state = load_file(path)
        expected = self.state_dict()
        if expected.keys() != state.keys() or any(
            expected[k].shape != v.shape
            or expected[k].dtype != v.dtype
            or not v.isfinite().all()
            for k, v in state.items()
        ):
            raise ValueError("Gemma union branch differs from the native runtime")
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False).eval()


def restore_union(native, path):
    from particle_slider_merging.union import open_union, read_manifest

    slider = native.slider
    manifest = read_manifest(path, model=MODEL)
    with open_union(path, model=MODEL) as sources:
        leaves = []
        for leaf, weight in sources:
            cohort = _cohort(leaf, MODEL)
            if (
                cohort != manifest["cohort"]
                or cohort["model_identity"] != native.identity
                or cohort["rank"] != slider.rank
                or cohort["alpha"] != slider.alpha
                or cohort["bank_shape"] != list(slider.particles.shape)
            ):
                raise ValueError("Gemma union does not match the attached model")
            leaves.append((_Leaf(slider, leaf), weight))
    # Keep the existing multiplier/context and native base forward. Each branch
    # sees the same projection input and uses its own particle bank and softmax.
    slider.clear_union()
    for name, host, branch in slider.hosts:
        key = name.replace(".", "-")

        def forward(x, branch=branch, key=key):
            base = branch.org_forward(x)
            if branch.multiplier == 0:
                return base
            delta = None
            for component, signed in leaves:
                part = component.adapters[key](x, component.particles) * (
                    signed * branch.scale
                )
                delta = part if delta is None else delta + part
            return base + delta * branch.multiplier

        host.forward = forward
        slider.union_forwards.append((host, branch, forward))
    return manifest
