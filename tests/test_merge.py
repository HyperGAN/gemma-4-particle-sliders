import torch
import pytest
from test_gemma_binding import tiny_model
from gemma_particle.model import Native
from gemma_particle.merge import merge
from gemma_particle.runtime import file_hash, restore_native, save_native


def test_signed_native_union_uses_both_clouds_and_reloads_single(tmp_path):
    identity = {"fixture": "random-Gemma4"}

    def make():
        return Native(tiny_model(), identity=identity)

    native = make()
    controls = []
    weights = (1.25, -0.6)
    try:
        for i in range(2):
            control = make()
            controls.append(control)
            with torch.no_grad():
                torch.manual_seed(42 + i)
                control.slider.particles.normal_()
                for _, _, part in control.slider.hosts:
                    part.lora_up.weight.normal_(std=0.1)
            save_native(
                tmp_path / str(i), control, game_signature={}, completed_steps=1
            )
        sources = [tmp_path / str(i) / "native.safetensors" for i in range(2)]
        out = tmp_path / "mix.safetensors"
        merge(
            {
                "model": "gemma-4",
                "sources": [
                    {"path": str(s), "weight": w, "sha256": file_hash(s)}
                    for s, w in zip(sources, weights)
                ],
                "output": str(out),
                "options": {},
            }
        )
        restore_native(native, out)
        name, host, part = native.slider.hosts[0]
        x = torch.randn(2, 5, part.lora_down.in_features)
        base = part.org_forward(x)
        for strength in (0.0, 0.5, 1.0, -1.0):
            with native.network.scaled(strength):
                predicted = host(x)
            deltas = []
            for c, w in zip(controls, weights):
                p = c.slider.hosts[0][2]
                deltas.append(p.lora_up(p.bridge(p.lora_down(x), c.particles)) * w)
            assert torch.allclose(predicted, base + sum(deltas) * strength)
        with pytest.raises(ValueError, match="existing single-file"):
            save_native(
                tmp_path / "incorrect", native, game_signature={}, completed_steps=0
            )
        assert torch.isfinite(native.hidden((2, 4, 3))).all()
        restore_native(native, sources[1].parent)
        assert torch.equal(native.hidden((2, 4, 3)), controls[1].hidden((2, 4, 3)))
    finally:
        native.close()
        for control in controls:
            control.close()
