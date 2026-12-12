from copy import deepcopy
import json

import pytest
import torch
from transformers import Gemma4TextConfig, Gemma4ForCausalLM

from gemma_particle.model import ContextRow, Native, make_game


def tiny_model(*, hidden_size=32):
    config = Gemma4TextConfig(vocab_size=64, hidden_size=hidden_size, intermediate_size=64,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=1,
        head_dim=8, global_head_dim=8, max_position_embeddings=128,
        hidden_size_per_layer_input=0, vocab_size_per_layer_input=64,
        layer_types=["sliding_attention", "full_attention", "full_attention"], num_kv_shared_layers=1)
    with torch.random.fork_rng():
        torch.manual_seed(0)
        return Gemma4ForCausalLM(config).eval()


def fixture(preset=None):
    model = tiny_model()
    native = Native(model, identity={"model": "CPU-random-Gemma4Text-fixture", "pretrained": False})
    rows = [native.prepare(ContextRow((2, 3, 4+i), (2, 8, 9, 3, 4+i), f"fixture-{i}", 0)) for i in range(4)]
    options = {} if preset is None else {"preset": preset}
    game = make_game(native, rows, steps=3, batch=2, **options)
    return model, native, rows, game


def assert_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_equal(left, right)
    else:
        assert a == b


@pytest.mark.parametrize("preset", [None, "rhbi_optimized", "empf"])
def test_native_gemma4_updates_resume_and_off_parity(preset):
    model, native, rows, game = fixture(preset)
    try:
        frozen = deepcopy(model.state_dict())
        initial = deepcopy(native.network.state_dict())
        off = native.hidden(rows[0].row.neutral_ids, strength=0).detach()
        assert len(native.slider.hosts) == 10  # shared final layer has Q/O only
        assert torch.equal(off, native.generated(rows[0]))  # zero-up constructor
        assert game.recipe.ema_decay == 0
        if preset is None:
            assert game.recipe.name == "unified_v20"
            assert game.recipe.optimizer_family == "unified_v20_equil"
            phase = game.opt_d.record.etc_phase
        game.step()
        if preset is None:
            assert game.opt_d.record.etc_phase != phase
        packet = game.state_dict()
        expected = game.step()
        expected_state = game.state_dict()
        _, other, _, resumed = fixture(preset)
        try:
            resumed.load_state_dict(packet)
            assert_equal(expected, resumed.step())
            assert_equal(expected_state, resumed.state_dict())
        finally:
            other.close()
        assert torch.equal(off, native.hidden(rows[0].row.neutral_ids, strength=0))
        assert any(not torch.equal(initial[k], v) for k, v in native.network.state_dict().items())
        assert all(torch.equal(value, model.state_dict()[key]) for key, value in frozen.items())
        assert all(not p.requires_grad for p in model.parameters())
        assert native.generated(rows[0]).requires_grad
    finally:
        native.close()


@pytest.mark.parametrize("preset", ["unified_v20", "rhbi_optimized", "empf"])
def test_wide_native_states_keep_continuous_geometry(preset):
    native = Native(tiny_model(hidden_size=192), identity={"fixture":"wide-random-Gemma4"})
    try:
        rows = [native.prepare(ContextRow((2,3,4+i), (2,8,9,3,4+i), str(i), 0)) for i in range(2)]
        game = make_game(native, rows, preset=preset, steps=1, batch=2)
        assert game.signature['resolved_penalty_domain'] == 'continuous'
        assert game.signature['response_shape'] == [192]
        assert game.step()['step'] == 1
    finally:
        native.close()


@pytest.mark.parametrize("profile", ["joint2", "anima_v2"])
def test_paired_native_gemma_round_trip(tmp_path, profile):
    from importlib import import_module
    from gemma_particle.runtime import save_native, restore_native
    source = import_module(f"particle_sliders.{profile}")
    PROFILE, geometry = source.PROFILE, source.geometry

    def open_native():
        return Native(tiny_model(), identity={"model": "reduced-native-gemma4"},
                      formulation=PROFILE, rank=16, alpha=8, particles=256)

    native = open_native()
    try:
        rows = [native.prepare(ContextRow((2, 3, 4 + i), (2, 9, 3, 4 + i), str(i), 0)) for i in range(2)]
        game = make_game(native, rows, steps=2, batch=2)
        assert game.signature["formulation"] == geometry()
        if profile == "joint2":
            assert PROFILE == "particle-joint2-r16-v1"
            assert len({id(adapter.net) for _, _, adapter in native.slider.hosts}) == 1
        assert len(native.slider.hosts) < len(native.trunk.layers) * 4  # KV-sharing layer omits native K/V.
        game.step()
        full = deepcopy(game.state_dict())
        game.step()
        after = native.generated(rows[0]).detach()
        assert torch.isfinite(after).all() and not torch.equal(after, rows[0].neutral)
        save_native(tmp_path / "raw", native, game_signature=game.signature, completed_steps=2)
    finally:
        native.close()
    native = open_native()
    try:
        resumed = make_game(native, rows, steps=2, batch=2)
        resumed.load_state_dict(full)
        resumed.step()
        assert torch.equal(native.generated(rows[0]).detach(), after)
        metadata = restore_native(native, tmp_path / "raw")
        assert torch.equal(native.generated(rows[0]).detach(), after)
        path = tmp_path / "raw/native.json"
        metadata["geometry"] = geometry(pg_version="0.17.0")
        metadata["game_signature"].update(pg_version="0.17.0", formulation=metadata["geometry"])
        path.write_text(json.dumps(metadata))
        restore_native(native, tmp_path / "raw")
        assert torch.equal(native.generated(rows[0]).detach(), after)
        metadata["game_signature"]["pg_version"] = "0.18.0"
        path.write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match="architecture differs"):
            restore_native(native, tmp_path / "raw")
        assert torch.equal(native.hidden(rows[0].row.neutral_ids, strength=0), rows[0].neutral)
    finally:
        native.close()
