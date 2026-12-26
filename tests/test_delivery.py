"""Exercise the real chunk/restore and PEFT scripts on a random native decoder."""
import json
from pathlib import Path
import runpy
import sys

import pytest
from peft import PeftModel
from safetensors.torch import load_file
import torch

from gemma_particle import runtime
from gemma_particle.model import ContextRow, JOINT2, Native
from gemma_particle.export import peft_target
from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
from test_gemma_binding import assert_equal, tiny_model


def test_paired_native_delivery_and_student(tmp_path, monkeypatch):
    config = dict(model="fixture", model_revision="a" * 40, formulation=JOINT2, updates=2,
                  checkpoints=[1], batch_size=2)
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps(config))
    identity = runtime.model_identity(config)

    def native_model(config, *, checkpointing=True, **_):
        # Match the shared mixing net's constructor across the independent runs.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            return Native(tiny_model(), identity=identity, formulation=JOINT2, rank=16, alpha=8, particles=256,
                          checkpointing=checkpointing)

    monkeypatch.setattr(runtime, "load_native", native_model)
    cache, tasks = tmp_path / "cache", tmp_path / "tasks.jsonl"
    native = native_model(config)
    try:
        rows = [native.prepare(ContextRow((2, 3, i), (2, 9, 3, i), str(i), 0)) for i in range(4, 8)]
        runtime.save_cache(cache, rows, {"model_identity": identity})
    finally:
        native.close()
    tasks.write_text("".join(json.dumps({"instance_id": row.row.instance_id, "split": "train"}) + "\n"
                             for row in rows))

    def run(script, destination, *args):
        path = Path(__file__).parents[1] / "scripts" / script
        monkeypatch.setattr(sys, "argv", [str(path), "--config", str(config_file), "--train-tasks", str(tasks),
                                          "--cache", str(cache), "--device", "cpu", "--out", str(destination),
                                          *args])
        runpy.run_path(str(path), run_name="__main__")

    out = tmp_path / "run"
    run("train.py", out, "--chunk-updates", "1")
    run("train.py", out, "--chunk-updates", "1", "--resume", str(out / "FULL-0001.pt"))
    run("train.py", tmp_path / "reference")
    scheduled = verify_receipt(tmp_path / "reference/RAW-0001/native.safetensors")
    assert scheduled["steps"] == 1
    teacher = out / "RAW-0002" / "native.safetensors"
    receipt = verify_receipt(teacher)
    assert receipt["policy"] == EXPORT_V2
    assert receipt["checkpoint_sha256"] == runtime.file_hash(out / "FULL-0002.pt")
    assert receipt["cache_index_sha256"] == runtime.file_hash(cache / "index.json")
    expected = torch.load(tmp_path / "reference/FULL-0002.pt", weights_only=True)
    full = torch.load(out / "FULL-0002.pt", weights_only=True)
    assert_equal(full, expected)
    delivered = load_file(teacher)
    run("convert_to_peft.py", tmp_path / "student", "--native", str(teacher.parent), "--strength", "0.75")
    conversion = json.loads((tmp_path / "student-conversion.json").read_text())
    assert conversion["provenance"]["teacher_sha256"] == receipt["sha256"]
    assert conversion["provenance"]["export_receipt_sha256"] == runtime.file_hash(str(teacher) + ".export-v2.json")
    student = load_file(tmp_path / "student/adapter_model.safetensors")
    loaded = PeftModel.from_pretrained(tiny_model(), tmp_path / "student").eval()
    ids = torch.tensor([[2, 3, 4]])
    with torch.no_grad():
        logits = loaded(ids).logits
        assert torch.isfinite(logits).all()
        assert not torch.equal(logits, tiny_model()(ids).logits)
    native = native_model(config)
    try:
        runtime.restore_native(native, teacher)
        for name, _, adapter in native.slider.hosts:
            tensor = delivered["adapters." + name.replace(".", "-") + ".up.weight"]
            assert torch.equal(adapter.up.weight, tensor)
            assert torch.equal(student["base_model.model." + peft_target(name) + ".lora_B.weight"], tensor * .75)
        proof = Path(str(teacher) + ".export-v2.json")
        proof.write_text(json.dumps(dict(receipt, steps=1)))
        with pytest.raises(ValueError, match="receipt"):
            runtime.restore_native(native, teacher)
    finally:
        native.close()
