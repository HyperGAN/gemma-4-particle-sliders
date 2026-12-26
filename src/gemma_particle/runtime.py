"""Pinned Gemma loading and safe, tensor-only cache/artifact serialization."""
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .model import Native, ContextRow, Prepared


def file_hash(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024**2), b''):
            value.update(chunk)
    return value.hexdigest()


def model_identity(config):
    revision = config.get("model_revision")
    if not isinstance(revision, str) or len(revision) != 40:
        raise ValueError("model revision must be a pinned commit")
    attention=config.get('attn_implementation','eager')
    if attention not in ('eager','sdpa'):
        raise ValueError('qualified attention implementation must be eager or sdpa')
    identity={"repo": config["model"], "revision": revision, "dtype": "bfloat16", 'attn_implementation':attention}
    if config.get('frozen_quantization'):
        if config['frozen_quantization']!='ct-w4g32':raise ValueError('unqualified frozen quantization format')
        identity['weight_format']='ct-w4g32'
    return identity


def pilot_config(artifact=None):
    """Select a pilot for the recorded RAW schema when the caller omits --config."""
    if artifact is not None:
        artifact = Path(artifact)
        metadata = (artifact if artifact.is_dir() else artifact.parent) / "native.json"
        if metadata.is_file() and json.loads(metadata.read_text()).get("schema") == "gemma4-native-slider-v1":
            return Path("configs/pilot.json")
    return Path("configs/paired-pilot.json")


def load_native(config, *, device, memory_fraction=.25, checkpointing=True):
    from .source_identity import require_core_source
    require_core_source(config.get("formulation"))
    activation_storage=config.get('activation_storage','device') if checkpointing else 'device'
    if activation_storage not in ('device','cpu'):
        raise ValueError('unqualified activation storage profile')
    checkpoint_profile=config.get('checkpoint_profile','block') if checkpointing else 'block'
    if checkpoint_profile not in ('block','nested_attention_mlp','nested_positional_attention_mlp'):
        raise ValueError('unqualified checkpoint profile')
    from transformers import AutoModelForImageTextToText,CompressedTensorsConfig
    identity = model_identity(config)
    device = torch.device(device)
    quantized=config.get('frozen_quantization')=='ct-w4g32'
    packed_storage=config.get('packed_weight_storage','device')
    if packed_storage not in ('device','cpu') or (packed_storage!='device' and not quantized):
        raise ValueError('CPU packed weight storage requires the frozen CT host')
    quant_options={}
    if quantized:
        from .ct_linear import verify_ct_sources,replace_compressed_linears,place_cpu_packed_compute
        verify_ct_sources()
        quant_options['quantization_config']=CompressedTensorsConfig(run_compressed=True)
    if device.type == 'cuda':
        limit=.75 if quantized else .5
        if not 0 < memory_fraction <= limit:
            raise ValueError(f"shared GPU memory fraction must be positive and at most {limit}")
        torch.cuda.set_device(device)
        free,total=torch.cuda.mem_get_info(device)
        if total*memory_fraction>free-8*1024**3:
            raise ValueError('requested memory cap would leave less than 8 GiB of observed GPU headroom')
        torch.cuda.set_per_process_memory_fraction(memory_fraction, device)
    elif device.type != 'cpu':
        raise ValueError("CPU or explicitly shared CUDA device required")
    load_device='cpu' if packed_storage=='cpu' else str(device)
    model = AutoModelForImageTextToText.from_pretrained(identity['repo'], revision=identity['revision'],
        dtype=torch.bfloat16, attn_implementation=identity['attn_implementation'], device_map=load_device,**quant_options)
    if quantized:
        replace_compressed_linears(model,packed_storage=packed_storage)
        if packed_storage=='cpu':place_cpu_packed_compute(model,device)
    return Native(model, identity=identity, checkpointing=checkpointing, activation_storage=activation_storage,
                  checkpoint_profile=checkpoint_profile, formulation=config.get("formulation"),
                  rank=config['rank'], alpha=config['alpha'],
                  host_profile='frozen-ct-w4g32' if quantized else 'float-linear',
                  particles=config['particles'], particle_width=config['particle_width'], seed=config['seed'])


def save_cache(path, rows, metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError("cache is immutable")
    if len(rows) < 2:
        raise ValueError("at least two native response rows required")
    path.mkdir(parents=True)
    save_file({"target": torch.cat([p.target for p in rows]).detach().float().cpu().contiguous(),
               "neutral": torch.cat([p.neutral for p in rows]).detach().float().cpu().contiguous()}, path/'responses.safetensors')
    index = {"schema": "gemma4-matched-response-cache-v1", "metadata": metadata,
             "responses_sha256": file_hash(path/'responses.safetensors'),
             "rows": [dict(neutral_ids=list(p.row.neutral_ids), positive_ids=list(p.row.positive_ids),
                           instance_id=p.row.instance_id, decision=p.row.decision) for p in rows]}
    (path/'index.json').write_text(json.dumps(index, indent=2)+'\n')
    return index


def load_cache(path, *, identity, train_ids, device='cpu'):
    path = Path(path)
    index = json.loads((path/'index.json').read_text())
    if index['schema'] != 'gemma4-matched-response-cache-v1' or index['metadata']['model_identity'] != identity:
        raise ValueError("cache schema or pinned model mismatch")
    if file_hash(path/'responses.safetensors') != index['responses_sha256']:
        raise ValueError("cache tensors changed")
    tensors = load_file(path/'responses.safetensors', device=str(device))
    if (set(tensors) != {'target', 'neutral'} or tensors['target'].shape != tensors['neutral'].shape
            or tensors['target'].ndim != 2 or len(tensors['target']) != len(index['rows'])
            or any(not torch.isfinite(t).all() for t in tensors.values())):
        raise ValueError("cache tensor schema/values differ")
    rows = []
    for i, record in enumerate(index['rows']):
        if record['instance_id'] not in train_ids:
            raise ValueError("non-TRAIN cache row")
        row = ContextRow(tuple(record['neutral_ids']), tuple(record['positive_ids']), record['instance_id'], record['decision'])
        rows.append(Prepared(row, tensors['target'][i:i+1], tensors['neutral'][i:i+1]))
    return rows, index


def _paired_schema(formulation):
    """RAW sidecar schema and geometry: joint2 for fresh runs, anima-2b-v2 for archived RAWs."""
    if formulation == "particle-joint2-r16-v1":
        from particle_sliders.joint2 import geometry
        return "gemma4-native-joint2", geometry
    from particle_sliders.anima_v2 import geometry
    return "gemma4-native-anima-v2", geometry


def export_native(path, native, game, *, checkpoint_sha256, cache_index_sha256):
    """Materialize the delivery candidate without changing the saved training state."""
    from particle_sliders.export_v2 import export_weights
    if game.backend is not native or game.completed_steps < 1:
        raise ValueError("expected the trained native Gemma game")
    with export_weights(game, adapter=native.slider,
                        groups=lambda i, row: row.row.instance_id) as receipt:
        return save_native(path, native, game_signature=game.signature, completed_steps=game.completed_steps,
                           export_receipt=dict(receipt, steps=game.completed_steps,
                                               checkpoint_sha256=checkpoint_sha256,
                                               cache_index_sha256=cache_index_sha256))


def save_native(path, native, *, game_signature, completed_steps, export_receipt=None):
    path = Path(path)
    if native.slider.union_forwards:
        raise ValueError("Reuse the existing single-file Gemma union for export")
    if path.exists():
        raise FileExistsError("native inference artifact is immutable")
    path.mkdir(parents=True)
    weights = path / "native.safetensors"
    stamp = {"export_policy": export_receipt["policy"]} if export_receipt is not None else None
    save_file({k: v.detach().cpu().contiguous() for k, v in native.slider.state_dict().items()}, weights,
              metadata=stamp)
    metadata = {"schema": "gemma4-native-slider-v1", "model_identity": native.identity,
                "rank": native.slider.rank, "alpha": native.slider.alpha,
                "bank_shape": list(native.particles.shape), "completed_steps": completed_steps,
                "game_signature": game_signature, "weights": "raw", "ema_decay": None,
                "sha256": file_hash(path/'native.safetensors')}
    if native.formulation:
        schema, geometry = _paired_schema(native.formulation)
        metadata.update(schema=schema, formulation=native.formulation, geometry=geometry())
    if export_receipt is not None:
        from particle_sliders.export_v2 import write_receipt
        write_receipt(weights, export_receipt)
        metadata.update(stamp, export_receipt_sha256=file_hash(str(weights) + ".export-v2.json"))
    (path/'native.json').write_text(json.dumps(metadata, indent=2)+'\n')
    return metadata


def restore_native(native, path):
    path = Path(path)
    if path.is_file():
        with safe_open(path, framework="pt", device="cpu") as stream:
            is_merged = "particle_slider_union" in (stream.metadata() or {})
        if is_merged:
            from .merge import restore_union
            return restore_union(native, path)
        if path.name != 'native.safetensors':
            raise ValueError("Gemma RAW loading expects native.safetensors and native.json")
        path = path.parent
    metadata = json.loads((path/'native.json').read_text())
    if native.formulation:
        from particle_sliders.paired_profiles import paired_profile
        schema, _ = _paired_schema(native.formulation)
        signature = metadata.get("game_signature", {})
        geometry = metadata.get("geometry")
        if (metadata.get("formulation") != native.formulation or not isinstance(signature, dict)
                or signature.get("formulation", geometry) != geometry
                or not paired_profile(native.formulation).matches_raw_geometry(
                    geometry, pg_version=signature.get("pg_version", ...))):
            raise ValueError("Gemma RAW paired architecture differs")
    else:
        schema = "gemma4-native-slider-v1"
    if (metadata['schema'] != schema or metadata['model_identity'] != native.identity
            or metadata['rank'] != native.slider.rank or metadata['alpha'] != native.slider.alpha
            or metadata['bank_shape'] != list(native.particles.shape)
            or metadata['weights'] != 'raw' or metadata['ema_decay'] is not None
            or metadata['sha256'] != file_hash(path/'native.safetensors')):
        raise ValueError('native inference artifact identity differs')
    weights = path / "native.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as stream:
        stamp = stream.metadata() or {}
    if "export_policy" in stamp or "export_policy" in metadata:
        from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
        receipt = verify_receipt(weights)
        if (stamp.get("export_policy") != EXPORT_V2 or metadata.get("export_policy") != EXPORT_V2
                or receipt.get("steps") != metadata["completed_steps"]
                or metadata.get("export_receipt_sha256") != file_hash(str(weights) + ".export-v2.json")):
            raise ValueError("Gemma export receipt differs from the delivered teacher")
    native.slider.load_state_dict(load_file(weights, device=str(native.particles.device)), strict=True)
    native.slider.clear_union()
    return metadata
