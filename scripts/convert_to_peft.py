"""Fit a PEFT approximation of a native checkpoint on TRAIN activations."""
import argparse
import hashlib
import json
from pathlib import Path
from gemma_particle.data import read_jsonl
from gemma_particle.runtime import pilot_config,load_native, load_cache, model_identity, restore_native, file_hash
from gemma_particle.export import collect_activations, export_peft
from gemma_particle.conversion_probe import validate_probe

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--config', type=Path, default=None)
p.add_argument('--native', type=Path, required=True)
p.add_argument('--cache', type=Path, required=True)
p.add_argument('--train-tasks', type=Path, default=Path('data/splits-v1/train.jsonl'))
p.add_argument('--out', type=Path, required=True)
p.add_argument('--device', required=True)
p.add_argument('--memory-fraction', type=float, default=.25)
p.add_argument('--tokens-per-layer', type=int, default=256)
p.add_argument('--strength', type=float, default=1)
p.add_argument('--probe-contexts',type=Path,help='explicit issue-only TRAIN probe packet, disjoint from all fitting tasks')
args = p.parse_args()
config = json.loads((args.config or pilot_config(args.native)).read_text())
tasks = read_jsonl(args.train_tasks)
if any(row['split'] != 'train' for row in tasks):
    raise ValueError('TRAIN manifest required')
rows, _ = load_cache(args.cache, identity=model_identity(config), train_ids={r['instance_id'] for r in tasks})
ids = sorted({r.row.instance_id for r in rows}, key=lambda v: hashlib.sha256(v.encode()).hexdigest())
probe_rows=None
if args.probe_contexts:
    fit_ids=ids
    probe_packet=json.loads(args.probe_contexts.read_text())
    if probe_packet.get('train_manifest_sha256')!=file_hash(args.train_tasks):
        raise ValueError('conversion probe TRAIN manifest differs')
    probe_rows=validate_probe(probe_packet,response_identity=model_identity(config),
                              train_ids={r['instance_id'] for r in tasks},fit_ids=set(fit_ids))
    probe_ids=sorted({r.instance_id for r in probe_rows})
else:
    if len(ids) < 2:
        raise ValueError('two TRAIN tasks or an explicit disjoint issue-only probe packet required')
    fit_ids, probe_ids = ids[:max(1,len(ids)*3//4)], ids[max(1,len(ids)*3//4):]
native = load_native(config, device=args.device, memory_fraction=args.memory_fraction, checkpointing=False)
try:
    teacher = restore_native(native, args.native)
    metadata_path = (args.native if args.native.is_dir() else args.native.parent) / "native.json"
    fit = collect_activations(native, [r.row for r in rows if r.row.instance_id in fit_ids], tokens_per_layer=args.tokens_per_layer)
    probe = collect_activations(native, probe_rows if probe_rows is not None else
                               [r.row for r in rows if r.row.instance_id in probe_ids], tokens_per_layer=args.tokens_per_layer)
    receipt = export_peft(native, fit, probe, args.out, base_model_name=config['model'], strength=args.strength,
        provenance={'fit_task_ids':fit_ids, 'probe_task_ids':probe_ids, 'task_split':'TRAIN only',
                    'activation_sampling':'evenly spaced tokens across evenly budgeted input rows; v2',
                    'probe_contexts_sha256':file_hash(args.probe_contexts) if args.probe_contexts else None,
                    'teacher_sha256':teacher["sha256"], 'export_receipt_sha256':teacher.get("export_receipt_sha256"),
                    'native_metadata_sha256':file_hash(metadata_path), 'cache_index_sha256':file_hash(args.cache/'index.json')})
    print(json.dumps(receipt, indent=2))
finally:
    native.close()
