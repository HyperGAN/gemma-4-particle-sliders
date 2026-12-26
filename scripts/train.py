"""Run a bounded chunk of the source-locked conditional response game; exact resume."""
import argparse
import json
import math
from pathlib import Path
import time

import torch
from gemma_particle.data import read_jsonl
from gemma_particle.model import DEFAULT_PRESET, PAIRED_FORMULATIONS, make_game, Prepared
from gemma_particle.runtime import export_native, load_native, load_cache, model_identity, save_native, file_hash
from particle_sliders.export_v2 import EXPORT_V2, RAW

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--config', type=Path, default=None)
p.add_argument('--cache', type=Path, required=True)
p.add_argument('--train-tasks', type=Path, default=Path('data/splits-v1/train.jsonl'))
p.add_argument('--preset', choices=[DEFAULT_PRESET, 'rhbi_optimized', 'empf'], default=DEFAULT_PRESET)
p.add_argument('--out', type=Path, required=True)
p.add_argument('--device', required=True)
p.add_argument('--memory-fraction', type=float, default=.25)
p.add_argument('--chunk-updates', type=int, default=64)
p.add_argument('--resume', type=Path)
p.add_argument('--lr', type=float, help='base rate for Unified v20 or EMPF; preserve the preset critic and bank multipliers')
p.add_argument('--gpu-native-polar', action='store_true', help='explicit RHBI CUDA execution derivative; recorded in signature')
args = p.parse_args()
if not 1 <= args.chunk_updates <= 1024:
    raise ValueError('bounded positive chunk size required')
if args.lr is not None and (args.preset not in (DEFAULT_PRESET, 'empf') or not math.isfinite(args.lr) or args.lr <= 0):
    raise ValueError('a finite positive base-rate override is supported for Unified v20 and EMPF')
default_config = 'paired-pilot.json' if args.preset == DEFAULT_PRESET else 'pilot.json'
config = json.loads((args.config or Path('configs') / default_config).read_text())
tasks = read_jsonl(args.train_tasks)
if any(r['split'] != 'train' for r in tasks):
    raise ValueError('TRAIN manifest required')
if args.out.exists() and not args.resume:
    raise FileExistsError('existing run requires its exact checkpoint')
rows, index = load_cache(args.cache, identity=model_identity(config), train_ids={r['instance_id'] for r in tasks})
native = load_native(config, device=args.device, memory_fraction=args.memory_fraction)
try:
    rows = [Prepared(row.row, row.target.to(native.particles.device), row.neutral.to(native.particles.device)) for row in rows]
    game = make_game(native, rows, preset=args.preset, steps=config['updates'], batch=config['batch_size'],
                     optimizer_dense_profile='gpu_native_polar' if args.gpu_native_polar else 'recipe',
                     recipe_overrides={'lr': args.lr} if args.lr is not None else None)
    args.out.mkdir(parents=True, exist_ok=True)
    policy = EXPORT_V2 if native.formulation in PAIRED_FORMULATIONS else RAW
    if args.resume:
        pin = json.loads(args.resume.with_suffix('.json').read_text())
        if file_hash(args.resume) != pin['sha256']:
            raise ValueError('checkpoint hash mismatch')
        if pin.get("export_policy", RAW) not in (RAW, policy):
            raise ValueError("checkpoint export policy differs")
        policy = pin.get("export_policy", RAW)
        # RNG packets remain CPU ByteTensors even for CUDA generators. The
        # public game/optimizer loaders own parameter and state placement.
        game.load_state_dict(torch.load(args.resume, map_location='cpu', weights_only=True))
    target_step = min(game.completed_steps + args.chunk_updates, config['updates'])
    while game.completed_steps < target_step:
        start = time.monotonic()
        metrics = game.step()
        metrics['wall_seconds'] = time.monotonic() - start
        with (args.out/'updates.jsonl').open('a') as stream:
            stream.write(json.dumps(metrics)+'\n')
        print(json.dumps(metrics), flush=True)
        step = game.completed_steps
        deliver = policy == EXPORT_V2 and (step == target_step or step in config.get("checkpoints", ()))
        if step % 64 == 0 or step == target_step or deliver:
            checkpoint = args.out/f'FULL-{step:04d}.pt'
            if checkpoint.exists():
                raise FileExistsError('checkpoint already exists')
            torch.save(game.state_dict(), checkpoint)
            pin = dict(sha256=file_hash(checkpoint), steps=step, export_policy=policy)
            checkpoint.with_suffix('.json').write_text(json.dumps(pin, indent=2)+'\n')
            path = args.out/f'RAW-{step:04d}'
            if deliver:
                export_native(path, native, game, checkpoint_sha256=pin["sha256"],
                              cache_index_sha256=file_hash(args.cache / "index.json"))
            else:
                save_native(path, native, game_signature=game.signature, completed_steps=step)
finally:
    native.close()
