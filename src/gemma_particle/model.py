"""Native Gemma 4 final-state binding using the shared routed projection.

No loss or optimizer mathematics live here. Gemma 4 omits K/V projections in
KV-sharing layers; targets follow the actual native module tree.
"""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import hashlib
import math

import torch
from torch import nn
from particlegan import init, get_recipe
from particle_sliders.routed_projection import TinyParticleProjection
from particle_sliders.backends import AdapterParameters, checkpoint_with_adapter_scale
from .source_identity import require_core_source


DEFAULT_PRESET = "unified_v17"
JOINT2 = "particle-joint2-r16-v1"  # fresh paired training: the joint2 leaderboard winner
CYCLE28 = "anima-2b-v2"  # archived paired RAWs and checkpoints
PAIRED_FORMULATIONS = (JOINT2, CYCLE28)


def text_trunk(model):
    matches = [(name, module) for name, module in model.named_modules()
               if getattr(getattr(module, "config", None), "model_type", None) in ("gemma4_text", "gemma4_unified_text")
               and hasattr(module, "layers") and hasattr(module, "embed_tokens")]
    if len(matches) != 1:
        raise ValueError("exactly one native Gemma 4 text trunk required")
    return matches[0]


class Slider(nn.Module):
    def __init__(self, model, *, rank=8, alpha=8, particles=128, particle_width=4, seed=0, host_profile='float-linear', formulation=None):
        super().__init__()
        if particle_width != 4:
            raise ValueError("shared TinyParticleProjection requires four-dimensional particles")
        if host_profile=='float-linear':
            host_type=nn.Linear
        elif host_profile=='frozen-ct-w4g32':
            from .ct_linear import FrozenCTLinear
            host_type=FrozenCTLinear
        else:
            raise ValueError('unqualified projection host profile')
        self.host_profile=host_profile
        prefix, trunk = text_trunk(model)
        self.formulation = formulation
        device = next(trunk.parameters()).device
        from particle_sliders.anima_v2 import Cycle28Projection
        from particle_sliders.joint2 import SharedNetProjection
        if formulation in PAIRED_FORMULATIONS:
            # Fresh paired runs train the joint2 winner; archived anima-2b-v2 (cycle28) RAWs still load.
            from particle_sliders import anima_v2, joint2
            if (rank, alpha, particles, particle_width) != (16, 8, 256, 4):
                raise ValueError("The paired profiles require rank 16, alpha 8 and a shared 256 × 4 particle bank")
            profile = joint2 if formulation == JOINT2 else anima_v2
            self.particles = profile.shared_particles(device=device)
            if formulation == JOINT2:
                # One shared mixing net for every branch, owned and saved here once.
                self.net = joint2.shared_net(device=device)
        elif formulation is None:
            self.particles = nn.Parameter(torch.randn(particles, particle_width, device=device))
            holder = get_recipe('rhbi_optimized', num_particles=particles, z_dim=particle_width).make_prior()
            init.deterministic_orthogonal_(holder, seed=seed)
            with torch.no_grad():
                self.particles.copy_(holder.z.to(self.particles))
        else:
            raise ValueError(f"Unknown Gemma training formulation {formulation!r}")
        self.adapters = nn.ModuleDict()
        self.hosts = []
        self.union_forwards = []
        self.rank, self.alpha = rank, alpha
        try:
            for i, layer in enumerate(trunk.layers):
                for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    host = getattr(layer.self_attn, projection, None)
                    if host is None:
                        continue
                    owner = getattr(host.forward, "__self__", None)
                    if (type(host) is not host_type or isinstance(owner, TinyParticleProjection)
                            or isinstance(owner, (Cycle28Projection, SharedNetProjection))):
                        raise ValueError("unwrapped projection matching the explicit host profile required")
                    name = f"{prefix}.layers.{i}.self_attn.{projection}"
                    if formulation:
                        branch_seed = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:15], 16)
                        with torch.random.fork_rng(devices=[]):
                            torch.random.default_generator.manual_seed(branch_seed)
                            if formulation == JOINT2:
                                adapter = SharedNetProjection(name, host, self.particles, self.net)
                            else:
                                adapter = Cycle28Projection(name, host, self.particles)
                    else:
                        adapter = TinyParticleProjection(name, host, self.particles, rank=rank, alpha=alpha)
                    self.hosts.append((name, host, adapter))
                    key = name.replace(".", "-")
                    self.adapters[key] = adapter
                    adapter.to(device=host.weight.device, dtype=torch.float32)
                    if formulation:
                        continue
                    branch_seed = int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:15], 16)
                    init.deterministic_orthogonal_(adapter, seed=branch_seed)
            if not self.hosts:
                raise ValueError("no native attention targets")
        except BaseException:
            self.close()
            raise

    @contextmanager
    def scaled(self, strength):
        strength = float(strength)
        if not math.isfinite(strength):
            raise ValueError("finite slider strength required")
        old = [adapter.multiplier for _, _, adapter in self.hosts]
        try:
            for _, _, adapter in self.hosts:
                adapter.multiplier = strength
            yield self
        finally:
            for (_, _, adapter), value in zip(self.hosts, old):
                adapter.multiplier = value

    def clear_union(self):
        for host, branch, forward in self.union_forwards:
            if host.forward is not forward:
                raise RuntimeError("foreign forward mutation; cannot detach merged slider")
        for host, branch, _ in self.union_forwards:
            host.forward = branch.forward
        self.union_forwards.clear()

    def close(self):
        self.clear_union()
        for _, host, adapter in reversed(self.hosts):
            if host.forward == adapter.forward:
                host.forward = adapter.org_forward
            elif host.forward != adapter.org_forward:
                raise RuntimeError("foreign forward mutation; cannot detach slider")
        self.hosts.clear()


@dataclass(frozen=True)
class ContextRow:
    neutral_ids: tuple[int, ...]
    positive_ids: tuple[int, ...]
    instance_id: str
    decision: int


@dataclass(frozen=True)
class Prepared:
    row: ContextRow
    target: torch.Tensor
    neutral: torch.Tensor


class Native:
    def __init__(self, model, *, identity, checkpointing=False, activation_storage='device',
                 checkpoint_profile='block', **slider_options):
        if not identity:
            raise ValueError("pinned pretrained identity or explicit CPU fixture identity required")
        if activation_storage not in ('device', 'cpu') or (activation_storage == 'cpu' and not checkpointing):
            raise ValueError('CPU activation storage requires block checkpointing')
        if checkpoint_profile not in ('block', 'nested_attention_mlp','nested_positional_attention_mlp') or (checkpoint_profile != 'block' and not checkpointing):
            raise ValueError('nested attention/MLP checkpoints require block checkpointing')
        self.formulation = slider_options.get("formulation")
        self.source_cohort = require_core_source(self.formulation)
        self.activation_storage=activation_storage
        self.checkpoint_profile=checkpoint_profile
        self.last_activation_storage=None
        self.model, self.identity = model, dict(identity)
        self.packed_weight_storage='device'
        if slider_options.get('host_profile')=='frozen-ct-w4g32':
            from .ct_linear import FrozenCTLinear
            profiles={module.packed_storage for module in model.modules() if isinstance(module,FrozenCTLinear)}
            if len(profiles)!=1:raise ValueError('one consistent packed weight storage profile required')
            self.packed_weight_storage=profiles.pop()
        self._flags = [(p, p.requires_grad) for p in model.parameters()]
        self._modes = [(m, m.training) for m in model.modules()]
        self._handles = []
        self.slider = None
        _, self.trunk = text_trunk(model)
        self.width = self.trunk.config.hidden_size
        if self.formulation:
            from particle_sliders.joint2 import PG_SOURCE_PROFILE
            from particle_sliders.engine import validate_engine_domain as validate_current
            validate_current((1, self.width), response_domain="continuous_vector",
                             pg_source_profile=PG_SOURCE_PROFILE, penalty_input_domain="continuous")
        else:
            from .response_engine import validate_engine_domain
            validate_engine_domain((1, self.width), response_domain="continuous_vector", penalty_input_domain="continuous")
        model.eval().requires_grad_(False)
        try:
            self.slider = Slider(model, **slider_options)
            self.network = AdapterParameters(self.slider.named_parameters(), self.slider.scaled)
            if checkpointing:
                checkpoint=checkpoint_with_adapter_scale
                if checkpoint_profile=='nested_positional_attention_mlp':
                    from .checkpoint_inputs import checkpoint_with_positional_inputs
                    checkpoint=checkpoint_with_positional_inputs
                for layer in self.trunk.layers:
                    self._handles.append(checkpoint(layer, self.network))
                    if checkpoint_profile != 'block':
                        for subblock in (layer.self_attn, layer.mlp):
                            self._handles.append(checkpoint(subblock, self.network))
        except BaseException:
            self.close()
            raise

    @property
    def particles(self):
        return self.network.particles

    def hidden(self, ids, *, strength=1):
        if not ids or any(type(token) is not int or token < 0 for token in ids):
            raise ValueError("nonempty nonnegative token IDs required")
        tokens = torch.tensor([ids], device=self.trunk.embed_tokens.weight.device)
        storage=nullcontext()
        if self.activation_storage=='cpu' and torch.is_grad_enabled():
            from .activation_storage import CPUActivationStorage
            storage=CPUActivationStorage()
        with storage, self.network.scaled(strength):
            result = self.trunk(input_ids=tokens, attention_mask=torch.ones_like(tokens), use_cache=False, return_dict=True)
        self.last_activation_storage=dict(storage.stats) if hasattr(storage,'stats') else None
        response = result.last_hidden_state[:, -1, :].float()
        if response.shape != (1, self.width) or not torch.isfinite(response).all():
            raise ValueError("invalid native response")
        return response

    def prepare(self, row):
        if row.neutral_ids == row.positive_ids:
            raise ValueError("teacher instruction must change the context")
        with torch.no_grad():
            return Prepared(row, self.hidden(row.positive_ids, strength=0).detach().clone(),
                            self.hidden(row.neutral_ids, strength=0).detach().clone())

    def generated(self, prepared):
        return self.hidden(prepared.row.neutral_ids, strength=1)

    def metadata(self):
        options = {"formulation": self.formulation} if self.formulation else {}
        return {**options, "protocol": "gemma4-matched-assistant-decision-engine-v1", "model_identity": self.identity,
                "source_cohort":self.source_cohort,
                "activation_storage":self.activation_storage,
                "response": "full native final hidden state", "adapter_names": list(self.network.names),
                "host_profile":self.slider.host_profile,
                "target_convention": "same question and observed history; teacher has selected behavioral system instruction",
                "ema_decay": None,
                **({'packed_weight_storage':self.packed_weight_storage} if self.packed_weight_storage!='device' else {}),
                **({'checkpoint_profile':self.checkpoint_profile} if self.checkpoint_profile != 'block' else {})}

    def close(self):
        for handle in reversed(self._handles):
            handle.close()
        self._handles.clear()
        if self.slider is not None:
            self.slider.close()
        for parameter, flag in self._flags:
            parameter.requires_grad_(flag)
        for module, mode in self._modes:
            module.training = mode


class Critic(nn.Module):
    def __init__(self, width, *, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width * 2, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        init.deterministic_orthogonal_(self, seed=1)

    def forward(self, response, condition):
        return self.net(torch.cat((response, condition), dim=1)).squeeze(-1)


def make_game(native, rows, *, preset=DEFAULT_PRESET, steps=1024, batch=8, **options):
    if native.slider.union_forwards:
        raise ValueError("Merged Gemma sliders are inference artifacts")
    if native.formulation == JOINT2:
        from particle_sliders.joint2 import JointComparatorCritic, initialize_fresh, pair_condition
        from particle_sliders.joint2_game import Joint2Game
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            critic = JointComparatorCritic(native.width).to(native.particles.device)
        initialize_fresh(native.slider, critic, particles=native.particles, seed=0,
                         cohort_id="gemma-native-joint2", source_identity=native.identity)
        conditions = pair_condition(torch.cat([p.target for p in rows]), torch.cat([p.neutral for p in rows]))
        return Joint2Game(native, rows, critic, particles=native.particles, conditions=conditions,
                          preset=preset, total_steps=steps, batch_size=batch, seed=0,
                          response_domain="continuous_vector", **options)
    if native.formulation == CYCLE28:
        # Archived anima-2b-v2 runs keep their original game so their checkpoints resume.
        from particle_sliders.anima_v2 import PairedFormCritic, initialize_fresh, pair_condition
        from particle_sliders.anima_v2_game import AnimaV2Game
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            critic = PairedFormCritic(native.width).to(native.particles.device)
        initialize_fresh(native.slider, critic, particles=native.particles, seed=0,
                         cohort_id="gemma-native-anima-v2", source_identity=native.identity)
        conditions = pair_condition(torch.cat([p.target for p in rows]), torch.cat([p.neutral for p in rows]))
        return AnimaV2Game(native, rows, critic, particles=native.particles, conditions=conditions,
                           preset=preset, total_steps=steps, batch_size=batch, seed=0,
                           response_domain="continuous_vector", **options)
    critic = Critic(native.width).to(device=native.particles.device, dtype=torch.float32)
    from .response_engine import ConditionalResponseEngine
    return ConditionalResponseEngine(native, rows, critic, particles=native.particles,
                            conditions=torch.cat([p.neutral for p in rows]), preset=preset,
                            total_steps=steps, batch_size=batch, seed=0, ema_decay=None,
                            response_domain="continuous_vector", penalty_input_domain="continuous", **options)
