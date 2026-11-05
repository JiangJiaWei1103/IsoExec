"""Real V1 checkpoint/profile/alias paths; no native GPU execution claim."""

from copy import deepcopy
from dataclasses import replace
import json

import pytest
import torch

from isoexec.models.v1.registry import component_model_for, config_for
from isoexec.models.execution_profile import ExecutionProfile
from isoexec.models.qwen3_5_35b_a3b.config import TINY_DENSE_HF
from isoexec.models.qwen3_5_35b_a3b.config import import_hf as schema_import
from isoexec.models.qwen3_5_35b_a3b.component_weights import hf_dialect_map, hf_key_to_logical
from isoexec.models.qwen3_5_35b_a3b.model import Model
from isoexec.runtimes.megatron.tests._weights import hf_weights
from isoexec.runtimes.parallel import StageRows, shard_component, trivial_placement
from isoexec.ops.table import OpTable
from isoexec.schema import Axis
from isoexec.sync.receiver import WeightUpdate
from isoexec.checks.weights import WeightDigest, WeightDigestMismatch


def _checkpoint(tmp_path):
    raw = deepcopy(TINY_DENSE_HF)
    raw['tie_word_embeddings'] = True
    raw['text_config']['mtp_num_hidden_layers'] = 1
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(raw))
    return path, path.read_bytes()


def test_explicit_model_owned_profile_preserves_original_checkpoint_and_default(tmp_path):
    path, original = _checkpoint(tmp_path)
    with pytest.raises(ValueError, match='tied head beside MTP'):
        component_model_for(str(tmp_path))
    with pytest.raises(ValueError, match='does not execute MTP'):
        component_model_for(str(tmp_path), execution_profile=ExecutionProfile(mtp=True))
    profile = ExecutionProfile(text_only=True, mtp=False)
    model = component_model_for(str(tmp_path), execution_profile=profile)
    assert isinstance(model, Model)
    schema = config_for(str(tmp_path), execution_profile=profile)
    assert schema.mtp is None and schema.tied_head
    assert not model.mtp and model.lm.head.weight is model.lm.embed.weight
    assert len(model.lm.layers) == len(schema.layers) == 4
    assert path.read_bytes() == original


def test_tied_terminal_stage_loads_owner_checkpoint_and_syncs_real_alias(tmp_path):
    path, original = _checkpoint(tmp_path)
    profile = ExecutionProfile(text_only=True, mtp=False)
    schema = config_for(str(tmp_path), execution_profile=profile)
    weights = hf_weights(schema)
    # Real declared auxiliary key vocabulary stays in the checkpoint even
    # though the effective execution profile excludes those modules.
    auxiliary = {key: value for key, value in hf_weights(schema_import(TINY_DENSE_HF)).items()
                 if key.startswith('mtp.')}
    assert 'mtp.fc.weight' in auxiliary
    weights.update(auxiliary)
    owner = weights['model.language_model.embed_tokens.weight']
    model = component_model_for(str(tmp_path), execution_profile=profile)
    assert isinstance(model, Model)
    placement = replace(trivial_placement(side='engine'), pp=Axis(2, 1))
    model = shard_component(model, placement, device='cpu', weights=weights,
                            stage_rows=StageRows(range(2, 4), False, True), op_table=OpTable(mode='reference'))
    assert isinstance(model, Model)
    assert model.lm.embed is None
    assert torch.equal(model.lm.head.weight, owner)
    assert set(auxiliary) <= set(getattr(model, 'shard_report')['ignored_hf_keys'])
    assert path.read_bytes() == original
    incoming = owner + torch.tensor(0.125, dtype=torch.bfloat16)
    # Only the canonical owner is sent; the receiving PP stage really writes
    # its independently allocated output Parameter and audits that storage.
    required = WeightUpdate(model, version='run:1').required
    params = dict(model.named_parameters())
    payload = [('lm.embed.weight', incoming)] + [(name, parameter.detach().clone())
               for name, parameter in params.items() if name != 'lm.head.weight']
    assert 'lm.embed.weight' in required and 'lm.head.weight' not in required
    digest = WeightDigest()
    for name, tensor in payload:
        digest.update(name, tensor)
    update = WeightUpdate(model, version='run:1')
    update.apply(payload)
    receipt = update.finish(digest.hexdigest(), refresh=False)
    assert torch.equal(model.lm.head.weight, incoming)
    assert receipt['updated'] == len(required)
    model.lm.head.weight.data[0, 0] += 1
    with pytest.raises(WeightDigestMismatch, match='changed after sync'):
        update.verify_after_wake()


def test_mtp_off_loader_ignores_only_owner_declared_auxiliary_keys_and_preserves_held_default(tmp_path):
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(TINY_DENSE_HF))
    original = path.read_bytes()
    full = hf_weights(config_for(str(tmp_path)))
    held = component_model_for(str(tmp_path))
    assert isinstance(held, Model) and len(held.mtp) == 1
    declared = hf_dialect_map(held)
    assert 'mtp.' not in declared.ignored_prefixes
    assert hf_key_to_logical('mtp.fc.weight', declared) == ('mtp.0.proj.weight',)
    held = shard_component(held, trivial_placement(side='trainer'), device='cpu', weights=full,
                           op_table=OpTable(mode='reference'))
    assert isinstance(held, Model)
    assert torch.equal(held.get_parameter('mtp.0.proj.weight'), full['mtp.fc.weight'])
    assert not any(key.startswith('mtp.') for key in getattr(held, 'shard_report')['ignored_hf_keys'])
    profile = ExecutionProfile(mtp=False)
    off = component_model_for(str(tmp_path), execution_profile=profile)
    assert isinstance(off, Model)
    declared = hf_dialect_map(off)
    assert 'mtp.' in declared.ignored_prefixes
    assert hf_key_to_logical('mtp.fc.weight', declared) is None
    off = shard_component(off, trivial_placement(side='engine'), device='cpu', weights=full,
                          op_table=OpTable(mode='reference'))
    assert isinstance(off, Model) and not off.mtp
    assert set(key for key in full if key.startswith('mtp.')) <= set(getattr(off, 'shard_report')['ignored_hf_keys'])
    assert torch.equal(off.lm.embed.weight, full['model.language_model.embed_tokens.weight'])
    assert torch.equal(off.lm.head.weight, full['lm_head.weight'])
    assert path.read_bytes() == original
    fresh = component_model_for(str(tmp_path), execution_profile=profile)
    with pytest.raises(ValueError, match='unknown HF weight key'):
        shard_component(fresh, trivial_placement(side='engine'), device='cpu',
                        weights={**full, 'model.language_model.layers.0.unknown.weight': torch.ones(1)},
                        op_table=OpTable(mode='reference'))
    fresh = component_model_for(str(tmp_path), execution_profile=profile)
    with pytest.raises(ValueError, match='logical tensors not loaded'):
        shard_component(fresh, trivial_placement(side='engine'), device='cpu',
                        weights={key: value for key, value in full.items() if key != 'model.language_model.embed_tokens.weight'},
                        op_table=OpTable(mode='reference'))
