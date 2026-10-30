"""V2 source reconstruction without native runtimes or checkpoint loading."""

import json
import os
from collections.abc import Iterator
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest
import torch

from isoexec.model.v2 import ModelSource, ModelSourceError
from isoexec.runtimes.parallel import trivial_placement


@pytest.fixture
def author_package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    package = tmp_path / "source_test_model"
    package.mkdir()
    # Namespace package: the author needs no __init__.py export file.
    (package / "model.py").write_text(
        "from torch import nn\n"
        "from isoexec.nn import Embedding, LMHead\n"
        "class Model(nn.Module):\n"
        "    def __init__(self, config):\n"
        "        super().__init__()\n"
        "        config.shape['hidden'] = int(config.shape['hidden'])\n"
        "        self.embedding = Embedding(**config.shape)\n"
        "        self.readout = LMHead(**config.shape,\n"
        "                              tied_to=self.embedding.weight)\n"
        "    def forward(self, input_ids, seq):\n"
        "        return self.readout(self.embedding(input_ids) * 0.5)\n"
    )
    (package / "weight.py").write_text("CHECKPOINT_FORMAT = 'fixture'\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    yield package
    for name in tuple(sys.modules):
        if name == package.name or name.startswith(package.name + "."):
            sys.modules.pop(name)


def test_json_worker_reconstructs_the_authored_module_and_preserves_ties(author_package: Path) -> None:
    source = ModelSource(author_package.name)
    assert source.api_version == 2
    assert author_package.name not in sys.modules
    script = """
import json
import sys
from isoexec.model.v2 import ModelSource
from isoexec.models import build_component_model
from isoexec.models.v2 import ModelSource as CatalogSource

data = json.load(sys.stdin)
source = ModelSource.from_dict(data['source'])
assert CatalogSource is ModelSource
assert source.package not in sys.modules
raw = data['raw_config']
model = build_component_model(source, raw)
assert raw['shape']['hidden'] == '8', 'model construction mutated its caller input'
assert type(model).__module__ == source.package + '.model'
assert model.embedding.weight.is_meta
assert model.embedding.weight.shape == (16, 8)
assert model.embedding.weight is model.readout.weight
assert source.package + '.weight' not in sys.modules
assert source.weight_module().CHECKPOINT_FORMAT == 'fixture'
assert not any(name in sys.modules for name in ('vllm', 'megatron', 'sglang'))
import torch
assert not torch.cuda.is_initialized()
"""
    repo = Path(__file__).resolve().parents[4]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(author_package.parent), str(repo))))
    payload = {"source": source.to_dict(), "raw_config": {
        "model_type": "llama", "architectures": ["Model"], "shape": {"hidden": "8", "vocab": 16}}}
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(payload),
        env=env,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_source_data_refuses_invalid_versions_and_fields_without_importing() -> None:
    data = {"package": "unimported_author.decoder", "api_version": 2}
    for version in (1, "2", 2.0):
        with pytest.raises(ModelSourceError, match="api_version must be integer 2"):
            ModelSource.from_dict({**data, "api_version": version})

    for invalid in (None, {"package": data["package"]}, {**data, "model": {}}):
        with pytest.raises(ModelSourceError, match="exactly 'api_version' and 'package'"):
            ModelSource.from_dict(invalid)
    with pytest.raises(ModelSourceError, match="importable dotted Python package"):
        ModelSource.from_dict({**data, "package": "__main__"})
    assert data["package"] not in sys.modules


def test_public_source_build_refuses_discarded_rng_before_weight_loading(
    author_package: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isoexec import api
    from isoexec.model.v2.graph import PipelineError
    from isoexec.ops.table import OpTable

    model_file = author_package / 'model.py'
    model_file.write_text('import torch\n' + model_file.read_text().replace(
        '        return self.readout(self.embedding(input_ids) * 0.5)\n',
        '        hidden = self.embedding(input_ids)\n'
        '        torch.rand_like(hidden)\n'
        '        return self.readout(hidden + torch.rand_like(hidden))\n',
    ))

    def unexpected_weights(*args, **kwargs):
        pytest.fail('Stochastic authored capture must refuse before checkpoint loading')

    monkeypatch.setattr(ModelSource, 'weight_module', unexpected_weights)
    with pytest.raises(PipelineError, match='RNG-effect contract'):
        api.build(ModelSource(author_package.name), host='eager',
                  raw_config={'model_type': 'llama', 'architectures': ['Model'],
                              'shape': {'hidden': 8, 'vocab': 16}},
                  checkpoint='unused.safetensors', placement=trivial_placement(), device='cpu',
                  op_table=OpTable(mode='reference'))


def test_source_and_capture_pin_float_factories_and_restore_native_default_after_failure(
    author_package: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from isoexec.model.v2.capture import capture
    from isoexec.model.v2.tests.test_capture_cpu import Model, example_inputs
    import importlib

    source = ModelSource(author_package.name)
    constructor = importlib.import_module(author_package.name + '.model')
    original_init = constructor.Model.__init__
    seen = []
    def initialize(self, config):
        seen.append(torch.get_default_dtype())
        original_init(self, config)
    monkeypatch.setattr(constructor.Model, '__init__', initialize)
    raw = {'model_type': 'llama', 'architectures': ['Model'], 'shape': {'hidden': 8, 'vocab': 16}}
    prior = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        model = source.build_meta(raw)
        assert seen == [torch.float32] and model.get_parameter('embedding.weight').dtype == torch.bfloat16
        assert torch.get_default_dtype() == torch.bfloat16
        def fail(self, config):
            assert torch.get_default_dtype() == torch.float32
            raise RuntimeError('construction failed')
        monkeypatch.setattr(constructor.Model, '__init__', fail)
        with pytest.raises(RuntimeError, match='construction failed'):
            source.build_meta(raw)
        assert torch.get_default_dtype() == torch.bfloat16
        class ConstantModel(Model):
            def forward(self, input_ids, seq, *, factor=1.0):
                hidden = self.lexicon(input_ids) * torch.tensor(0.1)
                for block in self.units:
                    hidden = block(hidden, seq)
                return self.readout(self.finish(hidden))
        captured = capture(ConstantModel(), example_inputs())
        torch.set_default_dtype(torch.float32)
        repeated = capture(ConstantModel(), example_inputs())
        assert str(captured.program.graph) == str(repeated.program.graph)
        constants = [str(node.target) for node in captured.program.graph.nodes if node.op == 'get_attr']
        assert constants
        for name in constants:
            value, other = captured.program.get_buffer(name), repeated.program.get_buffer(name)
            assert value.dtype == other.dtype == torch.float32 and torch.equal(value, other)
            assert torch.equal(value, torch.tensor(0.1, dtype=torch.float32))
    finally:
        torch.set_default_dtype(prior)

def test_package_errors_distinguish_a_missing_role_config_field_and_dependency(author_package: Path) -> None:
    from isoexec.models import ResolutionError, build_component_model, v1

    # A package string still requests V1. Its file layout must not infer a version.
    with pytest.raises(ResolutionError, match="does not export"):
        build_component_model(author_package.name, {})
    with pytest.raises(ResolutionError, match="V1 construction requires a package string"):
        v1.build_component_model(ModelSource(author_package.name), {})
    with pytest.raises(ModelSourceError, match="model.py and weight.py"):
        ModelSource("missing_source_test_model").build_meta({})
    with pytest.raises(ModelSourceError, match="requires model_type"):
        ModelSource(author_package.name).build_meta({})
    # A missing dependency in an existing weight role keeps its original error.
    (author_package / "weight.py").write_text("import missing_source_test_dependency\n")
    with pytest.raises(ModuleNotFoundError) as error:
        ModelSource(author_package.name).weight_module()
    assert error.value.name == "missing_source_test_dependency"


@pytest.mark.parametrize("operation, host", [("build", "megatron"), ("register", "vllm")])
def test_v2_runtime_entry_requires_source_data_before_v1_config_or_install(
    monkeypatch: pytest.MonkeyPatch, operation: str, host: str,
) -> None:
    from isoexec import api

    def unexpected_v1_entry(*args: object, **kwargs: object) -> None:
        pytest.fail("V2 source entered a V1 config, device, or registration path")

    for name in ("_carrier", "_config_of", "_device", "_register_vllm"):
        monkeypatch.setattr(api, name, unexpected_v1_entry)
    source = ModelSource("unimported_author.decoder")
    with pytest.raises(api.ApiError, match="requires raw_config") as error:
        if operation == "build":
            api.build(source, host=host, placement=trivial_placement())
        else:
            # A V1 carrier beside a V2 source must not bypass source selection.
            api.register(host, model=source, cfg=object())
    assert source.package in str(error.value)
    assert "checkpoint=" in str(error.value)
    assert source.package not in sys.modules


@pytest.mark.parametrize(
    "factory, message",
    [
        ("def Model(config):\n    return object()\n", "must define an nn.Module"),
        (
            "from torch import nn\nclass Model(nn.Linear):\n"
            "    def __init__(self, config): super().__init__(8, 8, device='cpu')\n",
            "parameter 'weight' is on cpu",
        ),
        (
            "import torch\nfrom torch import nn\nclass Model(nn.Module):\n"
            "    def __init__(self, config):\n"
            "        super().__init__()\n"
            "        self.register_buffer('cache', torch.ones(1, device='cpu'))\n",
            "buffer 'cache' is on cpu",
        ),
    ],
)
def test_construction_rejects_non_modules_and_materialized_tensors(
    author_package: Path, factory: str, message: str,
) -> None:
    (author_package / "model.py").write_text(factory)
    with pytest.raises(ModelSourceError, match=message):
        ModelSource(author_package.name).build_meta({
            "model_type": "llama", "architectures": ["Model"], "shape": {"hidden": 8, "vocab": 16}})


@pytest.mark.parametrize("factory, message", [
    (None, None),
    ("def build_aux_loss(raw, **kwargs):\n    raw['nested']['coefficient'] = 0\n    return None\n", None),
    ("build_aux_loss = 7\n", "must be callable"),
    ("def build_aux_loss(raw, **kwargs):\n    return 7\n", "must return a callable or None"),
])
def test_optional_auxiliary_loss_builder_contract_and_private_config(
    author_package: Path, factory: str | None, message: str | None,
) -> None:
    if factory is not None:
        (author_package / "model.py").write_text(factory)
    source = ModelSource(author_package.name)
    raw = {"nested": {"coefficient": 0.25}}
    # Source selection passes these values through; validating their contents
    # belongs to the authored builder. No runtime or checkpoint is constructed.
    arguments: dict[str, Any] = {"metadata": object(), "placement": trivial_placement(),
                                 "aux_outputs": ("custom_observation",)}
    if message is None:
        assert source.build_aux_loss(raw, **arguments) is None
    else:
        with pytest.raises(ModelSourceError, match=message):
            source.build_aux_loss(raw, **arguments)
    assert raw == {"nested": {"coefficient": 0.25}}
