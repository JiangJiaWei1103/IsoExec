from types import ModuleType

from isoexec.runtimes.vllm.fla_compat import _NEW_OPS, _NEW_ROOT, _OLD_OPS, _OLD_ROOT, _OP_MODULES
from isoexec.runtimes.vllm.fla_compat import install_fla_namespace_compat


def test_relocated_fla_tree_is_aliased_without_replacing_new_modules():
    layers = ModuleType("vllm.model_executor.layers")
    new_root = ModuleType(_NEW_ROOT)
    new_ops = ModuleType(_NEW_OPS)
    canonical = {
        "vllm.model_executor.layers": layers,
        _NEW_ROOT: new_root,
        _NEW_OPS: new_ops,
        **{f"{_NEW_OPS}.{name}": ModuleType(f"{_NEW_OPS}.{name}") for name in _OP_MODULES},
    }

    def fake_import(name: str):
        if name == _OLD_OPS:
            raise ModuleNotFoundError(name=_OLD_ROOT)
        return canonical[name]

    aliases: dict[str, ModuleType] = {}
    assert install_fla_namespace_compat(import_module=fake_import, modules=aliases) is True
    assert aliases[_OLD_ROOT] is new_root
    assert aliases[_OLD_OPS] is new_ops
    assert layers.fla is new_root
    for name in _OP_MODULES:
        assert aliases[f"{_OLD_OPS}.{name}"] is canonical[f"{_NEW_OPS}.{name}"]


def test_existing_fla_tree_is_left_unchanged():
    old_ops = ModuleType(_OLD_OPS)
    calls: list[str] = []

    def fake_import(name: str):
        calls.append(name)
        assert name == _OLD_OPS
        return old_ops

    aliases: dict[str, ModuleType] = {}
    assert install_fla_namespace_compat(import_module=fake_import, modules=aliases) is False
    assert calls == [_OLD_OPS]
    assert aliases == {}
