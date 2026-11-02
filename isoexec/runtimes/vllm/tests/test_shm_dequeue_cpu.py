"""CPU tests for copying out-of-band buffers out of vLLM's shared-memory ring before it is reused."""

import pickle
import sys
import types
from contextlib import contextmanager

import numpy as np
import pytest


def _write(slot: bytearray, obj) -> None:
    """Lay ``obj`` out in ``slot`` as vLLM 0.30 ``MessageQueue.enqueue`` does without overflow."""
    buffers = [b""]

    def out_of_band(buffer):
        raw = buffer.raw()
        if len(raw) < 1024 * 1024:
            return True
        buffers.append(raw)
        return False

    buffers[0] = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL, buffer_callback=out_of_band)
    slot[0], slot[1:3], offset = 0, len(buffers).to_bytes(2, "big"), 3
    for buffer in buffers:
        slot[offset : offset + 4] = len(buffer).to_bytes(4, "big")
        slot[offset + 4 : offset + 4 + len(buffer)] = buffer
        offset += 4 + len(buffer)


@pytest.fixture
def fake_shm(monkeypatch):
    for name in ("vllm", "vllm.distributed", "vllm.distributed.device_communicators"):
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    module = types.ModuleType("vllm.distributed.device_communicators.shm_broadcast")

    def from_bytes_big(value):
        return int.from_bytes(value, byteorder="big")

    class MessageQueue:
        """One local reader over one reusable ring slot; ``dequeue`` is vLLM 0.30's local-reader body."""

        def __init__(self):
            self.slot = bytearray(32 << 20)
            self._is_local_reader = True

        @contextmanager
        def acquire_read(self, timeout=None, indefinite=False):
            with memoryview(self.slot) as buf:
                yield buf

        def dequeue(self, timeout=None, indefinite=False):
            with self.acquire_read(timeout, indefinite) as buf:
                offset = 3
                buf_count = from_bytes_big(buf[1:offset])
                all_buffers = []
                for i in range(buf_count):
                    buf_offset = offset + 4
                    buf_len = from_bytes_big(buf[offset:buf_offset])
                    offset = buf_offset + buf_len
                    all_buffers.append(buf[buf_offset:offset])
                return pickle.loads(all_buffers[0], buffers=all_buffers[1:])

    module.from_bytes_big = from_bytes_big
    module.MessageQueue = MessageQueue
    monkeypatch.setitem(sys.modules, module.__name__, module)
    # With vLLM installed, ``from package import shm_broadcast`` reads the package attribute first.
    monkeypatch.setattr(sys.modules["vllm.distributed.device_communicators"], "shm_broadcast", module, raising=False)
    return module


# Eight logprobs=-1 rows of a 248,320-token vocabulary, as one decode step returns them.
ROWS = np.arange(8 * 248_321, dtype=np.int64).reshape(8, 248_321)


def test_the_defect_the_patch_exists_for(fake_shm):
    queue = fake_shm.MessageQueue()
    _write(queue.slot, {"rows": ROWS})
    received = queue.dequeue()
    _write(queue.slot, {"rows": -ROWS})  # the worker reuses the slot for a later step
    assert not np.array_equal(received["rows"], ROWS)


def test_received_arrays_keep_their_values_after_the_slot_is_reused(fake_shm):
    from isoexec.runtimes.vllm.vllm_patches import patch_vllm_shm_dequeue

    assert patch_vllm_shm_dequeue() is True
    assert patch_vllm_shm_dequeue() is True  # idempotent: the replacement is not replaced again
    queue = fake_shm.MessageQueue()
    _write(queue.slot, {"rows": ROWS, "token": 7})
    received = queue.dequeue()
    _write(queue.slot, {"rows": -ROWS, "token": 8})
    assert np.array_equal(received["rows"], ROWS) and received["token"] == 7


def test_a_vllm_that_copies_or_moved_keeps_its_own_dequeue(fake_shm, capsys):
    from isoexec.runtimes.vllm.vllm_patches import patch_vllm_shm_dequeue

    def owns(self, timeout=None, indefinite=False):  # vLLM >= 0.32 (#61000)
        return [bytearray(buffer) for buffer in ()]

    fake_shm.MessageQueue.dequeue = owns
    assert patch_vllm_shm_dequeue() is True and fake_shm.MessageQueue.dequeue is owns

    def moved(self, timeout=None):  # a signature this patch does not know
        return None

    fake_shm.MessageQueue.dequeue = moved
    assert patch_vllm_shm_dequeue() is False and fake_shm.MessageQueue.dequeue is moved
    assert "[ISOEXEC-SHM-DEQUEUE] NOT INSTALLED" in capsys.readouterr().out
