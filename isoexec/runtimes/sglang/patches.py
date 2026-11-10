"""Connect SGLang's weight-update session to the native model's round lifecycle.

SGLang 0.5.23 requires every tensor or distributed load to run between ``begin_weight_update`` and
``end_weight_update``. Opening the session starts the model's update; closing it runs the model's
coverage, applied-byte and packed-storage checks, and a refused round answers ``success=False`` so
the host keeps generation paused. ``ModelRunner.sample`` first lets the model attach full logprob rows,
outside any captured graph. Installed in each scheduler process when the model is built.
"""

from __future__ import annotations

_INSTALLED = False


def _models(manager, selector: str):
    return [runner.model for _, runner in manager._select_runners(selector)]


def _agree(model, error: str | None) -> str | None:
    """Every engine rank must reach the same verdict before the host is answered."""
    import torch

    group = getattr(model, "_weight_update_cpu_group", None)
    if group is None or torch.distributed.get_world_size(group) == 1:
        return error
    verdicts = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(verdicts, error, group=group)
    failures = [f"rank{rank}: {item}" for rank, item in enumerate(verdicts) if item is not None]
    return "; ".join(failures) or None


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    from sglang.srt.managers.io_struct import BeginWeightUpdateReqOutput, EndWeightUpdateReqOutput
    from sglang.srt.managers.scheduler_components.weight_updater import SchedulerWeightUpdaterManager

    begin, end = SchedulerWeightUpdaterManager.begin_weight_update, SchedulerWeightUpdaterManager.end_weight_update

    def begin_weight_update(self, recv_req):
        out = begin(self, recv_req)
        if not out.success:
            return out
        error = None
        for model in _models(self, recv_req.selector):
            if hasattr(model, "start_weight_update"):
                try:
                    model.start_weight_update()
                except Exception as exc:  # noqa: BLE001 -- answered to the host, which stays paused
                    error = f"{type(exc).__name__}: {exc}"
                error = _agree(model, error)
                if error is not None:
                    model._weight_update_failed = True
        return out if error is None else BeginWeightUpdateReqOutput(success=False, message=error)

    def end_weight_update(self, recv_req):
        selector = self._session.selector if self._session is not None else "all"
        out = end(self, recv_req)
        if not out.success:
            return out
        error = None
        for model in _models(self, selector):
            if hasattr(model, "finish_weight_update"):
                try:
                    model.finish_weight_update()
                except Exception as exc:  # noqa: BLE001 -- answered to the host, which stays paused
                    error = f"{type(exc).__name__}: {exc}"
                error = _agree(model, error)
                if error is not None:
                    model._weight_update_failed = True
        return out if error is None else EndWeightUpdateReqOutput(success=False, message=error)

    from sglang.srt.model_executor.model_runner import ModelRunner

    sample = ModelRunner.sample

    def observed_sample(self, logits_output, forward_batch):
        observe = getattr(self.model, "observe_logits", None)
        if observe is not None:
            observe(logits_output)
        return sample(self, logits_output, forward_batch)

    ModelRunner.sample = observed_sample
    SchedulerWeightUpdaterManager.begin_weight_update = begin_weight_update
    SchedulerWeightUpdaterManager.end_weight_update = end_weight_update
    _INSTALLED = True
