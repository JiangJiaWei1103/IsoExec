"""Inference must call the same forward provider without creating a backward context."""
import inspect
import sys
from types import SimpleNamespace

import pytest
import torch

from isoexec.ops.collectives import tp_tree
from isoexec.ops.collectives import trainer as collective
from isoexec.ops.mm import trainer


@pytest.mark.parametrize('fn_name',['mm_trainer','mm_vendored'])
def test_no_grad_keeps_forward_values_and_skips_autograd_function(monkeypatch,fn_name):
    provider=lambda x,b,bias=None:x@b
    monkeypatch.setattr(trainer,'_mm',lambda:SimpleNamespace(matmul_persistent=provider))
    monkeypatch.setattr(trainer,'_vendored_kernel',lambda:provider)
    monkeypatch.setattr(trainer,'_RECORDED',[])
    x=torch.randn(3,4,requires_grad=True);w=torch.nn.Parameter(torch.randn(5,4))
    cls=trainer._MmFn if fn_name=='mm_trainer' else trainer._VendoredMmFn
    with monkeypatch.context() as patch:
        def refuse(*args):raise AssertionError('inference created an unused autograd context')
        patch.setattr(cls,'apply',refuse)
        with torch.no_grad():
            got=getattr(trainer,fn_name)(x,w)
            assert torch.equal(got,provider(x,w.t()))
            assert not got.requires_grad
    got=getattr(trainer,fn_name)(x,w)
    dx,dw=torch.autograd.grad(got.sum(),(x,w))
    torch.testing.assert_close(dx,torch.ones(3,5)@w.detach())
    torch.testing.assert_close(dw,torch.ones(5,3)@x.detach())


def test_no_grad_row_parallel_keeps_the_same_forward(monkeypatch):
    monkeypatch.setattr(collective,'_row_parallel_forward',lambda x,w:x@w.t())
    x=torch.randn(3,4,requires_grad=True);w=torch.nn.Parameter(torch.randn(5,4))
    with monkeypatch.context() as patch:
        def refuse(*args):raise AssertionError('inference created an unused autograd context')
        patch.setattr(collective._RowParallelFn,'apply',refuse)
        with torch.no_grad():
            assert torch.equal(collective.row_parallel_trainer(x,w),x@w.t())
    dx,dw=torch.autograd.grad(collective.row_parallel_trainer(x,w).sum(),(x,w))
    torch.testing.assert_close(dx,torch.ones(3,5)@w.detach())
    torch.testing.assert_close(dw,torch.ones(5,3)@x.detach())


@pytest.mark.parametrize('scattered',[False,True])
def test_no_grad_tp_row_parallel_skips_context_without_changing_training(monkeypatch,scattered):
    def project(x,w,*args,**kwargs):return x@w.t()
    monkeypatch.setitem(sys.modules,'pik.linear',SimpleNamespace(
        row_parallel_linear=project,row_parallel_linear_rs=project))
    from isoexec.ops.collectives import tp_bytes
    monkeypatch.setattr(tp_bytes,'_gather_dim0',lambda dy,tp,group:dy)
    make=tp_tree._make_row_parallel_rs if scattered else tp_tree._make_row_parallel
    fn=make(tp=2,rank=0,group=object(),get_plan=lambda:object())
    cls=inspect.getclosurevars(fn).nonlocals['_Fn']
    x=torch.randn(3,4,requires_grad=True);w=torch.nn.Parameter(torch.randn(5,4))
    with monkeypatch.context() as patch:
        def refuse(*args):raise AssertionError('inference created an unused TP autograd context')
        patch.setattr(cls,'apply',refuse)
        with torch.no_grad():assert torch.equal(fn(x,w),x@w.t())
    dx,dw=torch.autograd.grad(fn(x,w).sum(),(x,w))
    torch.testing.assert_close(dx,torch.ones(3,5)@w.detach())
    torch.testing.assert_close(dw,torch.ones(5,3)@x.detach())
