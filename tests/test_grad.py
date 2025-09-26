import torch

from lightbox import grad


def test_grad_override_zeroes_gradient():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x * 2).sum()
    with grad(x) as ctx:
        assert not ctx.ready
        ctx.value.set(torch.zeros_like(x))
        y.backward()
    assert torch.equal(x.grad, torch.zeros_like(x))


def test_grad_slice_assignment_updates_value():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = (x * 3).sum()
    with grad(x) as ctx:
        ctx.value[1] = torch.tensor(0.0)
        y.backward()
    assert torch.isclose(x.grad[1], torch.tensor(0.0))
    assert ctx.ready


def test_grad_slice_assignment_handles_noncontiguous_slices():
    base = torch.arange(6.0).reshape(2, 3)
    x = base.clone().detach().requires_grad_(True)
    y = x.sum()
    with grad(x) as ctx:
        ctx.value[:, ::2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        y.backward()
    expected = torch.ones_like(x)
    expected[:, ::2] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    assert torch.equal(x.grad, expected)


def test_grad_slice_assignment_broadcasts_scalars():
    base = torch.arange(6.0).reshape(2, 3)
    x = base.clone().detach().requires_grad_(True)
    y = x.sum()
    with grad(x) as ctx:
        ctx.value[:, 1:] = torch.tensor(2.5)
        y.backward()
    expected = torch.ones_like(x)
    expected[:, 1:] = torch.tensor(2.5)
    assert torch.equal(x.grad, expected)


def test_grad_full_slice_assignment_overrides_gradient():
    weights = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    loss = (weights * 3).sum()
    with grad(weights) as ctx:
        ctx.value[:] = 0
        loss.backward()
    assert torch.equal(weights.grad, torch.zeros_like(weights))


def test_grad_late_schedule_updates_after_backward():
    weights = torch.tensor([1.0, 2.0], requires_grad=True)
    loss = (weights.square()).sum()
    with grad(weights) as ctx:
        loss.backward()
        ctx.value[:] = 1
        updated = ctx.value.data.clone()
    assert torch.equal(weights.grad, torch.ones_like(weights))
    assert torch.equal(updated, torch.ones_like(weights))
