import pytest
import torch

from lightbox import Lens, Tracer


class CounterModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x):
        self.calls += 1
        return self.linear(x)


def test_tracer_runs_module_once():
    module = CounterModule()
    x = torch.randn(2, 3)
    with Tracer(module, x) as tracer:
        tracer.run()
    assert module.calls == 1
    _ = tracer.result
    _ = tracer.result
    assert module.calls == 1


def test_saved_value_triggers_execution():
    module = CounterModule()
    lens = Lens(module)
    x = torch.randn(1, 3)
    with Tracer(lens, x) as tracer:
        saved = lens.linear.output.save()
        _ = saved.value
        assert tracer.ran
    assert module.calls == 1
    lens.close()


def test_tracer_close_cleans_up_hooks():
    module = CounterModule()
    tracer = Tracer(module, torch.randn(2, 3))
    tracer.close()
    assert len(module._forward_pre_hooks) == 0
    assert len(module._forward_hooks) == 0
    with pytest.raises(RuntimeError):
        tracer.run()


def test_tracer_close_respects_external_lens():
    module = CounterModule()
    lens = Lens(module)
    tracer = Tracer(lens, torch.randn(2, 3))
    tracer.close()
    assert len(module._forward_pre_hooks) > 0
    assert len(module._forward_hooks) > 0
    lens.close()
