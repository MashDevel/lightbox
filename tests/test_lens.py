from collections import OrderedDict

import pytest
import torch

from lightbox import Lens, Tracer, resolve_path
from lightbox.lens import LensPortal


class ToyModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, x):
        return self.linear(x)


class MultiInputModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, a, b, scale=1.0):
        return (self.linear(a) + b) * scale


class CountedModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.linear = torch.nn.Linear(3, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.eye(3))

    def forward(self, x):
        self.calls += 1
        return self.linear(x)


def test_output_save_returns_tensor():
    model = ToyModule()
    lens = Lens(model)
    x = torch.randn(2, 3)
    with Tracer(lens, x):
        saved = lens.linear.output.save()
        _ = saved.shape
    assert torch.equal(saved.value, model(x))
    lens.close()


def test_output_swap_changes_result():
    model = ToyModule()
    lens = Lens(model)
    x = torch.randn(1, 3)
    with Tracer(lens, x.clone()) as baseline:
        pass
    assert torch.equal(baseline.result, x)
    replacement = torch.zeros_like(x)
    with Tracer(lens, x.clone()) as altered:
        lens.linear.output.swap(replacement)
    assert torch.equal(altered.result, replacement)
    lens.close()


def test_output_transform_replaces_activation():
    module = torch.nn.Sequential(
        torch.nn.Linear(2, 2, bias=False),
        torch.nn.ReLU(),
        torch.nn.Linear(2, 1, bias=False),
    )
    with torch.no_grad():
        module[0].weight.copy_(torch.eye(2))
        module[2].weight.copy_(torch.ones(1, 2))
    x = torch.tensor([[1.0, -1.0]])
    baseline = module(x)
    with Tracer(module, x) as tracer:
        tracer.lens["1"].output.transform(lambda y: torch.zeros_like(y))
    transformed = tracer.result
    assert torch.any(baseline != 0)
    assert torch.equal(transformed, torch.zeros_like(transformed))


def test_lens_close_removes_hooks():
    model = ToyModule()
    lens = Lens(model)
    assert len(model._forward_pre_hooks) > 0
    assert len(model._forward_hooks) > 0
    assert len(model.linear._forward_pre_hooks) > 0
    assert len(model.linear._forward_hooks) > 0
    lens.close()
    assert len(model._forward_pre_hooks) == 0
    assert len(model._forward_hooks) == 0
    assert len(model.linear._forward_pre_hooks) == 0
    assert len(model.linear._forward_hooks) == 0


def test_lens_context_manager_closes_hooks():
    model = ToyModule()
    with Lens(model):
        pass
    assert len(model._forward_pre_hooks) == 0
    assert len(model._forward_hooks) == 0


def test_lazy_lens_defers_child_hooks():
    module = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Linear(3, 3))
    lens = Lens(module, lazy=True)
    assert len(module[0]._forward_pre_hooks) == 0
    _ = lens["0"]
    assert len(module[0]._forward_pre_hooks) > 0
    lens.close()


def test_children_named_like_api_do_not_shadow_portals():
    class CollidingModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.output = torch.nn.Linear(3, 3, bias=False)
            self.inputs = torch.nn.Linear(3, 3, bias=False)

        def forward(self, x):
            return self.output(self.inputs(x))

    module = CollidingModule()
    lens = Lens(module)
    assert isinstance(lens.output, LensPortal)
    assert isinstance(lens.inputs, LensPortal)
    output_child = lens["output"]
    inputs_child = lens["inputs"]
    assert output_child.module is module.output
    assert inputs_child.module is module.inputs
    assert resolve_path(lens, "output").module is module.output
    assert resolve_path(lens, "inputs").module is module.inputs
    lens.close()


def test_inputs_support_index_and_kwarg_mutation():
    model = MultiInputModule()
    lens = Lens(model)
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[4.0, 5.0, 6.0]])
    with Tracer(lens, a.clone(), b.clone(), scale=2.0) as tracer:
        lens.inputs[0] = torch.zeros_like(a)
        lens.inputs["scale"] = 3.0
    result = tracer.result
    expected = (model.linear(torch.zeros_like(a)) + b) * 3.0
    assert torch.equal(result, expected)
    lens.close()


def test_inputs_first_property_and_set_first():
    model = MultiInputModule()
    lens = Lens(model)
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[4.0, 5.0, 6.0]])
    zero = torch.zeros_like(a)
    expected = (model.linear(zero) + b) * 3.0
    with Tracer(lens, a.clone(), b.clone(), scale=2.0) as tracer:
        lens.inputs.set_first(zero)
        lens.inputs.assign("scale", 3.0)
        result = tracer.result
    assert torch.equal(result, expected)
    assert torch.equal(lens.inputs.first, zero)
    lens.close()


def test_inputs_transform_none_is_noop():
    model = MultiInputModule()
    lens = Lens(model)
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[4.0, 5.0, 6.0]])
    baseline = model(a, b, scale=2.0)
    with Tracer(lens, a, b, scale=2.0) as tracer:
        lens.inputs.transform(lambda data: None)
    result = tracer.result
    assert torch.equal(result, baseline)
    lens.close()


def test_output_save_negative_offset_returns_previous_event():
    model = CountedModule()
    lens = Lens(model)
    x = torch.randn(1, 3)
    with Tracer(lens, x):
        current = lens.linear.output.save()
        previous = None
        _ = current.value
        previous = lens.linear.output.save(offset=-1)
        same = previous.value
    assert model.calls == 1
    assert torch.equal(current.value, same)
    lens.close()


def test_multiple_input_output_saves_run_once():
    model = CountedModule()
    lens = Lens(model)
    x = torch.randn(1, 3)
    with Tracer(lens, x):
        saved_inputs = lens.linear.inputs.save()
        saved_output = lens.linear.output.save()
        output_value = saved_output.value
        input_value = saved_inputs.value
    assert model.calls == 1
    args, kwargs = input_value
    assert torch.equal(args[0], x)
    assert torch.equal(output_value, x @ model.linear.weight.t())
    lens.close()


def test_inputs_swap_replaces_layer_argument():
    module = torch.nn.Sequential(
        OrderedDict(
            (
                ("layer1", torch.nn.Linear(3, 3, bias=False)),
                ("layer2", torch.nn.Linear(3, 3, bias=False)),
            )
        )
    )
    with torch.no_grad():
        module.layer1.weight.copy_(torch.eye(3))
        module.layer2.weight.copy_(torch.eye(3))
    x = torch.randn(2, 3)
    baseline = module(x)
    with Tracer(module, x) as tracer:
        tracer.lens.layer1.inputs = ((torch.zeros_like(x),), {})
    swapped = tracer.result
    assert torch.allclose(baseline, x)
    assert torch.allclose(swapped, torch.zeros_like(x))


def test_inputs_transform_chain_applies_in_order():
    module = torch.nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        module.weight.copy_(torch.eye(2))
    x = torch.tensor([[1.0, 2.0]])

    def scale(data):
        args, kwargs = data.materialize()
        return ((args[0] * 2,), kwargs)

    def shift(data):
        args, kwargs = data.materialize()
        return ((args[0] + 1,), kwargs)

    with Tracer(module, x) as tracer:
        tracer.lens.inputs.transform(scale)
        tracer.lens.inputs.transform(shift)
    result = tracer.result
    expected = module((x * 2) + 1)
    assert torch.allclose(result, expected)


def test_inputs_transform_accepts_functioninputs():
    model = MultiInputModule()
    a = torch.tensor([[1.0, 2.0, 3.0]])
    b = torch.tensor([[4.0, 5.0, 6.0]])
    expected = (model.linear(a * 0.5) + b) * 2.0
    with Tracer(model, a.clone(), b.clone(), scale=2.0) as tracer:
        tracer.lens.inputs.transform(lambda data: data.set_first(data.first() * 0.5))
    result = tracer.result
    assert torch.allclose(result, expected)


def test_save_negative_offset_requires_previous_event():
    model = ToyModule()
    lens = Lens(model)
    x = torch.randn(1, 3)
    with Tracer(lens, x):
        with pytest.raises(IndexError):
            lens.linear.output.save(offset=-1)
    with Tracer(lens, x):
        current = lens.linear.output.save()
        current_value = current.value
        previous = lens.linear.output.save(offset=-1)
        assert torch.equal(previous.value, current_value)
    lens.close()


def test_lazy_lens_supports_deep_transform():
    class EncoderLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Linear(3, 3, bias=False)
            with torch.no_grad():
                self.self_attn.weight.copy_(torch.eye(3))

        def forward(self, x):
            return self.self_attn(x)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([EncoderLayer()])

        def forward(self, x):
            return self.layers[0](x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder()
            self.proj = torch.nn.Linear(3, 1, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.ones(1, 3))

        def forward(self, x):
            return self.proj(self.encoder(x))

    model = Model()
    lens = Lens(model, lazy=True)
    x = torch.tensor([[1.0, 2.0, 3.0]])
    baseline = model(x)
    with Tracer(lens, x) as tracer:
        lens["encoder"]["layers"]["0"]["self_attn"].output.transform(lambda y: y * 0)
    result = tracer.result
    assert torch.any(baseline != 0)
    assert torch.equal(result, torch.zeros_like(result))
    lens.close()


def test_walk_lists_modules_and_resolve_path():
    module = torch.nn.Sequential(
        torch.nn.Linear(4, 4),
        torch.nn.ReLU(),
        torch.nn.Linear(4, 2),
    )
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        entries = {path for path, _ in tracer.lens.walk()}
        target = resolve_path(tracer.lens, "2")
    assert entries == {"", "0", "1", "2"}
    assert isinstance(target.module, torch.nn.Linear)
