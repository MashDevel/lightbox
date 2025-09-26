import torch

from lightbox import Lens, Tracer


class CacheModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = torch.nn.Linear(4, 4)
        self.linear2 = torch.nn.Linear(4, 2)

    def forward(self, x):
        hidden = self.linear1(x)
        return self.linear2(hidden)


class NestedAttnModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = torch.nn.Linear(4, 4)

    def forward(self, x):
        return self.attn(x)


class PathModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear1 = torch.nn.Linear(4, 4)
        self.layer1 = torch.nn.ModuleList([NestedAttnModule()])
        self.linear2 = torch.nn.Linear(4, 2)

    def forward(self, x):
        hidden = self.linear1(x)
        attn = self.layer1[0](hidden)
        return self.linear2(attn)


def test_cache_collects_requested_modules():
    module = CacheModule()
    lens = Lens(module)
    x = torch.randn(1, 4)
    with Tracer(lens, x) as tracer:
        cache = tracer.cache([lens.linear1, lens.linear2], include_inputs=True, include_output=True)
        entry1 = cache[lens.linear1.path]
        entry2 = cache[lens.linear2.path]
        _ = entry1.output
        _ = entry2.output
    assert entry1.output.shape == (1, 4)
    assert entry2.output.shape == (1, 2)
    assert entry1.input.args[0].shape == (1, 4)


def test_cache_defaults_to_root_module():
    module = CacheModule()
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        cache = tracer.cache(include_inputs=False, include_output=True)
        root_path = tracer.lens.path
        entry = cache[root_path]
        _ = entry.output
    assert entry.output.shape == (1, 2)


def test_cache_resolves_string_paths():
    module = PathModule()
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        cache = tracer.cache(["linear1", "linear2", "layer1.0.attn"], include_inputs=True, include_output=True)
        linear1 = cache["linear1"]
        linear2 = cache["linear2"]
        attn = cache["layer1.0.attn"]
        _ = linear1.output
        _ = linear2.output
        _ = attn.outputs
    assert linear1.output.shape == (1, 4)
    assert linear2.output.shape == (1, 2)
    assert attn.output.shape == (1, 4)
    args, kwargs = attn.inputs
    assert torch.equal(args[0], linear1.output)


def test_cache_materializes_inputs_and_outputs_after_context():
    module = CacheModule()
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        cache = tracer.cache(["linear1", "linear2"], include_inputs=True, include_output=True)
    linear1 = cache["linear1"]
    linear2 = cache["linear2"]
    args1, kwargs1 = linear1.inputs
    args2, kwargs2 = linear2.inputs
    assert isinstance(args1[0], torch.Tensor)
    assert isinstance(args2[0], torch.Tensor)
    assert isinstance(linear1.outputs, torch.Tensor)
    assert isinstance(linear2.outputs, torch.Tensor)
    assert isinstance(kwargs1, dict)
    assert isinstance(kwargs2, dict)


def test_cache_collect_with_device_argument():
    module = CacheModule()
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        cache = tracer.cache(["linear1"], include_output=True, device="cpu")
        value = cache["linear1"].output
        assert value.device.type == "cpu"


def test_cache_result_to_converts_values():
    module = CacheModule()
    x = torch.randn(1, 4)
    with Tracer(module, x) as tracer:
        cache = tracer.cache(["linear1"], include_output=True)
    moved = cache.to("cpu")
    assert moved is not cache
    assert moved["linear1"].output.device.type == "cpu"
