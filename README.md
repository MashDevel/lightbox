# LightBox

**LightBox** is a tiny, practical toolkit for **mechanistic interpretability** of PyTorch models.  
It wraps modules in **lenses** so you can **inspect, cache, transform, or replace** values flowing through a model.

---

## Contents

- [Install](#install)
- [Quickstart](#quickstart)
- [Core Concepts](#core-concepts)
  - [Lens](#lens)
  - [Tracer](#tracer)
  - [Portals: `.inputs` and `.output`](#portals-inputs-and-output)
- [Common Tasks (Recipes)](#common-tasks-recipes)
  - [Capture activations](#capture-activations)
  - [Ablate / replace activations](#ablate--replace-activations)
  - [Modify module inputs](#modify-module-inputs)
  - [Cache many layers at once](#cache-many-layers-at-once)
  - [Edit gradients in place](#edit-gradients-in-place)
  - [Work with big models (lazy lenses)](#work-with-big-models-lazy-lenses)
  - [Find module paths quickly](#find-module-paths-quickly)
- [API Cheat Sheet](#api-cheat-sheet)
- [FAQ / Gotchas](#faq--gotchas)

---

## Install

LightBox targets **Python 3.10+** and **PyTorch ≥ 2.1**.

```bash
git clone https://github.com/MashDevel/lightbox.git
uv add path/to/lightbox
```

---

## Quickstart

```python
import torch
from lightbox import Tracer

# A tiny model
model = torch.nn.Sequential(
    torch.nn.Linear(4, 4),
    torch.nn.ReLU(),
    torch.nn.Linear(4, 2)
)
x = torch.randn(1, 4)

# 1) Trace a single forward pass
with Tracer(model, x) as tracer:
    # 2) Point to modules via the tracer’s lens
    #    (Sequential children are named "0", "1", "2", …)
    h = tracer.lens["1"].output.save()           # save ReLU output
    tracer.lens["2"].output.transform(lambda y:  # ablate final layer output on the fly
        torch.zeros_like(y)
    )
# Tracer exits, forward has run exactly once

print("ReLU activation shape:", h.value.shape)   # read your saved value
print("Ablated output:", tracer.result)          # the final model output you modified
```

That’s the LightBox pattern:

- Wrap your model in a **`Tracer`** context ⇒ one clean forward.
- Navigate the model with its **`lens`**.
- Use `.inputs` / `.output` **portals** to **save**, **swap**, or **transform** values—safely and composably.

---

## Core Concepts

### Lens

A **Lens** is a thin wrapper around a `torch.nn.Module`. It registers **pre** and **post** forward hooks so you can interact with a layer’s **inputs** and **output**. Lenses mirror your module tree:

```python
from lightbox import Lens

lens = Lens(model)              # or Lens(model, lazy=True) for large models
print(lens.linear)              # child lenses follow module names
print(lens["0"])                # or by index/name strings for Sequential etc.
```

> **Lifecycle:** Lenses attach hooks on creation and remove them on `.close()`. When you create a `Tracer` from a raw module (not a pre‑made Lens), the tracer owns the lens and cleans it up automatically.

### Tracer

A **Tracer** runs your model **exactly once** (unless you ask for values early), and it gives you an **event bus** to coordinate saves & transforms.

```python
with Tracer(model, *args, **kwargs) as tracer:
    ...
result = tracer.result
```

- Entering the context **activates** LightBox.
- Exiting the context guarantees the forward has completed once, and hooks are cleaned up.

### Portals: `.inputs` and `.output`

Every lens exposes two **portals**:

- `lens.inputs` → pre‑forward **arguments** (wrapped as a `FunctionInputs`)
- `lens.output` → post‑forward **output**

Each portal supports:

- `save(offset=0)` → returns a **SavedValue** you can read later via `.value`
- `swap(value, offset=0)` → **replace** the value for that event
- `transform(fn, offset=0)` → **mutate** the value via a function

For `.inputs`, you also get convenience methods:

- `first` / `set_first(value)` – get or set the first positional arg
- `assign(key, value)` – set a kwarg
- Indexing sugar: `lens.inputs[0] = ...`, `lens.inputs["scale"] = ...`

> **Offsets:** Advanced usage for modules that run multiple times in one forward (e.g., recurrence). `offset=-1` refers to the **previous** occurrence.

---

## Common Tasks (Recipes)

### Capture activations

```python
with Tracer(model, x) as tracer:
    saved = tracer.lens["2"].output.save()  # final layer output
# later
y = saved.value
```

### Ablate / replace activations

**Safest pattern:** transform with a function so you don’t need the shape ahead of time.

```python
with Tracer(model, x) as tracer:
    tracer.lens["1"].output.transform(lambda y: torch.zeros_like(y))  # set ReLU output to 0
y_ablate = tracer.result
```

You can also mutate by index:

```python
with Tracer(model, x) as tracer:
    tracer.lens["2"].output[:, :] = 0  # works for tensor-like outputs
```

### Modify module inputs

```python
from lightbox import Tracer

class MultiInput(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Linear(3, 3, bias=False)

    def forward(self, a, b, scale=1.0):
        return (self.proj(a) + b) * scale

m = MultiInput()
a = torch.randn(1, 3)
b = torch.randn(1, 3)

with Tracer(m, a, b, scale=2.0) as tracer:
    # Replace first positional arg and a kwarg
    tracer.lens.inputs[0] = torch.zeros_like(a)
    tracer.lens.inputs["scale"] = 3.0

y = tracer.result
```

Or compose input transforms:

```python
def scale_first(data):
    return data.set_first(data.first() * 0.5)  # returns a new FunctionInputs

with Tracer(m, a, b, scale=2.0) as tracer:
    tracer.lens.inputs.transform(scale_first)
```

### Cache many layers at once

**Cache** collects values for many modules in one shot and returns a structured view.

```python
with Tracer(model, x) as tracer:
    cache = tracer.cache(
        modules=["0", "2"],        # string paths or Lens objects
        include_inputs=True,
        include_output=True,
        device="cpu",              # optionally move values as they are cached
    )

# After the trace, access your values:
h0_out = cache["0"].output
lin2_in_args, lin2_in_kwargs = cache["2"].inputs

# Move an existing cache to another device
cache_cpu = cache.to("cpu")
```

> If a target module is called multiple times in one forward, `.inputs`/`.outputs` become **lists**. Use `.raw_inputs()` / `.raw_outputs()` to access the underlying `SavedValue`s.

### Edit gradients in place

Override or surgically edit gradients **during backprop**—no custom autograd Function required.

```python
import torch
from lightbox import grad

x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
loss = (x * 3).sum()

with grad(x) as ctx:
    ctx.value[:] = 0.0       # override the entire gradient
    # or: ctx.value[1] = 0.0  # edit a slice
    loss.backward()

assert torch.allclose(x.grad, torch.zeros_like(x))
```

Conveniences:

- `ctx.ready` — `True` once the gradient has flowed.
- `ctx.grad` — the **edited** gradient.
- `ctx.original` — the **pre‑edit** gradient (after backward).

You can also schedule edits **after** `.backward()`; LightBox updates the held copy so you can read `ctx.value.data` consistently.

### Work with big models (lazy lenses)

For very large models, avoid registering hooks everywhere at once:

```python
from lightbox import Lens, Tracer

lens = Lens(model, lazy=True)     # children materialize on first access

with Tracer(lens, x) as tracer:
    # Reach into deep submodules on demand
    lens["encoder"]["layers"]["0"]["self_attn"].output.transform(lambda y: y * 0.0)
```

### Find module paths quickly

List all named submodules and their LightBox paths:

```python
with Tracer(model, x) as tracer:
    for path, mod in tracer.lens.walk():
        print(path, "->", mod.__class__.__name__)
```

Or resolve a path string directly:

```python
from lightbox import resolve_path

target = resolve_path(tracer.lens, "encoder.layers.0.mlp.fc_in")
target.output.save()
```

---

## API Cheat Sheet

### Top‑level imports

```python
from lightbox import Lens, Tracer, grad, resolve_path, to_device
```

### `Lens`

- `Lens(module, name=None, parent=None, root=None, lazy=None)`
- Properties  
  - `.module` → original `torch.nn.Module`  
  - `.path` → dot path (e.g., `"encoder.layers.0.attn"`)  
  - `.inputs` / `.output` → **portals** (see below)
- Methods  
  - `.__getitem__(key)` / `.__getattr__(name)` → navigate children  
  - `.walk()` → `(path, module)` pairs across the tree  
  - `.close()` → remove all hooks  
  - `.source` → best‑effort `forward` source (may be empty)

### Portals (`Lens.inputs`, `Lens.output`)

- `.save(offset=0) -> SavedValue`
- `.swap(value, offset=0) -> None`
- `.transform(fn, offset=0) -> None`
- `.value` → last recorded value (outside an active tracer)  
- **Inputs‑only extras**  
  - `.first` (read‑only)  
  - `.set_first(value)`  
  - `.assign(key, value)`  
  - Indexing: `inputs[0] = ...`, `inputs["kw"] = ...`

### `Tracer`

- `Tracer(target: Module|Lens, *args, **kwargs)`
- Context manager methods: `__enter__`, `__exit__`
- Properties  
  - `.lens` → the root lens  
  - `.ran: bool` → whether the forward has executed  
  - `.result` → model’s return (forces run if needed)
- Methods  
  - `.run()` → force execution  
  - `.cache(modules=None, include_inputs=False, include_output=True, device=None) -> CacheResult`  
  - `.call_args() -> (args, kwargs)`  
  - `.close()` → deactivate and remove hooks

### `CacheResult` & `CacheEntry`

- `cache["path"].input(s) / output(s)` → value(s) or list of values
- `.raw_inputs()` / `.raw_outputs()` → `List[SavedValue]`
- `.to(device)` → move all tensors to a device

### `grad(tensor)`

- Context manager that intercepts `tensor.grad` during backward
- Inside:  
  - `ctx.value.set(t)` or `ctx.value[...] = ...` to schedule edits  
  - `ctx.grad` / `ctx.original` / `ctx.ready`

### Utilities

- `resolve_path(lens, "a.b.0.c") -> Lens`
- `to_device(mapping, device) -> dict` — recursively move tensors in a mapping

---

## FAQ / Gotchas

**Q: When do I need a `Tracer`?**  
**A:** Any **swap** or **transform** must happen **inside** an active `Tracer` context. A plain `Lens` can *read* the last recorded values, but cannot schedule new edits.

**Q: Does calling `.value` trigger a forward pass?**  
**A:** Calling `.value` on a **SavedValue** will trigger execution if the forward hasn’t run yet. Accessing `.value` on a **portal** (e.g., `lens.output.value`) requires that a value was already recorded (e.g., by a previous trace); otherwise it raises.

**Q: “Offsets”?**  
**A:** If a module runs multiple times within a single forward (e.g., inside a loop), `offset=-1` on `.save()` refers to the **previous** occurrence. Most simple models call each layer once; in that case, negative offsets before the first save will error by design.

**Q: Who cleans up hooks?**  
**A:** If you create a `Tracer` from a raw module (`Tracer(model, ...)`), the tracer owns the lens and removes hooks on exit. If you pass an existing `Lens` into `Tracer`, **you** own it and should call `lens.close()` when done (or use it as a context manager).

**Q: Devices?**  
**A:** `Tracer.cache(..., device="cpu")` captures tensors already moved. You can also call `.to("cuda")` on the returned `CacheResult`. The `to_device` helper moves nested mappings of tensors.

---
