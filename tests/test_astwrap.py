import ast
import asyncio
import contextlib
import inspect

from lightbox.tracer.astwrap import _find_with_node, build_trace_block


def _capture_sync_source() -> str:
    with contextlib.nullcontext():
        outer_only = "outer_only"
        with contextlib.nullcontext():
            inner_only = "inner_only"
            frame = inspect.currentframe()
            if frame is None:
                raise RuntimeError("no frame")
            try:
                block = build_trace_block(frame)
            finally:
                del frame
            return block.source
    raise RuntimeError("unreachable")


@contextlib.asynccontextmanager
async def _async_nullcontext():
    yield None


async def _capture_async_source() -> str:
    async with _async_nullcontext():
        async_marker = "async_marker"
        async with _async_nullcontext():
            inner_async = "inner_async"
            frame = inspect.currentframe()
            if frame is None:
                raise RuntimeError("no frame")
            try:
                block = build_trace_block(frame)
            finally:
                del frame
            return block.source
    raise RuntimeError("unreachable")


def test_build_trace_block_uses_innermost_with():
    source = _capture_sync_source()
    assert "outer_only" not in source
    assert "inner_only" in source


def test_build_trace_block_supports_async_with():
    source = asyncio.run(_capture_async_source())
    assert "async_marker" not in source
    assert "inner_async" in source


def test_find_with_node_handles_missing_end_lineno():
    source = """
import contextlib

with contextlib.nullcontext():
    inner = 1
"""
    tree = ast.parse(source)
    candidates = [node for node in ast.walk(tree) if isinstance(node, ast.With)]
    for node in candidates:
        if hasattr(node, "end_lineno"):
            setattr(node, "end_lineno", None)
    target = candidates[0]
    selected = _find_with_node(tree, target.lineno)
    assert selected is target


def test_find_with_node_prefers_deeper_same_lineno():
    source = """
import contextlib

with contextlib.nullcontext():
    with contextlib.nullcontext():
        inner = 1
"""
    tree = ast.parse(source)
    nodes = [node for node in ast.walk(tree) if isinstance(node, ast.With)]
    outer = next(node for node in nodes if isinstance(node.body[0], ast.AST) and isinstance(node.body[0], ast.With))
    inner = outer.body[0]
    inner.lineno = outer.lineno
    if hasattr(inner, "end_lineno") and hasattr(outer, "end_lineno"):
        inner.end_lineno = outer.end_lineno
    selected = _find_with_node(tree, outer.lineno)
    assert selected is inner


def test_trace_block_function_uses_local_bindings():
    class DummyTracer:
        def __init__(self):
            self.values = []

        def record(self, value):
            self.values.append(value)

    def build_block():
        factor = 4
        bias = 3
        tracer = DummyTracer()
        with contextlib.nullcontext():
            tracer.record(factor + bias)
            frame = inspect.currentframe()
            if frame is None:
                raise RuntimeError("no frame")
            block = build_trace_block(frame)
        return block, tracer, factor + bias

    block, tracer, expected = build_block()
    tracer.values.clear()
    original = block.function.__globals__["build_trace_block"]
    try:
        block.function.__globals__["build_trace_block"] = lambda frame: block
        block.function(tracer)
    finally:
        block.function.__globals__["build_trace_block"] = original
    assert tracer.values == [expected]
