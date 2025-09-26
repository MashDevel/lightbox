from __future__ import annotations

import ast
import textwrap
from dataclasses import dataclass
from types import FrameType
from typing import Callable, Dict


class BlockNotFoundError(RuntimeError):
    pass


@dataclass
class TraceBlock:
    function: Callable[[object], None]
    source: str


def _find_with_node(tree: ast.AST, lineno: int) -> ast.With | ast.AsyncWith:
    parents: Dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    candidates = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.With, ast.AsyncWith)):
            start = node.lineno
            end = getattr(node, "end_lineno", start)
            if end is None:
                end = start
            if start <= lineno <= end:
                candidates.append(node)
    if not candidates:
        raise BlockNotFoundError("with block not found")

    def depth(node: ast.AST) -> int:
        count = 0
        current = node
        while current in parents:
            current = parents[current]
            count += 1
        return count

    def sort_key(node: ast.AST) -> tuple[int, int, int]:
        start = getattr(node, "lineno", 0)
        end = getattr(node, "end_lineno", start)
        if end is None:
            end = start
        return (depth(node), start, -end)

    return max(candidates, key=sort_key)


def build_trace_block(frame: FrameType, name: str = "__lightbox_trace__") -> TraceBlock:
    filename = frame.f_code.co_filename
    with open(filename, "r", encoding="utf-8") as handle:
        source = handle.read()
    tree = ast.parse(source, filename=filename)
    node = _find_with_node(tree, frame.f_lineno)
    body_source = [ast.unparse(stmt) for stmt in node.body]
    block_source = "\n".join(body_source)
    function_source = f"def {name}(__tracer):\n" + textwrap.indent(block_source, "    ")
    globals_ns: Dict[str, object] = dict(frame.f_globals)
    globals_ns.update(frame.f_locals or {})
    namespace: Dict[str, object] = {}
    exec(function_source, globals_ns, namespace)
    return TraceBlock(function=namespace[name], source=function_source)
