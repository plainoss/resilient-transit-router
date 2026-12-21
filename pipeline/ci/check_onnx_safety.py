#!/usr/bin/env python3
"""Static ONNX op-safety gate for resilient-transit-router CI.

Bans:
  1. ScatterND nodes (unstable/slow fallback on ORT CPU/CoreML EPs).
  2. CPU BFloat16 tensor types (elem_type == 16 / BFLOAT16) in graph
     initializers, inputs, outputs, value_info, or Cast(to=16) attributes
     (notably affecting Gemm / MatMul / Conv / etc. on non-BF16 CPUs).
  3. ScatterElements nodes missing a non-empty `reduction` attribute.

Uses the `onnx` Python package when available and falls back to a built-in
zero-dependency pure-Python protobuf wire-format parser so it can run in any
CI runner without extra installs.

Exit codes:
  0  All scanned models passed.
  1  One or more safety violations found.
  2  Usage or parse error.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

BFLOAT16_ELEM_TYPE = 16
CPU_BF16_RISK_OPS = frozenset(
    {
        "Gemm",
        "MatMul",
        "Conv",
        "ConvTranspose",
        "MatMulInteger",
        "QLinearMatMul",
        "Add",
        "Sub",
        "Mul",
        "Div",
        "LayerNormalization",
        "Softmax",
        "ReduceMean",
        "ReduceSum",
        "ReduceMax",
        "Cast",
    }
)


@dataclass(frozen=True)
class Violation:
    model: str
    rule: str
    node_name: str
    op_type: str
    detail: str


@dataclass(frozen=True)
class ParsedAttr:
    name: str
    s: Optional[str] = None
    i: Optional[int] = None
    graphs: Tuple["ParsedGraph", ...] = ()


@dataclass(frozen=True)
class ParsedNode:
    name: str
    op_type: str
    domain: str
    inputs: Tuple[str, ...]
    outputs: Tuple[str, ...]
    attrs: Tuple[ParsedAttr, ...]


@dataclass(frozen=True)
class ParsedGraph:
    nodes: Tuple[ParsedNode, ...]
    tensor_types: Tuple[Tuple[str, str, int], ...]  # (section, name, elem_type)


# ---------------------------------------------------------------------------
# Zero-dependency protobuf wire-format reader (subset for ONNX ModelProto)
# ---------------------------------------------------------------------------


def _read_varint(buf: memoryview, pos: int, end: int) -> Tuple[int, int]:
    shift = 0
    val = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return val, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def _iter_fields(
    buf: memoryview, start: int = 0, end: Optional[int] = None
) -> Iterable[Tuple[int, int, memoryview | int]]:
    pos = start
    limit = len(buf) if end is None else end
    while pos < limit:
        tag, pos = _read_varint(buf, pos, limit)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:  # varint
            val, pos = _read_varint(buf, pos, limit)
            yield field_num, wire_type, val
        elif wire_type == 1:  # 64-bit
            if pos + 8 > limit:
                raise ValueError("truncated 64-bit field")
            yield field_num, wire_type, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:  # length-delimited
            length, pos = _read_varint(buf, pos, limit)
            if pos + length > limit:
                raise ValueError("truncated length-delimited field")
            yield field_num, wire_type, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:  # 32-bit
            if pos + 4 > limit:
                raise ValueError("truncated 32-bit field")
            yield field_num, wire_type, buf[pos : pos + 4]
            pos += 4
        else:
            raise ValueError(f"unsupported protobuf wire_type={wire_type}")


def _decode_str(view: memoryview) -> str:
    return bytes(view).decode("utf-8", errors="replace")


def _parse_attr_pb(view: memoryview) -> ParsedAttr:
    name = ""
    s_val: Optional[str] = None
    i_val: Optional[int] = None
    subgraphs: List[ParsedGraph] = []
    for fnum, wtype, val in _iter_fields(view):
        if fnum == 1 and wtype == 2:
            name = _decode_str(val)  # type: ignore[arg-type]
        elif fnum == 3 and wtype == 0:  # int64 i
            i_val = int(val)  # type: ignore[arg-type]
        elif fnum == 4 and wtype == 2:  # bytes s
            s_val = _decode_str(val)  # type: ignore[arg-type]
        elif fnum == 5 and wtype == 2:  # GraphProto g
            subgraphs.append(_parse_graph_pb(val))  # type: ignore[arg-type]
        elif fnum == 10 and wtype == 2:  # repeated GraphProto graphs
            subgraphs.append(_parse_graph_pb(val))  # type: ignore[arg-type]
    return ParsedAttr(name=name, s=s_val, i=i_val, graphs=tuple(subgraphs))


def _parse_node_pb(view: memoryview) -> ParsedNode:
    inputs: List[str] = []
    outputs: List[str] = []
    attrs: List[ParsedAttr] = []
    name = ""
    op_type = ""
    domain = ""
    for fnum, wtype, val in _iter_fields(view):
        if fnum == 1 and wtype == 2:
            inputs.append(_decode_str(val))  # type: ignore[arg-type]
        elif fnum == 2 and wtype == 2:
            outputs.append(_decode_str(val))  # type: ignore[arg-type]
        elif fnum == 3 and wtype == 2:
            name = _decode_str(val)  # type: ignore[arg-type]
        elif fnum == 4 and wtype == 2:
            op_type = _decode_str(val)  # type: ignore[arg-type]
        elif fnum == 5 and wtype == 2:
            attrs.append(_parse_attr_pb(val))  # type: ignore[arg-type]
        elif fnum == 7 and wtype == 2:
            domain = _decode_str(val)  # type: ignore[arg-type]
    return ParsedNode(
        name=name,
        op_type=op_type,
        domain=domain,
        inputs=tuple(inputs),
        outputs=tuple(outputs),
        attrs=tuple(attrs),
    )


def _parse_tensor_header_pb(view: memoryview) -> Tuple[str, int]:
    name = ""
    data_type = 0
    for fnum, wtype, val in _iter_fields(view):
        if fnum == 2 and wtype == 0:
            data_type = int(val)  # type: ignore[arg-type]
        elif fnum == 8 and wtype == 2:
            name = _decode_str(val)  # type: ignore[arg-type]
    return name, data_type


def _parse_value_info_pb(view: memoryview) -> Tuple[str, int]:
    name = ""
    elem_type = 0
    for fnum, wtype, val in _iter_fields(view):
        if fnum == 1 and wtype == 2:
            name = _decode_str(val)  # type: ignore[arg-type]
        elif fnum == 2 and wtype == 2:  # TypeProto
            for tfnum, twtype, tval in _iter_fields(val):  # type: ignore[arg-type]
                if tfnum == 1 and twtype == 2:  # TypeProto.Tensor
                    for efnum, ewtype, eval_ in _iter_fields(tval):  # type: ignore[arg-type]
                        if efnum == 1 and ewtype == 0:
                            elem_type = int(eval_)  # type: ignore[arg-type]
    return name, elem_type


def _parse_graph_pb(graph_view: memoryview) -> ParsedGraph:
    nodes: List[ParsedNode] = []
    tensor_types: List[Tuple[str, str, int]] = []
    for fnum, wtype, val in _iter_fields(graph_view):
        if fnum == 1 and wtype == 2:
            nodes.append(_parse_node_pb(val))  # type: ignore[arg-type]
        elif fnum == 5 and wtype == 2:
            tname, dtype = _parse_tensor_header_pb(val)  # type: ignore[arg-type]
            tensor_types.append(("initializer", tname, dtype))
        elif fnum == 11 and wtype == 2:
            vname, etype = _parse_value_info_pb(val)  # type: ignore[arg-type]
            tensor_types.append(("input", vname, etype))
        elif fnum == 12 and wtype == 2:
            vname, etype = _parse_value_info_pb(val)  # type: ignore[arg-type]
            tensor_types.append(("output", vname, etype))
        elif fnum == 13 and wtype == 2:
            vname, etype = _parse_value_info_pb(val)  # type: ignore[arg-type]
            tensor_types.append(("value_info", vname, etype))

    return ParsedGraph(nodes=tuple(nodes), tensor_types=tuple(tensor_types))


def parse_onnx_pure_python(path: Path) -> ParsedGraph:
    raw = path.read_bytes()
    mv = memoryview(raw)
    graph_view: Optional[memoryview] = None
    for fnum, wtype, val in _iter_fields(mv):
        if fnum == 7 and wtype == 2:
            graph_view = val  # type: ignore[assignment]
            break
    if graph_view is None:
        raise ValueError(f"{path}: missing ModelProto.graph (field 7)")
    return _parse_graph_pb(graph_view)


def _parse_onnx_graph_lib(g: object) -> ParsedGraph:
    nodes: List[ParsedNode] = []
    for n in g.node:  # type: ignore[attr-defined]
        attrs = []
        for a in n.attribute:
            subgraphs = []
            if a.HasField("g"):
                subgraphs.append(_parse_onnx_graph_lib(a.g))
            for sg in a.graphs:
                subgraphs.append(_parse_onnx_graph_lib(sg))
            attrs.append(
                ParsedAttr(
                    name=a.name,
                    s=a.s.decode("utf-8", errors="replace") if a.HasField("s") else None,
                    i=int(a.i) if a.HasField("i") else None,
                    graphs=tuple(subgraphs),
                )
            )
        nodes.append(
            ParsedNode(
                name=n.name,
                op_type=n.op_type,
                domain=n.domain,
                inputs=tuple(n.input),
                outputs=tuple(n.output),
                attrs=tuple(attrs),
            )
        )
    tensor_types: List[Tuple[str, str, int]] = []
    for t in g.initializer:  # type: ignore[attr-defined]
        tensor_types.append(("initializer", t.name, int(t.data_type)))
    for section, coll in (
        ("input", g.input),  # type: ignore[attr-defined]
        ("output", g.output),  # type: ignore[attr-defined]
        ("value_info", g.value_info),  # type: ignore[attr-defined]
    ):
        for vi in coll:
            tt = vi.type.tensor_type
            if tt and tt.elem_type:
                tensor_types.append((section, vi.name, int(tt.elem_type)))
    return ParsedGraph(nodes=tuple(nodes), tensor_types=tuple(tensor_types))


def parse_onnx_with_library(path: Path) -> ParsedGraph:
    import onnx  # type: ignore

    model = onnx.load(str(path), load_external_data=False)
    return _parse_onnx_graph_lib(model.graph)


def load_graph(path: Path) -> Tuple[ParsedGraph, str]:
    try:
        import onnx  # noqa: F401

        return parse_onnx_with_library(path), "onnx"
    except ModuleNotFoundError:
        return parse_onnx_pure_python(path), "pure-python-pb"


# ---------------------------------------------------------------------------
# Safety rules
# ---------------------------------------------------------------------------


def check_graph(model_label: str, graph: ParsedGraph) -> List[Violation]:
    violations: List[Violation] = []
    bf16_tensors = set()

    for section, tname, elem_type in graph.tensor_types:
        if elem_type == BFLOAT16_ELEM_TYPE:
            bf16_tensors.add(tname)
            violations.append(
                Violation(
                    model=model_label,
                    rule="no_cpu_bfloat16_tensor",
                    node_name=tname or f"<{section}>",
                    op_type=section,
                    detail=f"tensor '{tname}' in {section} has elem_type=BFLOAT16 (16)",
                )
            )

    for node in graph.nodes:
        node_label = node.name or f"<{node.op_type}>"
        if node.op_type == "ScatterND":
            violations.append(
                Violation(
                    model=model_label,
                    rule="no_scatter_nd",
                    node_name=node_label,
                    op_type=node.op_type,
                    detail="ScatterND is banned by CI op-safety gate",
                )
            )
        elif node.op_type == "ScatterElements":
            reduction_attr = next(
                (a for a in node.attrs if a.name == "reduction"), None
            )
            if reduction_attr is None or not (reduction_attr.s or "").strip():
                violations.append(
                    Violation(
                        model=model_label,
                        rule="scatter_elements_requires_reduction",
                        node_name=node_label,
                        op_type=node.op_type,
                        detail="ScatterElements is missing a non-empty 'reduction' attribute",
                    )
                )

        if node.op_type == "Cast":
            to_attr = next((a for a in node.attrs if a.name == "to"), None)
            if to_attr is not None and to_attr.i == BFLOAT16_ELEM_TYPE:
                violations.append(
                    Violation(
                        model=model_label,
                        rule="no_cpu_bfloat16_cast",
                        node_name=node_label,
                        op_type=node.op_type,
                        detail="Cast targets BFLOAT16 (to=16), banned on CPU EP",
                    )
                )
        elif node.op_type in CPU_BF16_RISK_OPS:
            hit_inputs = [inp for inp in node.inputs if inp in bf16_tensors]
            if hit_inputs:
                violations.append(
                    Violation(
                        model=model_label,
                        rule="no_cpu_bfloat16_op",
                        node_name=node_label,
                        op_type=node.op_type,
                        detail=f"{node.op_type} consumes BFLOAT16 tensor(s): {', '.join(hit_inputs[:4])}",
                    )
                )

        # Recurse into control-flow subgraphs (If / Loop / Scan).
        for attr in node.attrs:
            for sg in attr.graphs:
                violations.extend(check_graph(f"{model_label}::{node_label}.{attr.name}", sg))

    return violations


def collect_onnx_paths(targets: List[str]) -> List[Path]:
    paths: List[Path] = []
    for raw in targets:
        p = Path(raw)
        if not p.exists():
            raise FileNotFoundError(f"path not found: {raw}")
        if p.is_dir():
            paths.extend(sorted(p.rglob("*.onnx")))
        elif p.suffix == ".onnx":
            paths.append(p)
        else:
            raise ValueError(f"expected .onnx file or directory: {raw}")
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets",
        nargs="+",
        help="One or more .onnx files or directories to scan recursively.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )
    args = parser.parse_args(argv)

    try:
        paths = collect_onnx_paths(args.targets)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if not paths:
        print("error: no .onnx files found", file=sys.stderr)
        return 2

    all_violations: List[Violation] = []
    reports = []
    backend_used = ""
    for path in paths:
        try:
            graph, backend_used = load_graph(path)
        except Exception as exc:
            print(f"error: failed to parse {path}: {exc}", file=sys.stderr)
            return 2
        v = check_graph(path.name, graph)
        all_violations.extend(v)
        reports.append(
            {
                "model": path.name,
                "nodes": len(graph.nodes),
                "violations": len(v),
                "status": "PASS" if not v else "FAIL",
                "rules_triggered": sorted({item.rule for item in v}),
            }
        )

    if args.json:
        print(
            json.dumps(
                {
                    "backend": backend_used,
                    "models_checked": len(paths),
                    "total_violations": len(all_violations),
                    "reports": reports,
                    "violations": [asdict(v) for v in all_violations[:100]],
                },
                indent=2,
            )
        )
    else:
        print(f"ONNX op-safety gate (parser={backend_used}, models={len(paths)})")
        for r in reports:
            rules = f" [{', '.join(r['rules_triggered'])}]" if r["rules_triggered"] else ""
            print(f"  {r['status']:4s} {r['model']} (nodes={r['nodes']}, violations={r['violations']}){rules}")
        if all_violations:
            print(f"FAIL: {len(all_violations)} violation(s) detected.")
        else:
            print("PASS: all models passed ONNX op-safety gate.")

    return 1 if all_violations else 0


if __name__ == "__main__":
    raise SystemExit(main())
