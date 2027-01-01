"""Lightweight GGUF metadata peeking for arc-llama.

Uses llama.cpp's `gguf-py` to read key metadata (architecture,
nextn_predict_layers, block_count) without loading tensor data.
"""

from __future__ import annotations

import hashlib
import logging
import mmap
import re
import struct
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import gguf  # type: ignore[import-untyped]

log = logging.getLogger("arc_llama.gguf_meta")

_TOKENIZER_IDENTITY_KEYS = (
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges",
    "tokenizer.ggml.added_tokens",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id",
    "tokenizer.ggml.unknown_token_id",
)


# ---------------------------------------------------------------------------
# Metadata reading
# ---------------------------------------------------------------------------

_KV_METADATA_SUFFIXES = (
    "ssm.conv_kernel",
    "ssm.inner_size",
    "ssm.state_size",
    "ssm.group_count",
    "embedding_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.sliding_window",
    "full_attention_interval",
    "attention.recurrent_layers",
    "attention.indexer.head_count",
    "attention.sliding_window_pattern",
    "attention.key_length_swa",
    "attention.value_length_swa",
    "attention.shared_kv_layers",
    "embedding_length_per_layer_input",  # marks per-layer input embeddings
)


# Fixed sizes of GGUF metadata value types; 8 = string, 9 = array.
_GGUF_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def check_gguf_header(path: Path | str) -> None:
    """Raise ValueError unless every count and length in the GGUF header fits in the file.

    gguf-py trusts declared lengths: a 69-byte file declaring a 2**32-element
    array took 17 s and 3.6 GB in ``GGUFReader``. This walks the metadata table
    once, reading only the size fields, so a hostile header costs time and
    memory proportional to the real file size.
    """
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        if size < 24 or f.read(4) != b"GGUF":
            return  # not GGUF at all: the reader rejects it on its own
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            order = "<"
            if struct.unpack_from("<I", m, 4)[0] not in (2, 3):
                order = ">"
                if struct.unpack_from(">I", m, 4)[0] not in (2, 3):
                    return  # unknown version: let the reader report it
            u32, u64 = struct.Struct(order + "I"), struct.Struct(order + "Q")
            n_tensors, n_kv = struct.unpack_from(order + "QQ", m, 8)
            pos = 24

            def need(n: int) -> None:
                if n < 0 or pos + n > size:
                    raise ValueError(f"GGUF header declares {n} bytes at offset {pos}, past the end of the file")

            def skip_string() -> None:
                nonlocal pos
                need(8)
                length = u64.unpack_from(m, pos)[0]
                pos += 8
                need(length)
                pos += length

            def skip_value(kind: int, depth: int = 0) -> None:
                nonlocal pos
                if kind in _GGUF_SCALAR_SIZES:
                    need(_GGUF_SCALAR_SIZES[kind])
                    pos += _GGUF_SCALAR_SIZES[kind]
                elif kind == 8:
                    skip_string()
                elif kind == 9:
                    if depth > 4:
                        raise ValueError("GGUF arrays nested too deeply")
                    need(12)
                    inner = u32.unpack_from(m, pos)[0]
                    count = u64.unpack_from(m, pos + 4)[0]
                    pos += 12
                    if inner in _GGUF_SCALAR_SIZES:
                        need(count * _GGUF_SCALAR_SIZES[inner])
                        pos += count * _GGUF_SCALAR_SIZES[inner]
                        return
                    need(count * (8 if inner == 8 else 12))  # every element needs at least its own header
                    for _ in range(count):
                        skip_value(inner, depth + 1)
                else:
                    raise ValueError(f"unknown GGUF metadata type {kind}")

            need(n_kv * 12)
            for _ in range(n_kv):
                skip_string()
                need(4)
                kind = u32.unpack_from(m, pos)[0]
                pos += 4
                skip_value(kind)
            need(n_tensors * 24)  # name length, dimension count, type and offset at minimum


def _gguf_reader(path: Path | str) -> Any:
    check_gguf_header(path)
    return gguf.GGUFReader(path)


# struct format characters for GGUF scalar value types (8 = string, 9 = array).
_GGUF_SCALAR_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
# Arrays longer than this are skipped, not decoded. Per-layer values (head
# counts, sliding-window flags) are at most a few hundred entries; the big
# arrays are tokenizer vocabularies, scores and merges, which no load-path
# caller reads.
_LIGHT_ARRAY_LIMIT = 4096


class _LightTensor:
    """The tensor-table fields the VRAM estimate needs, without tensor data."""

    __slots__ = ("name", "tensor_type", "n_elements", "n_bytes")

    def __init__(self, name: str, tensor_type: int, n_elements: int, n_bytes: int) -> None:
        self.name = name
        self.tensor_type = tensor_type
        self.n_elements = n_elements
        self.n_bytes = n_bytes


class _LightGGUF:
    """Metadata values and tensor table read by :func:`_read_gguf_light`."""

    def __init__(self, fields: dict[str, Any], tensors: list[_LightTensor]) -> None:
        self.fields = fields
        self.tensors = tensors

    def get_field(self, key: str) -> _LightField | None:
        """Same lookup shape as ``GGUFReader.get_field(key).contents()``."""
        if key not in self.fields:
            return None
        return _LightField(self.fields[key])


class _LightField:
    __slots__ = ("_value",)

    def __init__(self, value: Any) -> None:
        self._value = value

    def contents(self) -> Any:
        return self._value


def _read_gguf_light(path: Path | str) -> _LightGGUF:
    """Read GGUF metadata and the tensor table without building a GGUFReader.

    ``gguf.GGUFReader`` turns every metadata value into numpy objects,
    including the tokenizer's hundreds of thousands of strings, which takes
    several seconds per file. This walks the header once with ``struct``:
    scalars, strings and short arrays are decoded, long arrays (the
    tokenizer) are skipped by their declared size, and each tensor's packed
    byte size is computed the same way gguf-py does. Every declared length
    is bounds-checked against the file, so a hostile header raises
    ValueError instead of allocating. Raises on anything unexpected; callers
    fall back to GGUFReader.
    """
    with open(path, "rb") as f:
        size = f.seek(0, 2)
        f.seek(0)
        if size < 24 or f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            order = "<"
            if struct.unpack_from("<I", m, 4)[0] not in (2, 3):
                order = ">"
                if struct.unpack_from(">I", m, 4)[0] not in (2, 3):
                    raise ValueError("unsupported GGUF version")
            u32, u64 = struct.Struct(order + "I"), struct.Struct(order + "Q")
            n_tensors, n_kv = struct.unpack_from(order + "QQ", m, 8)
            pos = 24

            def need(n: int) -> None:
                if n < 0 or pos + n > size:
                    raise ValueError(f"GGUF header declares {n} bytes at offset {pos}, past the end of the file")

            def read_string(max_bytes: int | None = None) -> str:
                nonlocal pos
                need(8)
                length = u64.unpack_from(m, pos)[0]
                pos += 8
                need(length)
                take = length if max_bytes is None else min(length, max_bytes)
                text = bytes(m[pos : pos + take]).decode("utf-8", errors="ignore" if take < length else "replace")
                pos += length
                return text

            def skip_string() -> None:
                nonlocal pos
                need(8)
                length = u64.unpack_from(m, pos)[0]
                pos += 8
                need(length)
                pos += length

            def read_value(kind: int, depth: int = 0, *, max_str_bytes: int | None = None) -> Any:
                nonlocal pos
                fmt = _GGUF_SCALAR_FORMATS.get(kind)
                if fmt is not None:
                    width = _GGUF_SCALAR_SIZES[kind]
                    need(width)
                    value = struct.unpack_from(order + fmt, m, pos)[0]
                    pos += width
                    return value
                if kind == 8:
                    return read_string(max_bytes=max_str_bytes)
                if kind != 9:
                    raise ValueError(f"unknown GGUF metadata type {kind}")
                if depth > 4:
                    raise ValueError("GGUF arrays nested too deeply")
                need(12)
                inner = u32.unpack_from(m, pos)[0]
                count = u64.unpack_from(m, pos + 4)[0]
                pos += 12
                inner_fmt = _GGUF_SCALAR_FORMATS.get(inner)
                if inner_fmt is not None:
                    width = _GGUF_SCALAR_SIZES[inner]
                    need(count * width)
                    if count > _LIGHT_ARRAY_LIMIT:
                        pos += count * width
                        return None
                    values = list(struct.unpack_from(f"{order}{count}{inner_fmt}", m, pos))
                    pos += count * width
                    return values
                need(count * (8 if inner == 8 else 12))  # every element needs at least its own header
                if inner == 8 and count > _LIGHT_ARRAY_LIMIT:
                    for _ in range(count):
                        skip_string()
                    return None
                return [read_value(inner, depth + 1) for _ in range(count)]

            fields: dict[str, Any] = {}
            need(n_kv * 12)
            for _ in range(n_kv):
                key = read_string()
                need(4)
                kind = u32.unpack_from(m, pos)[0]
                pos += 4
                str_cap = _MAX_CHAT_TEMPLATE_BYTES if kind == 8 and key == "tokenizer.chat_template" else None
                value = read_value(kind, max_str_bytes=str_cap)
                if value is not None:
                    fields[key] = value

            tensors: list[_LightTensor] = []
            need(n_tensors * 24)  # name length, dimension count, type and offset at minimum
            for _ in range(n_tensors):
                name = read_string()
                need(4)
                n_dims = u32.unpack_from(m, pos)[0]
                pos += 4
                if n_dims > 8:
                    raise ValueError(f"tensor {name!r} declares {n_dims} dimensions")
                need(8 * n_dims + 12)
                dims = struct.unpack_from(f"{order}{n_dims}Q", m, pos)
                pos += 8 * n_dims
                raw_type = u32.unpack_from(m, pos)[0]
                pos += 12  # type and data offset
                block_size, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(raw_type)]
                n_elements = 1
                for dim in dims:
                    n_elements *= int(dim)
                tensors.append(_LightTensor(name, raw_type, n_elements, n_elements * type_size // block_size))
    return _LightGGUF(fields, tensors)


def _meta_from_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized architecture metadata from raw GGUF KV fields."""
    meta: dict[str, Any] = {}
    arch = fields.get("general.architecture")
    if isinstance(arch, str) and arch:
        meta["architecture"] = arch
        for suffix in (
            "block_count",
            "context_length",
            "expert_count",
            "expert_used_count",
            "nextn_predict_layers",
            *_KV_METADATA_SUFFIXES,
        ):
            key = f"{arch}.{suffix}"
            if key in fields:
                meta[suffix] = fields[key]
        if "expert_count" not in meta:
            for exp_key in _expert_count_key_candidates(arch):
                val = fields.get(exp_key)
                if val is not None:
                    try:
                        if int(val) > 0:
                            meta["expert_count"] = int(val)
                            break
                    except (TypeError, ValueError):
                        continue
        pool_val = fields.get(f"{arch}.pooling_type")
        if pool_val is not None and not isinstance(pool_val, bool):
            try:
                meta["pooling_type"] = int(pool_val)
            except (TypeError, ValueError):
                pass
    return meta


def parse_gguf_header_prefix(data: bytes) -> dict[str, Any]:
    """Parse a bounded prefix of a GGUF file in memory without touching disk.

    Walks key-value pairs and then the tensor table, tolerating truncation
    (e.g. a 256 KB range read cutting through a large tokenizer vocabulary).
    Returns ``{fields, meta, tensors, complete_tensors, needs_more_bytes}``.
    """
    size = len(data)
    empty: dict[str, Any] = {
        "fields": {},
        "meta": {},
        "tensors": [],
        "complete_tensors": False,
        "needs_more_bytes": False,
    }
    if size < 24 or data[:4] != b"GGUF":
        return empty
    order = "<"
    if struct.unpack_from("<I", data, 4)[0] not in (2, 3):
        order = ">"
        if struct.unpack_from(">I", data, 4)[0] not in (2, 3):
            return empty
    u32, u64 = struct.Struct(order + "I"), struct.Struct(order + "Q")
    n_tensors, n_kv = struct.unpack_from(order + "QQ", data, 8)
    pos = 24
    fields: dict[str, Any] = {}
    tensors: list[_LightTensor] = []
    complete_tensors = False
    needs_more = False

    def need(n: int) -> None:
        if n < 0 or pos + n > size:
            raise EOFError("truncated GGUF prefix")

    def read_string() -> str:
        nonlocal pos
        need(8)
        length = u64.unpack_from(data, pos)[0]
        pos += 8
        need(length)
        text = data[pos : pos + length].decode("utf-8", errors="replace")
        pos += length
        return text

    def skip_string() -> None:
        nonlocal pos
        need(8)
        length = u64.unpack_from(data, pos)[0]
        pos += 8
        need(length)
        pos += length

    def read_value(kind: int, depth: int = 0) -> Any:
        nonlocal pos
        fmt = _GGUF_SCALAR_FORMATS.get(kind)
        if fmt is not None:
            width = _GGUF_SCALAR_SIZES[kind]
            need(width)
            value = struct.unpack_from(order + fmt, data, pos)[0]
            pos += width
            return value
        if kind == 8:
            return read_string()
        if kind != 9:
            raise ValueError(f"unknown GGUF metadata type {kind}")
        if depth > 4:
            raise ValueError("GGUF arrays nested too deeply")
        need(12)
        inner = u32.unpack_from(data, pos)[0]
        count = u64.unpack_from(data, pos + 4)[0]
        pos += 12
        inner_fmt = _GGUF_SCALAR_FORMATS.get(inner)
        if inner_fmt is not None:
            width = _GGUF_SCALAR_SIZES[inner]
            need(count * width)
            if count > _LIGHT_ARRAY_LIMIT:
                pos += count * width
                return None
            values = list(struct.unpack_from(f"{order}{count}{inner_fmt}", data, pos))
            pos += count * width
            return values
        need(count * (8 if inner == 8 else 12))
        if inner == 8 and count > _LIGHT_ARRAY_LIMIT:
            for _ in range(count):
                skip_string()
            return None
        return [read_value(inner, depth + 1) for _ in range(count)]

    try:
        need(n_kv * 12)
        for _ in range(n_kv):
            key = read_string()
            need(4)
            kind = u32.unpack_from(data, pos)[0]
            pos += 4
            value = read_value(kind)
            if value is not None:
                fields[key] = value
        need(n_tensors * 24)
        for _ in range(n_tensors):
            name = read_string()
            need(4)
            n_dims = u32.unpack_from(data, pos)[0]
            pos += 4
            if n_dims > 8:
                raise ValueError(f"tensor {name!r} declares {n_dims} dimensions")
            need(8 * n_dims + 12)
            dims = struct.unpack_from(f"{order}{n_dims}Q", data, pos)
            pos += 8 * n_dims
            raw_type = u32.unpack_from(data, pos)[0]
            pos += 12
            block_size, type_size = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(raw_type)]
            n_elements = 1
            for dim in dims:
                n_elements *= int(dim)
            tensors.append(_LightTensor(name, raw_type, n_elements, n_elements * type_size // block_size))
        complete_tensors = True
    except EOFError:
        needs_more = True
    except (ValueError, KeyError, struct.error):
        pass

    return {
        "fields": fields,
        "meta": _meta_from_fields(fields) if fields else {},
        "tensors": tensors,
        "complete_tensors": complete_tensors,
        "needs_more_bytes": needs_more,
    }


def remote_header_weight_summary(data: bytes) -> dict[str, Any] | None:
    """Summarize architecture, KV cost, MoE experts, and host-only tables from a GGUF prefix."""
    parsed = parse_gguf_header_prefix(data)
    meta = parsed["meta"]
    if not meta:
        return None
    tensors: list[_LightTensor] = parsed["tensors"]
    host_only_bytes = sum(t.n_bytes for t in tensors if _is_host_only_tensor(t.name))
    tensor_total_bytes = sum(t.n_bytes for t in tensors if not _is_host_only_tensor(t.name))
    expert_by_layer: dict[int, int] = {}
    for t in tensors:
        if _is_host_only_tensor(t.name):
            continue
        layer = _expert_tensor_layer(t.name)
        if layer is not None:
            expert_by_layer[layer] = expert_by_layer.get(layer, 0) + t.n_bytes
    expert_count_raw = meta.get("expert_count")
    try:
        expert_count = int(expert_count_raw) if expert_count_raw is not None else 0
    except (TypeError, ValueError):
        expert_count = 0
    block_count_raw = meta.get("block_count")
    try:
        block_count = int(block_count_raw) if block_count_raw is not None else 0
    except (TypeError, ValueError):
        block_count = 0
    arch = str(meta.get("architecture") or "")
    has_per_layer_embd = bool(meta.get("embedding_length_per_layer_input"))
    return {
        "architecture": arch,
        "block_count": block_count,
        "meta": meta,
        "is_moe": expert_count > 0 or bool(expert_by_layer),
        "expert_count": expert_count,
        "has_per_layer_embd": has_per_layer_embd,
        "host_only_bytes": host_only_bytes,
        "tensor_total_bytes": tensor_total_bytes,
        "expert_by_layer": expert_by_layer,
        "expert_bytes": sum(expert_by_layer.values()),
        "complete_tensors": bool(parsed["complete_tensors"]),
        "needs_more_bytes": bool(parsed["needs_more_bytes"]),
    }

def _gguf_tensors(path: Path | str) -> list[Any]:
    """Tensor table of one GGUF file: the light reader, else GGUFReader."""
    try:
        return list(_read_gguf_light(path).tensors)
    except Exception as exc:
        log.debug("light gguf tensor read failed for %s, using GGUFReader: %s", path, exc)
    return list(_gguf_reader(path).tensors)


def _integer_metadata_value(value: Any) -> int | list[int] | None:
    """Normalise a scalar/array GGUF integer field to plain Python values."""
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        value = tolist()
    if isinstance(value, (list, tuple)):
        try:
            return [int(item) for item in value]
        except (TypeError, ValueError):
            return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


_MAX_CHAT_TEMPLATE_BYTES = 256 * 1024


class _GgufReadError(Exception):
    """Raised internally when a GGUF file cannot be read."""


def _truncate_utf8_bytes(text: str, max_bytes: int = _MAX_CHAT_TEMPLATE_BYTES) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def read_gguf_meta(path: Path | str) -> dict[str, Any]:
    """Reuse small metadata records while the model file remains unchanged."""
    try:
        p = Path(path).resolve()
        stat = p.stat()
    except OSError:
        return {}
    try:
        meta, _tpl_ok = _read_gguf_meta_cached(str(p), stat.st_size, stat.st_mtime_ns)
    except _GgufReadError:
        return {}
    return deepcopy(meta)


@lru_cache(maxsize=128)
def _read_gguf_meta_cached(path: str, file_size: int, mtime_ns: int) -> tuple[dict[str, Any], bool]:
    del file_size, mtime_ns  # Stat values participate in cache invalidation.
    return _read_gguf_meta_raw(path)


def _read_gguf_meta(path: Path | str) -> dict[str, Any]:
    """Read a GGUF file and return a small dict of metadata we care about.

    Returns empty dict if the file can't be read.
    """
    try:
        meta, _tpl_ok = _read_gguf_meta_raw(path)
    except _GgufReadError:
        return {}
    return meta


def _read_gguf_meta_raw(path: Path | str) -> tuple[dict[str, Any], bool]:
    """Read GGUF metadata and return ``(meta, chat_template_ok)``; raise on read failure."""
    p = Path(path)
    if not p.exists():
        raise _GgufReadError(f"GGUF file not found: {p}")
    reader: Any
    try:
        reader = _read_gguf_light(p)
    except Exception as light_exc:
        log.debug("light gguf read failed for %s, using GGUFReader: %s", p, light_exc)
        try:
            reader = _gguf_reader(p)
        except Exception as exc:
            log.debug("gguf read failed for %s: %s", p, exc)
            raise _GgufReadError(f"GGUF read failed for {p}: {exc}") from exc

    meta: dict[str, Any] = {}
    tpl_ok = True
    split_count = reader.get_field("split.count")
    if split_count is not None:
        try:
            meta["split_count"] = int(split_count.contents())
        except (TypeError, ValueError):
            pass
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    if arch_field is not None:
        meta["architecture"] = str(arch_field.contents())
    size_label_field = reader.get_field("general.size_label")
    if size_label_field is not None:
        try:
            label = str(size_label_field.contents()).strip()
            if label:
                meta["size_label"] = label
        except Exception:
            pass
    file_type_field = reader.get_field("general.file_type")
    if file_type_field is not None:
        try:
            raw_ft = file_type_field.contents()
            if not isinstance(raw_ft, bool):
                ft = gguf.LlamaFileType(int(raw_ft))
                if ft != gguf.LlamaFileType.GUESSED:
                    ft_name = ft.name
                    for prefix in ("MOSTLY_", "ALL_"):
                        if ft_name.startswith(prefix):
                            ft_name = ft_name[len(prefix):]
                            break
                    if ft_name:
                        meta["quantization_level"] = ft_name
        except (TypeError, ValueError, AttributeError):
            pass
    chat_tpl_field = reader.get_field("tokenizer.chat_template")
    if chat_tpl_field is not None:
        try:
            raw_tpl = chat_tpl_field.contents()
            if isinstance(raw_tpl, str) and raw_tpl:
                meta["chat_template"] = _truncate_utf8_bytes(raw_tpl)
        except Exception:
            tpl_ok = False

    arch = meta.get("architecture", "")
    if arch:
        # nextn_predict_layers is the definitive MTP signal in the pr-22673 branch
        nextn_field = reader.get_field(f"{arch}.nextn_predict_layers")
        if nextn_field is not None:
            try:
                meta["nextn_predict_layers"] = int(nextn_field.contents())
            except (TypeError, ValueError):
                pass
        # layer count, useful for diagnostics
        n_layer_field = reader.get_field(f"{arch}.block_count")
        if n_layer_field is not None:
            try:
                meta["block_count"] = int(n_layer_field.contents())
            except (TypeError, ValueError):
                pass
        # Expert count is the definitive MoE signal (some architectures,
        # e.g. gemma4, use the same arch string for dense and MoE variants,
        # so this field -- not the arch name -- is what actually tells them
        # apart). Different converters spell the key differently, so try the
        # architecture-prefixed form first, then the bare keys.
        for key in _expert_count_key_candidates(arch):
            expert_count_field = reader.get_field(key)
            if expert_count_field is not None:
                try:
                    value = int(expert_count_field.contents())
                    if value > 0:
                        meta["expert_count"] = value
                        break
                except (TypeError, ValueError):
                    continue
        # Trained context length: llama.cpp silently clamps the served ctx
        # to this value, so any configured ctx above it is a lie.
        ctx_field = reader.get_field(f"{arch}.context_length")
        if ctx_field is not None:
            try:
                meta["context_length"] = int(ctx_field.contents())
            except (TypeError, ValueError):
                pass
        # Attention geometry lets us calculate KV bytes instead of guessing
        # from a model-family bucket. Some hybrid architectures store a value
        # per layer (with zero KV heads for recurrent layers), so preserve
        # arrays rather than forcing every field to a scalar.
        for suffix in _KV_METADATA_SUFFIXES:
            field = reader.get_field(f"{arch}.{suffix}")
            if field is None:
                continue
            try:
                metadata_value = _integer_metadata_value(field.contents())
            except Exception:
                continue
            if metadata_value is not None:
                meta[suffix] = metadata_value
        pooling_field = reader.get_field(f"{arch}.pooling_type")
        if pooling_field is not None:
            try:
                raw_pool = pooling_field.contents()
                if not isinstance(raw_pool, bool) and type(raw_pool).__name__ != "bool_":
                    meta["pooling_type"] = int(raw_pool)
            except (TypeError, ValueError):
                pass

    return meta, tpl_ok


_EMBEDDING_ARCHS = frozenset(
    {
        "bert",
        "nomic-bert",
        "nomic-bert-moe",
        "neo-bert",
        "jina-bert-v2",
        "jina-bert-v3",
        "roberta",
        "xlmr",
        "modern-bert",
        "eurobert",
    }
)
_RERANK_STEM_RE = re.compile(r"(?:^|[-_.\s])rerank(?:er|ing)?(?=$|[-_.\s])", re.IGNORECASE)
_EMBED_STEM_RE = re.compile(
    r"(?:^|[-_.\s])(?:embed(?:ding|dings)?|bge-m3|e5-(?:small|base|large)|minilm)(?=$|[-_.\s])",
    re.IGNORECASE,
)


def detect_model_role(path: Path | str) -> str:
    """Classify a GGUF file as ``'reranking'``, ``'embedding'``, or ``'chat'``."""
    p = Path(path)
    meta = read_gguf_meta(p)
    stem = p.stem
    pooling = meta.get("pooling_type")
    if isinstance(pooling, int) and not isinstance(pooling, bool):
        if pooling == 4:
            return "reranking"
        if pooling in (1, 2, 3):
            return "reranking" if _RERANK_STEM_RE.search(stem) else "embedding"
    arch = str(meta.get("architecture") or "").strip().lower()
    if _RERANK_STEM_RE.search(stem):
        return "reranking"
    if arch in _EMBEDDING_ARCHS or _EMBED_STEM_RE.search(stem):
        return "embedding"
    return "chat"


_TOOLS_TEMPLATE_RE = re.compile(
    r"\[AVAILABLE_TOOLS\]"
    r"|\[TOOL_CALLS\]"
    r"|\[TOOL_RESULTS\]"
    r"|<tool_call>"
    r"|<tools>"
    r"|<\|tool_call"
    r"|<\|tool\|?>declaration:"
    r"|<\|python_tag\|>"
    r"|\bbuiltin_tools\b"
    r"|\bcustom_tools\b"
    r"|\bnamespace\s+functions\b"
    r"|\btool_calls\b"
    r"|\{%-?[^%]*\bfor\s+\w+\s+in\s+tools\b"
    r"|\{%-?[^%]*\b(?:el)?if(?:\s*\(\s*|\s+)(?:not\s+)?tools\b"
    r"|\{%-?[^%]*\b(?:and|or)(?:\s*\(\s*|\s+)(?:not\s+)?tools\b"
    r"|\{%-?[^%]*\btools\s+is\s+(?:not\s+)?(?:defined|none)\b"
    r"|\{[%{][^%{}]*\btools\s*\|\s*(?:length|tojson)\b",
    re.IGNORECASE,
)

_THINKING_TEMPLATE_RE = re.compile(
    r"<think>"
    r"|</think>"
    r"|\[THINK\]"
    r"|<\|thought\|>"
    r"|<\|channel\|?>thought"
    r"|<\|channel\|>analysis"
    r"|\benable_thinking\b"
    r"|\breasoning_effort\b"
    r"|\breasoning_strength\b"
    r"|\breasoning_content\b"
    r"|\bmessage\.thinking\b"
    r"|\bmessage\[['\"]thinking['\"]\]"
    r"|\bthinking_budget\b",
    re.IGNORECASE,
)

_ENABLE_THINKING_RE = re.compile(r"\benable_thinking\b", re.IGNORECASE)
_REASONING_EFFORT_RE = re.compile(r"\breasoning_(?:effort|strength)\b", re.IGNORECASE)
_EFFORT_ALIAS_RE = re.compile(
    r"\{%-?\s*set\s+([a-z_][a-z0-9_]*)\s*=\s*reasoning_(?:effort|strength)\b",
    re.IGNORECASE,
)


def _var_allows_none(text: str, var_name: str) -> bool:
    escaped = re.escape(var_name)
    pattern = re.compile(
        rf"\b{escaped}\b\s*(?:==|!=)\s*['\"]none['\"]"
        rf"|['\"]none['\"]\s*(?:==|!=)\s*\b{escaped}\b"
        rf"|\b{escaped}\b\s*\|\s*default\(\s*['\"]none['\"]"
        rf"|\b{escaped}\b\s+in\s*[\[\(][^\]\)%{{}}]{{0,80}}['\"]none['\"]",
        re.IGNORECASE,
    )
    return bool(pattern.search(text))


def read_chat_template_checked(path: Path | str) -> tuple[bool, str | None]:
    """Read ``tokenizer.chat_template``, returning ``(ok, template_or_none)``.

    ``ok`` is ``False`` when the GGUF file or its template field could not be read,
    so callers do not persist transient read errors as missing template support.
    """
    try:
        p = Path(path).resolve()
        stat = p.stat()
    except OSError:
        return False, None
    try:
        meta, tpl_ok = _read_gguf_meta_cached(str(p), stat.st_size, stat.st_mtime_ns)
        if not tpl_ok:
            # Retry uncached so transient field-read errors are not stuck in lru_cache.
            meta, tpl_ok = _read_gguf_meta_raw(p)
    except _GgufReadError:
        return False, None
    if not tpl_ok:
        return False, None
    tpl = meta.get("chat_template")
    if isinstance(tpl, str) and tpl:
        return True, _truncate_utf8_bytes(tpl)
    return True, None


def read_chat_template(path: Path | str) -> str | None:
    """Return a bounded ``tokenizer.chat_template`` string from a GGUF file, if present."""
    meta = read_gguf_meta(path)
    tpl = meta.get("chat_template")
    if isinstance(tpl, str) and tpl:
        return _truncate_utf8_bytes(tpl)
    return None


def detect_template_capabilities(template: str | None) -> tuple[bool, bool]:
    """Infer ``(supports_tools, supports_thinking)`` from a Jinja chat template."""
    if not isinstance(template, str) or not template.strip():
        return False, False
    bounded = _truncate_utf8_bytes(template)
    return bool(_TOOLS_TEMPLATE_RE.search(bounded)), bool(_THINKING_TEMPLATE_RE.search(bounded))


def detect_thinking_mode(template: str | None) -> str:
    """Classify how a Jinja chat template controls thinking/reasoning."""
    if not isinstance(template, str) or not template.strip():
        return "none"
    bounded = _truncate_utf8_bytes(template)
    if _ENABLE_THINKING_RE.search(bounded):
        return "enable_thinking"
    if _REASONING_EFFORT_RE.search(bounded):
        effort_vars = {"reasoning_effort", "reasoning_strength"}
        for match in _EFFORT_ALIAS_RE.finditer(bounded):
            effort_vars.add(match.group(1).lower())
        if any(_var_allows_none(bounded, var) for var in effort_vars):
            return "effort_none"
        return "effort_low"
    return "none"


# Gated-delta-net hybrids: KV only on full-attention layers, plus f32 recurrent state.
_QWEN_HYBRID_ARCHS = frozenset({"qwen35", "qwen35moe", "qwen3next", "qwen4exp"})


def _per_layer_values(value: object, layers: int) -> list[int] | None:
    if isinstance(value, int):
        return [value] * layers
    if isinstance(value, list) and len(value) == layers:
        try:
            return [int(item) for item in value]
        except (TypeError, ValueError):
            return None
    return None


@dataclass(frozen=True)
class _SwaSpec:
    default_pattern: int | None = None
    dense_first: bool = False
    default_window: int | None = None
    swa_disabled: bool = False
    uses_swa_head_dims: bool = False
    supports_shared_kv: bool = False


# Defaults verified against ggml-org/llama.cpp src/models/*.cpp and
# llama_hparams::set_swa_pattern (src/llama-hparams.cpp).
_SWA_ARCH_DEFAULTS: dict[str, _SwaSpec] = {
    "phi3": _SwaSpec(swa_disabled=True),
    "gemma2": _SwaSpec(default_pattern=2, default_window=4096),
    "gemma3": _SwaSpec(default_pattern=6),
    "gemma3n": _SwaSpec(default_pattern=5, supports_shared_kv=True),
    "gemma4": _SwaSpec(uses_swa_head_dims=True, supports_shared_kv=True),
    "gpt-oss": _SwaSpec(default_pattern=2),
    "muse-glimmer": _SwaSpec(default_pattern=4),
    "cohere2": _SwaSpec(default_pattern=4),
    "cohere2moe": _SwaSpec(default_pattern=4, dense_first=True),
    "exaone4": _SwaSpec(default_pattern=4),
    "exaone-moe": _SwaSpec(default_pattern=4, default_window=128),
    "olmo2": _SwaSpec(default_pattern=4),
    "afmoe": _SwaSpec(default_pattern=4),
    "mellum": _SwaSpec(default_pattern=4),
    "laguna": _SwaSpec(default_pattern=4, dense_first=True),
    "granite-swa": _SwaSpec(),
    "lfm3": _SwaSpec(),
    "mimo2": _SwaSpec(),
    "inkling2": _SwaSpec(),
    "flint": _SwaSpec(),
}


def _resolve_layer_kv_geometry(
    meta: dict[str, Any],
    layers: int,
    *,
    key_field: str = "attention.key_length",
    value_field: str = "attention.value_length",
) -> tuple[list[int], list[int], list[int]] | None:
    """Resolve per-layer (kv_heads, key_lengths, value_lengths) with llama.cpp defaults.

    Missing ``head_count_kv`` defaults to ``head_count``; missing
    ``key_length``/``value_length`` default to ``embedding_length // head_count``.
    """
    heads = _per_layer_values(meta.get("attention.head_count"), layers)
    embeddings = _per_layer_values(meta.get("embedding_length"), layers)
    kv_heads = _per_layer_values(meta.get("attention.head_count_kv"), layers)
    if kv_heads is None:
        kv_heads = heads
    if kv_heads is None:
        return None
    raw_keys = (
        _per_layer_values(meta.get(key_field), layers)
        if key_field in meta
        else None
    )
    if key_field in meta and meta.get(key_field) is not None and raw_keys is None:
        return None
    raw_values = (
        _per_layer_values(meta.get(value_field), layers)
        if value_field in meta
        else None
    )
    if value_field in meta and meta.get(value_field) is not None and raw_values is None:
        return None
    resolved_keys: list[int] = []
    resolved_values: list[int] = []
    for i in range(layers):
        n_kv = kv_heads[i]
        if n_kv < 0:
            return None
        if n_kv == 0:
            resolved_keys.append(0)
            resolved_values.append(0)
            continue
        key_len = raw_keys[i] if raw_keys is not None else None
        val_len = raw_values[i] if raw_values is not None else None
        if key_len is None or val_len is None:
            if (
                heads is None
                or embeddings is None
                or heads[i] <= 0
                or embeddings[i] <= 0
                or embeddings[i] % heads[i] != 0
            ):
                return None
            default_dim = embeddings[i] // heads[i]
            key_len = default_dim if key_len is None else key_len
            val_len = default_dim if val_len is None else val_len
        if key_len <= 0 or val_len <= 0:
            return None
        resolved_keys.append(key_len)
        resolved_values.append(val_len)
    return kv_heads, resolved_keys, resolved_values


def kv_bytes_per_token_f16_from_meta(meta: dict[str, Any]) -> int | None:
    """Calculate f16 KV bytes/token from decoded GGUF metadata when safe."""
    try:
        layers = int(meta["block_count"])
    except (KeyError, TypeError, ValueError):
        return None
    if layers <= 0:
        return None

    # llama.cpp's sliding-window allocation is architecture-specific and is
    # often much smaller than full-context KV. Keep the measured family
    # fallback for those models unless SWA is disabled in llama.cpp (phi3).
    architecture = str(meta.get("architecture", "")).lower()
    swa_spec = _SWA_ARCH_DEFAULTS.get(architecture)
    if not (swa_spec is not None and swa_spec.swa_disabled):
        sliding = meta.get("attention.sliding_window")
        if isinstance(sliding, int) and sliding > 0:
            return None
        if isinstance(sliding, list) and any(int(item) > 0 for item in sliding):
            return None

    if architecture in _QWEN_HYBRID_ARCHS:
        return _hybrid_kv_bytes_per_token_f16(meta, layers)
    geometry = _resolve_layer_kv_geometry(meta, layers)
    if geometry is None:
        return None
    kv_heads, key_lengths, value_lengths = geometry

    total_elements = 0
    for layer in range(layers):
        n_kv = kv_heads[layer]
        if n_kv == 0:
            # Hybrid recurrent layers have no token-growing KV allocation.
            continue
        total_elements += n_kv * (key_lengths[layer] + value_lengths[layer])

    # One f16 K element and one f16 V element are already represented in the
    # sum above; each element occupies two bytes.
    return total_elements * 2 if total_elements > 0 else None


@lru_cache(maxsize=128)
def _kv_bytes_per_token_f16_cached(path: str, file_size: int, mtime_ns: int) -> int | None:
    """Cached implementation keyed by file identity-relevant stat fields."""
    del file_size, mtime_ns  # values deliberately participate in the cache key
    return kv_bytes_per_token_f16_from_meta(read_gguf_meta(path))


def recurrent_state_bytes(path: Path | str, n_seq: int = 1) -> int | None:
    """Qwen hybrid f32 state; n_seq is state rows (sequences x (1 + rollback snapshots))."""
    meta = read_gguf_meta(path)
    if str(meta.get("architecture", "")).lower() not in _QWEN_HYBRID_ARCHS:
        return None
    try:
        layers = int(meta["block_count"])
        main_layers = layers - int(meta.get("nextn_predict_layers", 0))
        conv = int(meta["ssm.conv_kernel"])
        inner = int(meta["ssm.inner_size"])
        state = int(meta["ssm.state_size"])
        groups = int(meta["ssm.group_count"])
    except (KeyError, TypeError, ValueError):
        return None
    if not 0 < main_layers <= layers or n_seq <= 0 or min(conv, inner, state, groups) < 0:
        return None
    recurrent = meta.get("attention.recurrent_layers")
    if recurrent is not None:
        if not isinstance(recurrent, list) or len(recurrent) != layers:
            return None
        n_recurrent = sum(bool(value) for value in recurrent[:main_layers])
    else:
        try:
            interval = int(meta.get("full_attention_interval", 4))
        except (TypeError, ValueError):
            return None
        if interval <= 0:
            return None
        n_recurrent = sum((i + 1) % interval != 0 for i in range(main_layers))
    n_embd_r = max(conv - 1, 0) * (inner + 2 * groups * state)
    n_embd_s = state * inner
    return n_recurrent * (n_embd_r + n_embd_s) * 4 * n_seq


def _hybrid_kv_bytes_per_token_f16(meta: dict[str, Any], layers: int) -> int | None:
    """Count only main-model attention layers, excluding recurrent and MTP KV."""
    kv_heads = _per_layer_values(meta.get("attention.head_count_kv"), layers)
    key_lengths = _per_layer_values(meta.get("attention.key_length"), layers)
    value_lengths = _per_layer_values(meta.get("attention.value_length"), layers)
    if kv_heads is None or key_lengths is None or value_lengths is None:
        return None
    try:
        main_layers = layers - int(meta.get("nextn_predict_layers", 0))
    except (TypeError, ValueError):
        return None
    if not 0 < main_layers <= layers:
        return None
    recurrent = meta.get("attention.recurrent_layers")
    if recurrent is not None:
        if not isinstance(recurrent, list) or len(recurrent) != layers:
            return None
        attention_layers = [i for i in range(main_layers) if not recurrent[i]]
    else:
        try:
            interval = int(meta.get("full_attention_interval", 4))
        except (TypeError, ValueError):
            return None
        if interval <= 0:
            return None
        attention_layers = [i for i in range(main_layers) if (i + 1) % interval == 0]
    total_elements = 0
    for i in attention_layers:
        if kv_heads[i] < 0 or key_lengths[i] <= 0 or value_lengths[i] <= 0:
            return None
        total_elements += kv_heads[i] * (key_lengths[i] + value_lengths[i])
        if meta.get("attention.indexer.head_count"):
            # qwen4exp lightning indexer: llama.cpp adds a K-only cache, one
            # attention-key-sized row per token, on every attention layer.
            total_elements += key_lengths[i]
    return total_elements * 2 if total_elements > 0 else None


def kv_bytes_per_token_f16(path: Path | str) -> int | None:
    """Calculate f16 KV bytes/token from GGUF attention geometry when safe.

    Returns ``None`` when metadata is incomplete or the architecture needs
    special sliding-window accounting, allowing callers to retain their
    conservative family-based fallback.
    """
    p = Path(path)
    try:
        stat = p.stat()
        resolved = str(p.resolve())
    except OSError:
        return None
    return _kv_bytes_per_token_f16_cached(resolved, stat.st_size, stat.st_mtime_ns)


def kv_bytes_f16_at_ctx_from_meta(
    meta: dict[str, Any], ctx: int, n_ubatch: int = 512, n_seq: int = 1
) -> int | None:
    """Calculate the f16 KV allocation at *ctx* from decoded metadata."""
    if ctx <= 0 or n_ubatch < 0 or n_seq <= 0 or not meta:
        return None
    arch = str(meta.get("architecture", "")).lower()
    spec = _SWA_ARCH_DEFAULTS.get(arch)
    if spec is None:
        per_token = kv_bytes_per_token_f16_from_meta(meta)
        return per_token * ctx if per_token is not None else None
    try:
        layers = int(meta["block_count"])
        shared = int(meta.get("attention.shared_kv_layers", 0))
    except (KeyError, TypeError, ValueError):
        return None
    if layers <= 0 or not (0 <= shared < layers):
        return None
    if shared != 0 and not spec.supports_shared_kv:
        return None
    own_layers = layers - shared
    full_geom = _resolve_layer_kv_geometry(meta, layers)
    if full_geom is None:
        return None
    kv_heads, key_lengths, value_lengths = full_geom

    seq_ctx = ctx if n_seq == 1 else ((ctx // n_seq + 255) // 256) * 256
    full_cells = seq_ctx * n_seq

    if spec.swa_disabled:
        total = 0
        for i in range(own_layers):
            if kv_heads[i] == 0:
                continue
            total += kv_heads[i] * (key_lengths[i] + value_lengths[i]) * 2 * full_cells
        return total if total > 0 else None

    raw_window = meta.get("attention.sliding_window", spec.default_window)
    if raw_window is None:
        return None
    try:
        window = int(raw_window)
    except (TypeError, ValueError):
        return None
    if window < 0:
        return None

    if window == 0:
        swa_layers = [False] * layers
        swa_cells = full_cells
    else:
        pattern = meta.get("attention.sliding_window_pattern", spec.default_pattern)
        if isinstance(pattern, list) and len(pattern) == layers:
            swa_layers = [bool(value) for value in pattern]
        elif isinstance(pattern, int) and not isinstance(pattern, bool) and pattern >= 0:
            if spec.dense_first:
                swa_layers = [pattern == 0 or i % pattern != 0 for i in range(layers)]
            else:
                swa_layers = [pattern == 0 or i % pattern < pattern - 1 for i in range(layers)]
        else:
            return None
        swa_cells = ((min(seq_ctx, window + n_ubatch) + 255) // 256) * 256 * n_seq

    swa_key_lengths = key_lengths
    swa_value_lengths = value_lengths
    if spec.uses_swa_head_dims:
        # gemma4.cpp requires key_length_swa and value_length_swa.
        if (
            meta.get("attention.key_length_swa") is None
            or meta.get("attention.value_length_swa") is None
        ):
            return None
        swa_geom = _resolve_layer_kv_geometry(
            meta,
            layers,
            key_field="attention.key_length_swa",
            value_field="attention.value_length_swa",
        )
        if swa_geom is None:
            return None
        _, swa_key_lengths, swa_value_lengths = swa_geom

    total = 0
    for i in range(own_layers):
        if kv_heads[i] == 0:
            continue
        is_swa = swa_layers[i]
        key_length = swa_key_lengths[i] if is_swa else key_lengths[i]
        value_length = swa_value_lengths[i] if is_swa else value_lengths[i]
        total += kv_heads[i] * (key_length + value_length) * 2 * (swa_cells if is_swa else full_cells)
    return total if total > 0 else None


def kv_bytes_f16_at_ctx(
    path: Path | str, ctx: int, n_ubatch: int = 512, n_seq: int = 1
) -> int | None:
    """Calculate the f16 KV allocation at *ctx*, including supported SWA caches.

    With ``n_seq`` > 1 (``--parallel``, non-unified KV) llama.cpp gives each
    sequence its own SWA window, so the SWA cells scale with ``n_seq``.
    """
    if ctx <= 0 or n_ubatch < 0 or n_seq <= 0:
        return None
    return kv_bytes_f16_at_ctx_from_meta(read_gguf_meta(path), ctx, n_ubatch=n_ubatch, n_seq=n_seq)


def max_layer_kv_bytes_f16_per_token(path: Path | str) -> int | None:
    """Largest main attention layer's f16 K+V bytes/token, or unknown."""
    meta = read_gguf_meta(path)
    try:
        layers = int(meta["block_count"])
        main_layers = layers - int(meta.get("nextn_predict_layers", 0))
    except (KeyError, TypeError, ValueError):
        return None
    if not 0 < main_layers <= layers:
        return None
    kv_heads = _per_layer_values(meta.get("attention.head_count_kv"), layers)
    keys = _per_layer_values(meta.get("attention.key_length"), layers)
    values = _per_layer_values(meta.get("attention.value_length"), layers)
    heads = _per_layer_values(meta.get("attention.head_count"), layers)
    embeddings = _per_layer_values(meta.get("embedding_length"), layers)
    if kv_heads is None:
        return None
    attention_layers = list(range(main_layers))
    if meta.get("architecture") in _QWEN_HYBRID_ARCHS:
        recurrent = meta.get("attention.recurrent_layers")
        if recurrent is not None:
            if not isinstance(recurrent, list) or len(recurrent) != layers:
                return None
            attention_layers = [i for i in attention_layers if not recurrent[i]]
        else:
            try:
                interval = int(meta.get("full_attention_interval", 4))
            except (TypeError, ValueError):
                return None
            if interval <= 0:
                return None
            attention_layers = [i for i in attention_layers if (i + 1) % interval == 0]
    sizes = []
    for i in attention_layers:
        if kv_heads[i] < 0:
            return None
        if kv_heads[i] == 0:
            continue
        key = keys[i] if keys is not None else None
        value = values[i] if values is not None else None
        if key is None or value is None:
            if heads is None or embeddings is None or heads[i] <= 0:
                return None
            if embeddings[i] <= 0 or embeddings[i] % heads[i]:
                return None
            key = key if key is not None else embeddings[i] // heads[i]
            value = value if value is not None else embeddings[i] // heads[i]
        if key <= 0 or value <= 0:
            return None
        sizes.append(kv_heads[i] * (key + value) * 2)
    return max(sizes, default=None)


def _hash_metadata_value(digest: Any, value: Any) -> None:
    """Stream a deterministic representation into *digest* without giant reprs."""
    if isinstance(value, bytes):
        digest.update(b"b")
        digest.update(value)
        return
    if isinstance(value, str):
        digest.update(b"s")
        digest.update(value.encode("utf-8", errors="surrogatepass"))
        return
    if isinstance(value, dict):
        digest.update(b"{")
        for key in sorted(value, key=str):
            _hash_metadata_value(digest, str(key))
            _hash_metadata_value(digest, value[key])
        digest.update(b"}")
        return
    if isinstance(value, (list, tuple)):
        digest.update(b"[")
        for item in value:
            _hash_metadata_value(digest, item)
            digest.update(b"\0")
        digest.update(b"]")
        return
    # gguf-py may expose numpy arrays/scalars. Convert those through their
    # stable Python representation while keeping numpy an optional dependency.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        _hash_metadata_value(digest, tolist())
        return
    digest.update(f"{type(value).__name__}:{value}".encode("utf-8", errors="replace"))


def mtp_draft_kv_bytes(path: Path | str, ctx: int) -> int | None:
    """Size the full-context f16 KV cache for embedded or standalone MTP layers."""
    meta = read_gguf_meta(path)
    if not meta or ctx < 0:
        return None
    sidecar = meta.get("architecture") in {"qwen35_mtp", "qwen35moe_mtp"}
    try:
        n_mtp = int(meta.get("nextn_predict_layers", 0))
        if not sidecar and n_mtp == 0:
            return 0
        layers = int(meta["block_count"])
    except (KeyError, TypeError, ValueError):
        return None
    if sidecar:
        n_mtp = layers
    if layers <= 0 or not 0 < n_mtp <= layers:
        return None
    kv_heads = _per_layer_values(meta.get("attention.head_count_kv"), layers)
    key_lengths = _per_layer_values(meta.get("attention.key_length"), layers)
    value_lengths = _per_layer_values(meta.get("attention.value_length"), layers)
    if kv_heads is None or key_lengths is None or value_lengths is None:
        return None
    per_token = 0
    for i in range(layers - n_mtp, layers):
        if kv_heads[i] < 0 or key_lengths[i] <= 0 or value_lengths[i] <= 0:
            return None
        per_token += kv_heads[i] * (key_lengths[i] + value_lengths[i]) * 2
        if meta.get("attention.indexer.head_count"):
            per_token += key_lengths[i] * 2  # K-only indexer cache, as above
    return ctx * per_token


def dflash_draft_kv_bytes(
    path: Path | str, ctx: int, n_ubatch: int = 512, n_seq: int = 1
) -> int | None:
    """Size the f16 KV cache for a standalone DFlash/DFlash2 drafter.

    Matches llama.cpp b12986 ``src/models/dflash.cpp``: standard full-context
    KV cache unless ``attention.sliding_window`` > 0, in which case layers
    flagged true in ``attention.sliding_window_pattern`` use an SWA sub-cache.
    """
    meta = read_gguf_meta(path)
    if not meta or ctx < 0 or n_ubatch < 0 or n_seq <= 0:
        return None
    if ctx == 0:
        return 0
    try:
        layers = int(meta["block_count"])
    except (KeyError, TypeError, ValueError):
        return None
    if layers <= 0:
        return None
    kv_heads = _per_layer_values(meta.get("attention.head_count_kv"), layers)
    key_lengths = _per_layer_values(meta.get("attention.key_length"), layers)
    value_lengths = _per_layer_values(meta.get("attention.value_length"), layers)
    if kv_heads is None or key_lengths is None or value_lengths is None:
        return None
    raw_window = meta.get("attention.sliding_window")
    try:
        window = int(raw_window) if raw_window is not None else 0
    except (TypeError, ValueError):
        return None
    if window > 0:
        pattern = meta.get("attention.sliding_window_pattern")
        if not isinstance(pattern, list) or len(pattern) != layers:
            return None
        swa_layers = [bool(value) for value in pattern]
        seq_ctx = ctx if n_seq == 1 else ((ctx // n_seq + 255) // 256) * 256
        swa_cells = ((min(seq_ctx, window + n_ubatch) + 255) // 256) * 256 * n_seq
        full_ctx = seq_ctx * n_seq
    else:
        swa_layers = [False] * layers
        swa_cells = 0
        full_ctx = ctx
    total = 0
    for i, is_swa in enumerate(swa_layers):
        if kv_heads[i] < 0 or key_lengths[i] <= 0 or value_lengths[i] <= 0:
            return None
        total += kv_heads[i] * (key_lengths[i] + value_lengths[i]) * 2 * (swa_cells if is_swa else full_ctx)
    return total


def tokenizer_fingerprint(path: Path | str) -> str | None:
    """Hash tokenizer-defining GGUF metadata, or return None when unavailable.

    Matching architecture names are not enough for speculative decoding: the
    target and draft must assign identical token IDs. Hashing the vocabulary,
    merges, tokenizer implementation, and special IDs gives draft discovery a
    positive compatibility signal without loading model tensors.
    """
    p = Path(path)
    if not p.exists():
        return None
    try:
        reader = _gguf_reader(p)
    except Exception as exc:
        log.debug("gguf tokenizer read failed for %s: %s", p, exc)
        return None

    digest = hashlib.sha256()
    found_vocabulary = False
    found_any = False
    for key in _TOKENIZER_IDENTITY_KEYS:
        field = reader.get_field(key)
        if field is None:
            continue
        try:
            value = field.contents()
        except Exception:
            continue
        found_any = True
        if key in ("tokenizer.ggml.tokens", "tokenizer.ggml.merges"):
            found_vocabulary = True
        digest.update(key.encode())
        digest.update(b"\0")
        _hash_metadata_value(digest, value)
        digest.update(b"\n")
    if not found_any or not found_vocabulary:
        return None
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# MTP detection
# ---------------------------------------------------------------------------


def has_mtp_heads(path: Path | str) -> bool:
    """Return True if the GGUF at *path* contains real MTP heads.

    Checks metadata — not the filename. The canonical signal is
    ``nextn_predict_layers > 0`` in the GGUF kv store. Stand-alone MTP-only
    GGUFs (architecture ``qwen35_mtp`` / ``qwen35moe_mtp``) also count.
    """
    meta = read_gguf_meta(path)
    if not meta:
        return False
    arch = meta.get("architecture", "")
    if arch in ("qwen35_mtp", "qwen35moe_mtp"):
        return True
    nextn = meta.get("nextn_predict_layers", 0)
    if isinstance(nextn, int) and nextn > 0:
        return True
    return False


def is_hybrid_ssm(path: Path | str) -> bool:
    """Return True if the GGUF is a hybrid SSM+attention architecture.

    Today this means the Qwen3.5/3.6 family (dense or MoE) which use GDN
    (gated delta net) layers — a recurrent state-space-like attention
    hybrid. These architectures are known to perform poorly with SYCL MTP
    speculative decoding on Xe2 (Battlemage, Lunar Lake).
    """
    meta = read_gguf_meta(path)
    arch = meta.get("architecture", "")
    # qwen35 and qwen35moe (with or without the _mtp suffix) are the
    # known hybrid SSM+attention families today.
    return arch.startswith("qwen35")


# ---------------------------------------------------------------------------
# MoE detection
# ---------------------------------------------------------------------------

# Architecture strings that unambiguously indicate a Mixture-of-Experts model.
# Keep this conservative: only add prefixes once they're confirmed by real
# GGUF metadata.
_MOE_ARCH_PREFIXES: tuple[str, ...] = (
    "qwen2moe",
    "qwen3moe",
    "qwen35moe",
    "qwen36moe",
    "llama4",
    "mixtral",
    "deepseek2",
    "deepseek3",
    "glm4",
)
# Deliberately excludes "gemma4": dense and MoE Gemma-4 GGUFs share the same
# architecture string, so prefix matching would false-positive on dense
# models. is_moe() falls back to the expert_count metadata field for these.

# GGUF keys that may hold the total number of experts per MoE layer. Different
# converter paths use different names, so we try the common ones in order.
_EXPERT_COUNT_KEYS: tuple[str, ...] = (
    "expert_count",
    "num_experts",
    "moe_expert_count",
    "n_experts",
    "moe_num_experts",
)


def _expert_count_key_candidates(arch: str) -> list[str]:
    """Return GGUF keys to inspect for the total expert count.

    Architecture-prefixed variants are tried first (the convention used by
    most upstream converters), then the bare key names for tools that omit
    the prefix.
    """
    keys: list[str] = []
    if arch:
        keys.extend(f"{arch}.{key}" for key in _EXPERT_COUNT_KEYS)
    keys.extend(_EXPERT_COUNT_KEYS)
    return keys


def is_moe(path: Path | str) -> bool:
    """Return True if the GGUF at *path* is a MoE architecture.

    Detection is based on the architecture string from GGUF metadata. This
    is a heuristic; it will miss MoE variants whose metadata uses a generic
    architecture name until they're added to ``_MOE_ARCH_PREFIXES``.
    """
    meta = read_gguf_meta(path)
    arch = meta.get("architecture", "").lower()
    if not arch:
        return False
    if any(arch.startswith(prefix) for prefix in _MOE_ARCH_PREFIXES):
        return True
    # Some converters label generic architectures with an explicit MoE key.
    return any(meta.get(key) is not None for key in _EXPERT_COUNT_KEYS)


def expert_count(path: Path | str) -> int | None:
    """Return the total number of experts per MoE layer, if known."""
    meta = read_gguf_meta(path)
    arch = meta.get("architecture", "")
    # Try architecture-specific keys first, then generic ones.
    keys = _expert_count_key_candidates(arch)
    for key in keys:
        value = meta.get(key)
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str):
            try:
                n = int(value)
                if n > 0:
                    return n
            except ValueError:
                pass
    return None


def trained_context_length(path: Path | str) -> int | None:
    """Return the model's trained context length, if known.

    Never raises: missing or malformed files return None.
    """
    meta = read_gguf_meta(path)
    arch = meta.get("architecture", "")
    # Architecture-specific key is canonical; keep a bare fallback so mocked
    # metadata and alternate converter spellings still work.
    keys: list[str] = []
    if arch:
        keys.append(f"{arch}.context_length")
    keys.append("context_length")
    for key in keys:
        value = meta.get(key)
        if isinstance(value, int) and value > 0:
            return value
        if isinstance(value, str):
            try:
                n = int(value)
                if n > 0:
                    return n
            except ValueError:
                pass
    return None


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def mtp_info(path: Path | str) -> dict[str, Any]:
    """Return a human-readable summary of MTP-relevant metadata."""
    meta = read_gguf_meta(path)
    return {
        "path": str(path),
        "architecture": meta.get("architecture", "unknown"),
        "block_count": meta.get("block_count", "unknown"),
        "nextn_predict_layers": meta.get("nextn_predict_layers", 0),
        "has_mtp_heads": has_mtp_heads(path),
        "is_hybrid_ssm": is_hybrid_ssm(path),
    }


# Map GGML quantization type -> bytes per element. SYCL/Vulkan keep quantized
# weights in their packed device format, so the raw tensor byte size is the
# dominant weight-VRAM term.
_BYTES_PER_ELEMENT: dict[gguf.GGMLQuantizationType, float] = {
    qtype: block_bytes / block_size
    for qtype, (block_size, block_bytes) in gguf.GGML_QUANT_SIZES.items()
}


def _tensor_vram_bytes(tensor: Any) -> int:
    """Return the packed VRAM bytes for a single GGUF tensor.

    For quantized tensors this is the raw quantized size (which is how SYCL
    stores them on device). For unquantized types it is n_elements * bytes/elem.
    """
    try:
        # n_bytes is the exact on-disk tensor payload size; for GGUF this is
        # also the device-side size for quantized weights.
        return int(tensor.n_bytes)
    except Exception:
        pass
    try:
        bpe = _BYTES_PER_ELEMENT.get(tensor.tensor_type)
        if bpe is not None:
            return int(tensor.n_elements * bpe)
    except Exception:
        pass
    return 0


# ---------------------------------------------------------------------------
# Override-tensor helpers (--override-tensor <pattern>=CPU)
# ---------------------------------------------------------------------------

_OVERRIDABLE_BUFFER_TYPE = "CPU"


def _expert_projection_class(name: str) -> str | None:
    """Projection class of a routed-expert tensor, e.g. 'gate_up', 'down'.

    Some upstream MoE checkpoints spell the routed-expert marker ``chexps``
    (e.g. ``blk.0.ffn_down_chexps.weight``); the optional ``ch`` prefix is
    kept out of the projection class so pattern generation groups by the
    projection type, not by the spelling variant.
    """
    m = re.match(r"^blk\.\d+\.ffn_(.+?)_(?:ch)?exps\.", name)
    return m.group(1) if m else None


def override_tensor_saved_bytes(table: dict[str, int], patterns: list[str]) -> int:
    """Bytes that would move off the GPU for the given ``--override-tensor`` patterns.

    Verified against llama.cpp ``src/llama-model-loader.cpp:1161-1162``: each
    pattern is applied with ``std::regex_search`` over the full tensor name, so
    the Python side uses ``re.search`` for a faithful byte count.
    """
    compiled: list[re.Pattern[str]] = []
    for pat in patterns:
        try:
            compiled.append(re.compile(pat))
        except re.error as exc:
            raise ValueError(f"invalid override-tensor regex {pat!r}: {exc}") from exc
    return sum(
        nbytes
        for name, nbytes in table.items()
        if not _is_host_only_tensor(name) and any(c.search(name) for c in compiled)
    )


def validate_override_patterns(
    table: dict[str, int] | None, patterns: list[str]
) -> tuple[bool, str]:
    """Return (ok, error_message) for a proposed list of regex patterns.

    A pattern that matches zero tensors is rejected: unlike ``--n-cpu-moe``,
    ``-ot`` silently does nothing when its regex is wrong, and the only way
    to catch that without real hardware is to validate against the model's
    actual tensor list.
    """
    if table is None:
        return True, ""  # cannot validate without a readable GGUF
    for pat in patterns:
        try:
            compiled = re.compile(pat)
        except re.error as exc:
            return False, f"override_tensor regex {pat!r} is invalid: {exc}"
        if not any(compiled.search(name) for name in table):
            return False, f"override_tensor pattern {pat!r} matches zero tensors"
    return True, ""


def propose_override_tensor_patterns(table: dict[str, int]) -> list[str]:
    """Generate candidate ``--override-tensor`` regexes from real tensor names.

    Candidates are ordered from the cheapest expected throughput cost to the
    most expensive. The projection class that offloads the fewest bytes is
    tried first because moving less weight off the GPU means fewer PCIe
    round-trips per token; heavier options follow. The last candidate always
    offloads every routed-expert tensor, mirroring full ``--n-cpu-moe``.
    """
    if not table:
        return []
    by_class: dict[str, int] = {}
    for name, nbytes in table.items():
        if _expert_tensor_layer(name) is None:
            continue
        cls = _expert_projection_class(name)
        if cls is None:
            continue
        by_class[cls] = by_class.get(cls, 0) + nbytes
    if not by_class:
        return []
    # Cheapest-first: offload the smallest projection class first.
    ordered = sorted(by_class, key=lambda c: by_class[c])
    # Match both plain ``_exps`` and the upstream ``_chexps`` spelling, but
    # not shared experts (``_shexp``) or router gates (``_inp``).
    catch_all = r"blk\.\d+\.ffn_.*_(?:ch)?exps\."
    candidates: list[str] = []
    for cls in ordered:
        pat = rf"blk\.\d+\.ffn_{re.escape(cls)}_(?:ch)?exps\."
        # Skip if the catch-all would be identical (only one projection class).
        if pat != catch_all:
            candidates.append(pat)
    # Final fallback: all routed expert tensors, regardless of projection.
    candidates.append(catch_all)
    return candidates


# Routed-expert tensors are the ones llama.cpp's --n-cpu-moe N moves to the
# host: the per-layer `_exps` tensors of layers 0..N-1. Shared experts
# (ffn_*_shexp) and router gates (ffn_gate_inp) stay on the GPU, as do
# attention and embedding tensors.
#
# Match on the `_exps` marker rather than an enumerated list of projection
# names. Models fuse projections differently -- Gemma 4 26B-A4B ships
# `blk.N.ffn_gate_up_exps.weight`, a single fused gate+up tensor -- and an
# enumeration of {gate,up,down}_exps silently counted only the down
# projection there, under-reporting expert bytes by ~2.7x (143 MB/layer
# against a measured 393 MB/layer). Under-counting pushes
# min_moe_offload_layers to demand far more offloaded layers than needed,
# which is the expensive direction: on a B60 at ctx 16384, full offload cost
# 79% of prompt-eval throughput. Any future fusion spelling is matched by
# construction here.
#
# `.scale` sub-tensors (e.g. blk.N.ffn_down_exps.scale) are counted: they are
# quantisation metadata for those expert weights and travel with them to the
# host, so excluding them would under-report the saving again, just by less.
_EXPERT_TENSOR_RE = re.compile(r"^blk\.(\d+)\.ffn_\w*exps\b")
_SHARED_EXPERT_MARKER = "shexp"

# A sparse MoE keeps the large majority of its weights in routed experts. If
# the matched share falls below this, the tensor naming almost certainly moved
# again and we are silently under-counting, so warn loudly and name the
# tensors we failed to match. This is the check that would have caught the
# fused-projection bug without hardware.
_MIN_PLAUSIBLE_EXPERT_SHARE = 0.20


def _expert_tensor_layer(name: str) -> int | None:
    """Layer index of a routed-expert tensor name, or None.

    Shared experts are excluded: they are resident on every token, so
    llama.cpp keeps them on the device and --n-cpu-moe does not move them.
    """
    if _SHARED_EXPERT_MARKER in name:
        return None
    m = _EXPERT_TENSOR_RE.match(name)
    return int(m.group(1)) if m else None


# llama.cpp's gguf-split naming: ``<prefix>-00001-of-00003.gguf``. Only the
# first shard is passed to ``-m``; llama.cpp opens the siblings itself.
_SPLIT_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE
)


def split_info(path: Path | str) -> tuple[int, int] | None:
    """Return ``(index, total)`` for a split GGUF shard name, else None."""
    match = _SPLIT_RE.match(Path(path).name)
    if match is None:
        return None
    index, total = int(match["index"]), int(match["total"])
    if total < 1 or index < 1 or index > total:
        return None
    return index, total


def is_secondary_shard(path: Path | str) -> bool:
    """True for shards 2..N, which are never registered or passed to ``-m``."""
    info = split_info(path)
    return info is not None and info[0] > 1


def gguf_shards(path: Path | str) -> list[Path]:
    """Every shard path of a split model (expected, not necessarily present).

    A single-file model returns ``[path]``.
    """
    p = Path(path)
    match = _SPLIT_RE.match(p.name)
    info = split_info(p)
    if match is None or info is None:
        return [p]
    width = len(match["index"])
    total_text = match["total"]
    return [
        p.with_name(f"{match['prefix']}-{i:0{width}d}-of-{total_text}.gguf")
        for i in range(1, info[1] + 1)
    ]


def missing_shards(path: Path | str) -> list[Path]:
    """Shards of a split model that are not on disk."""
    return [shard for shard in gguf_shards(path) if not shard.exists()]


# llama.cpp keeps input-layer tensors in host memory whatever -ngl says
# (llama-model.cpp sets dev_input to the CPU). per_layer_token_embd is one of
# them: small in Gemma 3n, but an 11 GB table in Qwen4-35B-A3B, so it must not
# count as VRAM. The token_embd input tensor is still counted, as before.
def _is_host_only_tensor(name: str) -> bool:
    return name.startswith("per_layer_token_embd.")


def input_embedding_bytes(path: Path | str) -> int:
    """Combined byte size of ``token_embd.*`` and ``per_layer_token_embd.*`` tensors.

    Includes quantized ``.scale`` sub-tensors. Returns ``0`` when the file or
    tensor table cannot be read.
    """
    table = weight_tensor_table(path)
    if not table:
        return 0
    return sum(
        int(size)
        for name, size in table.items()
        if name.startswith(("token_embd.", "per_layer_token_embd."))
    )


def gguf_weight_bytes(path: Path | str) -> int:
    """Weight bytes llama.cpp puts on the GPU: the file size, or the tensor
    scan for models with per-layer input embeddings that stay in host RAM."""
    total = gguf_total_bytes(path)
    if read_gguf_meta(path).get("embedding_length_per_layer_input"):
        total = estimate_weight_vram_bytes(path) or total
    return total


def gguf_total_bytes(path: Path | str) -> int:
    """Combined size of every present shard (the file size for single files)."""
    total = 0
    for shard in gguf_shards(path):
        try:
            total += shard.stat().st_size
        except OSError:
            continue
    return total


def scan_weight_tensors(path: Path | str) -> tuple[int, dict[int, int]] | None:
    """Cached :func:`_scan_weight_tensors`: parsing a GGUF with a large vocabulary
    takes seconds, and the VRAM estimate asks for the same file again and again."""
    try:
        p = Path(path).resolve()
    except OSError:
        return None
    shards = gguf_shards(p)
    shard_stats: list[tuple[int, int] | None] = []
    for shard in shards:
        try:
            st = shard.stat()
        except OSError:
            shard_stats.append(None)
        else:
            shard_stats.append((st.st_size, st.st_mtime_ns))
    stats_key = tuple(shard_stats)
    if not stats_key or None in stats_key:
        return None
    scan = _scan_weight_tensors_cached(str(shards[0]), stats_key)
    return None if scan is None else (scan[0], dict(scan[1]))


@lru_cache(maxsize=128)
def _scan_weight_tensors_cached(
    path: str, shard_stats: tuple[tuple[int, int] | None, ...]
) -> tuple[int, dict[int, int]] | None:
    del shard_stats  # Stat values for every shard participate in cache invalidation.
    return _scan_weight_tensors(path)


def _scan_weight_tensors(path: Path | str) -> tuple[int, dict[int, int]] | None:
    """One pass over the GGUF tensor table.

    Returns ``(total_weight_bytes, {layer_idx: routed_expert_bytes})``, or
    None when the file cannot be read. This is the single parser behind both
    ``estimate_weight_vram_bytes`` and the MoE offload accounting — the VRAM
    estimator and the offload search must never disagree about what a model
    weighs, so they share this scan.
    """
    p = Path(path)
    if not p.exists():
        return None
    tensors: list[Any] = []
    for shard in gguf_shards(p):
        try:
            tensors.extend(_gguf_tensors(shard))
        except Exception as exc:
            log.debug("gguf weight scan failed for %s: %s", shard, exc)
            return None

    total = 0
    expert_by_layer: dict[int, int] = {}
    unmatched_expert_names: list[str] = []
    for tensor in tensors:
        name = getattr(tensor, "name", "") or ""
        if _is_host_only_tensor(name):
            continue
        nbytes = _tensor_vram_bytes(tensor)
        total += nbytes
        layer = _expert_tensor_layer(name)
        if layer is not None:
            expert_by_layer[layer] = expert_by_layer.get(layer, 0) + nbytes
        elif "exps" in name and _SHARED_EXPERT_MARKER not in name:
            # Looks like a routed-expert tensor but did not parse as one.
            unmatched_expert_names.append(name)

    expert_bytes = sum(expert_by_layer.values())
    looks_moe = bool(expert_by_layer) or bool(unmatched_expert_names)
    if looks_moe and total > 0:
        share = expert_bytes / total
        if share < _MIN_PLAUSIBLE_EXPERT_SHARE:
            log.warning(
                "%s: routed-expert tensors are only %.1f%% of total weight bytes, "
                "which is implausibly low for a MoE model -- expert offload "
                "accounting is probably under-counting. Unmatched expert-like "
                "tensors: %s",
                p.name,
                share * 100,
                ", ".join(sorted(set(unmatched_expert_names))[:8]) or "(none)",
            )
    return total, expert_by_layer


def estimate_weight_vram_bytes(path: Path | str, *, n_cpu_moe: int = 0) -> int | None:
    """Estimate the VRAM footprint of the model weights alone.

    Sums the raw quantized tensor sizes from the GGUF file, which closely
    matches the device-side footprint on SYCL/Vulkan. Falls back to the file
    size if the GGUF cannot be inspected.

    When ``n_cpu_moe`` > 0, subtracts the routed-expert tensor bytes of the
    first N layers — exactly the bytes ``--n-cpu-moe N`` keeps on the host
    (N is a *layer* count, not an expert count). Returns None when the GGUF
    cannot be read, and also when offload accounting was requested but the
    model is MoE yet has no recognisable expert tensors: in that case the
    offloaded bytes are genuinely unknown and callers must NOT fall back to
    counting full weights — that fallback is what made offload-configured
    models unloadable.
    """
    scan = scan_weight_tensors(path)
    if scan is None:
        return None
    total, expert_by_layer = scan
    if n_cpu_moe <= 0:
        return total
    if not expert_by_layer:
        # Parsed fine but nothing to offload: either a dense model (the flag
        # is inert and the full count is correct) or an MoE variant whose
        # tensor names we don't recognise (the full count would be wrong).
        if is_moe(path):
            log.debug(
                "gguf %s is MoE but no routed-expert tensors were found; "
                "offload bytes undetermined",
                path,
            )
            return None
        return total
    saved = sum(b for layer, b in expert_by_layer.items() if layer < n_cpu_moe)
    return total - saved


def expert_tensor_bytes_by_layer(path: Path | str) -> dict[int, int] | None:
    """Routed-expert tensor bytes per layer index, or None if unreadable."""
    scan = scan_weight_tensors(path)
    return scan[1] if scan is not None else None


# ---------------------------------------------------------------------------
# VRAM estimation
# ---------------------------------------------------------------------------


def weight_tensor_table(path: Path | str) -> dict[str, int] | None:
    """Return ``{tensor_name: packed_bytes}`` for every weight tensor, or None.

    This is the single parser behind both the offload byte counters and the
    override-tensor pattern generator, so they can never disagree about what
    a model weighs or what a regex actually matches.
    """
    p = Path(path)
    if not p.exists():
        return None
    table: dict[str, int] = {}
    for shard in gguf_shards(p):
        try:
            shard_tensors = _gguf_tensors(shard)
        except Exception as exc:
            log.debug("gguf weight table read failed for %s: %s", shard, exc)
            return None
        for tensor in shard_tensors:
            table[getattr(tensor, "name", "") or ""] = _tensor_vram_bytes(tensor)
    return table
