"""Export PyTorch `.pt` RTRM checkpoints to flat 64B-aligned signed `.rtrm` v2 bundles.

Layout (matches `rtr-core::schema` and `rtr-ml::container`):
    header[128] || manifest_json[manifest_len] || payload[payload_len] || trailer[100]
where `manifest_len % 64 == 0` (space-padded UTF-8 JSON), every tensor section in
`payload` starts at a 64-byte-aligned offset relative to payload start, and the
Ed25519 signature (RFC 8032, pure Python stdlib) covers `header || manifest || payload`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

RTRM_MAGIC = b"RTRMV2\x00\x00"
RTRM_VERSION = 2
RTRM_ALIGN = 64

# RFC 8032 Ed25519 group constants (pure stdlib; pipeline/.venv has no cryptography/nacl).
_P = 2**255 - 19
_L = 2**252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, -1, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)
_BY = (4 * pow(5, -1, _P)) % _P


def _xrecover(y: int) -> int:
    xx = ((y * y - 1) * pow(_D * y * y + 1, -1, _P)) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x & 1:
        x = _P - x
    return x


_G = (_xrecover(_BY), _BY, 1, (_xrecover(_BY) * _BY) % _P)


def _ed_add(p: tuple[int, int, int, int], q: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x1, y1, z1, t1 = p
    x2, y2, z2, t2 = q
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (t1 * 2 * _D * t2) % _P
    d = (z1 * 2 * z2) % _P
    e, f, g, h = b - a, d - c, d + c, b + a
    return (e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P


def _ed_mul(p: tuple[int, int, int, int], e: int) -> tuple[int, int, int, int]:
    q = (0, 1, 1, 0)
    while e > 0:
        if e & 1:
            q = _ed_add(q, p)
        p = _ed_add(p, p)
        e >>= 1
    return q


def _ed_enc(p: tuple[int, int, int, int]) -> bytes:
    x, y, z, _ = p
    zi = pow(z, -1, _P)
    x, y = (x * zi) % _P, (y * zi) % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def ed25519_pubkey(seed: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _ed_enc(_ed_mul(_G, a))


def ed25519_sign(seed: bytes, msg: bytes) -> bytes:
    h = hashlib.sha512(seed).digest()
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    pub = _ed_enc(_ed_mul(_G, a))
    r = int.from_bytes(hashlib.sha512(h[32:] + msg).digest(), "little") % _L
    r_enc = _ed_enc(_ed_mul(_G, r))
    k = int.from_bytes(hashlib.sha512(r_enc + pub + msg).digest(), "little") % _L
    s = (r + k * a) % _L
    return r_enc + s.to_bytes(32, "little")


def crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0x82F63B78 & (-(crc & 1) & 0xFFFFFFFF))
    return crc ^ 0xFFFFFFFF


def load_seed(path: Path) -> bytes:
    raw = path.read_bytes()
    if len(raw) == 32:
        return raw
    txt = raw.decode("utf-8").strip()
    if len(txt) == 64:
        return bytes.fromhex(txt)
    raise ValueError(f"Signing key {path} must be 32 raw bytes or 64 hex chars")


def feature_schema_hash(schema: dict[str, Any]) -> str:
    """Canonical compact UTF-8 JSON SHA-256 matching `rtr_core::FeatureSchema::schema_hash_hex`."""
    ordered = {
        "schema_version": int(schema["schema_version"]),
        "x_mask_polarity": schema["x_mask_polarity"],
        "num_fields": [
            {"name": f["name"], "dtype": f["dtype"], "nullable": bool(f["nullable"])}
            for f in schema["num_fields"]
        ],
        "mask_fields": list(schema["mask_fields"]),
        "cat_fields": list(schema["cat_fields"]),
    }
    blob = json.dumps(ordered, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def _tensor_keys(spec: dict[str, Any], use_prior: bool) -> list[str]:
    keys = [
        "stem.freqs", "stem.plr_proj.weight", "stem.plr_proj.bias",
        "stem.emb_cat.weight", "stem.emb_owner.weight", "stem.emb_tod.weight",
        "stem.out_mlp.0.weight", "stem.out_mlp.0.bias",
        "stem.out_mlp.1.weight", "stem.out_mlp.1.bias",
        "stem.out_mlp.3.weight", "stem.out_mlp.3.bias",
    ]
    if use_prior:
        keys += [
            "prior_proj.0.weight", "prior_proj.0.bias",
            "prior_proj.1.weight", "prior_proj.1.bias",
        ]
    for i in range(int(spec["n_layers"])):
        p = f"blocks.{i}."
        keys += [
            p + "trip_attn.norm.weight", p + "trip_attn.norm.bias",
            p + "trip_attn.qkv_proj.weight", p + "trip_attn.o_proj.weight",
            p + "edge_gat.attn_vec", p + "edge_gat.norm.weight", p + "edge_gat.norm.bias",
            p + "edge_gat.q_proj.weight", p + "edge_gat.k_proj.weight", p + "edge_gat.v_proj.weight",
            p + "edge_gat.e_proj.weight", p + "edge_gat.e_proj.bias",
            p + "edge_gat.rel_emb.weight", p + "edge_gat.o_proj.weight",
            p + "ffn.norm.weight", p + "ffn.norm.bias",
            p + "ffn.w_gate.weight", p + "ffn.w_up.weight", p + "ffn.w_down.weight",
        ]
    keys += [
        "norm_out.weight", "norm_out.bias",
        "film.feed_emb.weight", "film.net.0.weight", "film.net.0.bias",
        "film.net.2.weight", "film.net.2.bias",
        "delay_mlp.0.weight", "delay_mlp.0.bias",
        "moln_head.weight", "moln_head.bias",
        "cancel_intr_head.weight", "cancel_intr_head.bias",
        "cancel_feed_head.weight", "cancel_feed_head.bias",
        "cancel_gate_head.weight", "cancel_gate_head.bias",
        "factor_head.0.weight", "factor_head.0.bias",
        "factor_head.2.weight", "factor_head.2.bias",
        "raw_nu",
    ]
    return keys


def _to_f32_list(val: Any, *, positive_only: bool = False, fallback: float = 0.0) -> list[float]:
    arr = val.detach().float().cpu().reshape(-1).numpy() if hasattr(val, "detach") else np.asarray(val, dtype=np.float32).reshape(-1)
    out: list[float] = []
    for raw in arr.tolist():
        f = float(raw)
        if not np.isfinite(f) or (positive_only and f <= 0.0):
            f = fallback
        # Round to 7 significant digits (full f32 precision, compact JSON).
        out.append(float(f"{f:.7g}"))
    return out


def _resolve_scaler_path(scaler_path_raw: str, manifest_json: Path) -> Path | None:
    p = Path(scaler_path_raw)
    if p.is_absolute():
        return p if p.is_file() else None
    candidates = [
        manifest_json.parent / p,
        Path.cwd() / p,
        Path(__file__).resolve().parents[2] / p,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _extract_embedded_scaler(
    scaler: dict[str, Any],
    *,
    fallback_num_cols: list[str],
    fallback_mask_cols: list[str],
    spec: dict[str, Any],
    x_mask_missing_is_one: bool,
) -> dict[str, Any]:
    s_num_cols = [str(c) for c in (scaler.get("num_cols") or fallback_num_cols)]
    s_mask_cols = [str(c) for c in (scaler.get("nullable_cols") or scaler.get("mask_cols") or fallback_mask_cols)]
    n_num = int(spec["n_num_features"])
    n_mask = int(spec["n_mask_features"])
    if len(s_num_cols) != n_num:
        raise ValueError(f"scaler num_cols length {len(s_num_cols)} != spec n_num_features {n_num}")
    if len(s_mask_cols) != n_mask:
        raise ValueError(f"scaler mask_cols length {len(s_mask_cols)} != spec n_mask_features {n_mask}")
    if "x_mask_missing_is_one" in scaler and bool(scaler["x_mask_missing_is_one"]) != x_mask_missing_is_one:
        raise ValueError("x_mask_missing_is_one mismatch between manifest JSON and scaler_stats.pt")

    means = _to_f32_list(scaler["mean"], positive_only=False, fallback=0.0)
    stds = _to_f32_list(scaler["std"], positive_only=True, fallback=1.0)
    if len(means) != n_num or len(stds) != n_num:
        raise ValueError(f"scaler mean/std length ({len(means)}/{len(stds)}) != n_num_features {n_num}")

    if "impute_vals" in scaler and scaler["impute_vals"] is not None:
        impute_vals = _to_f32_list(scaler["impute_vals"], positive_only=False, fallback=0.0)
        if len(impute_vals) != n_num:
            raise ValueError(f"scaler impute_vals length {len(impute_vals)} != n_num_features {n_num}")
    else:
        impute_vals = list(means)

    cat_vocab = [str(c) for c in (scaler.get("cat_vocab") or [])]
    owner_vocab = [str(o) for o in (scaler.get("owner_vocab") or [])]
    return {
        "num_cols": s_num_cols,
        "mask_cols": s_mask_cols,
        "mean": means,
        "std": stds,
        "impute_vals": impute_vals,
        "cat_vocab": cat_vocab,
        "owner_vocab": owner_vocab,
        "x_mask_missing_is_one": bool(x_mask_missing_is_one),
    }


def export_rtrm_v2(
    pt_path: Path,
    out_path: Path,
    key_path: Path,
    *,
    manifest_json: Path | None = None,
    attribution: str = "CC BY-SA 4.0 / ODbL v1.0",
) -> dict[str, Any]:
    import torch

    ck = torch.load(str(pt_path), map_location="cpu", weights_only=False)
    spec = ck["spec"]
    sd = ck["state_dict"]
    use_prior = bool(ck.get("use_prior", False))
    raw_nu = float(sd["raw_nu"].detach().float().cpu().reshape(-1)[0].item())
    student_nu = float(3.0 + 27.0 / (1.0 + np.exp(-raw_nu)))

    embedded_scaler: dict[str, Any] | None = None
    if manifest_json and manifest_json.is_file():
        meta = json.loads(manifest_json.read_text(encoding="utf-8"))
        num_cols = list(meta["expected_num_cols"])
        mask_cols = list(meta["expected_mask_cols"])
        cat_cols = list(meta["cat_cols"])
        raw_pol = meta.get("x_mask_missing_is_one", False)
        if not isinstance(raw_pol, bool):
            raise ValueError(f"manifest x_mask_missing_is_one must be a boolean, got {type(raw_pol).__name__}")
        x_mask_missing_is_one = raw_pol
        polarity = "one_is_missing_zero_is_present" if x_mask_missing_is_one else "one_is_present_zero_is_missing"
        scaler_path_raw = meta.get("scaler_path")
        if isinstance(scaler_path_raw, str) and scaler_path_raw.strip():
            scaler_file = _resolve_scaler_path(scaler_path_raw.strip(), manifest_json)
            if scaler_file is not None:
                scaler_obj = torch.load(str(scaler_file), map_location="cpu", weights_only=False)
                if not isinstance(scaler_obj, dict):
                    raise ValueError(f"scaler file {scaler_file.name} did not contain a dict")
                embedded_scaler = _extract_embedded_scaler(
                    scaler_obj,
                    fallback_num_cols=num_cols,
                    fallback_mask_cols=mask_cols,
                    spec=spec,
                    x_mask_missing_is_one=x_mask_missing_is_one,
                )
    else:
        num_cols = [f"num_{i}" for i in range(int(spec["n_num_features"]))]
        mask_cols = num_cols[: int(spec["n_mask_features"])]
        cat_cols = ["cat_idx", "owner_idx", "tod_bucket"]
        polarity = "one_is_present_zero_is_missing"

    schema = {
        "schema_version": 2,
        "x_mask_polarity": polarity,
        "num_fields": [{"name": c, "dtype": "f32", "nullable": c in mask_cols} for c in num_cols],
        "mask_fields": mask_cols,
        "cat_fields": cat_cols,
    }
    schema_hex = feature_schema_hash(schema)

    payload = bytearray()
    sections = []
    for name in _tensor_keys(spec, use_prior):
        arr = np.ascontiguousarray(sd[name].detach().float().cpu().numpy(), dtype="<f4")
        pad = (RTRM_ALIGN - (len(payload) % RTRM_ALIGN)) % RTRM_ALIGN
        payload.extend(b"\x00" * pad)
        off = len(payload)
        raw = arr.tobytes()
        payload.extend(raw)
        sections.append({
            "name": name, "dtype": "f32", "shape": [int(x) for x in arr.shape],
            "byte_offset": off, "byte_len": len(raw),
        })
    payload.extend(b"\x00" * ((RTRM_ALIGN - (len(payload) % RTRM_ALIGN)) % RTRM_ALIGN))
    payload_bytes = bytes(payload)

    manifest = {
        "model_name": str(spec.get("name", pt_path.stem)),
        "feature_schema_hash": schema_hex,
        "x_mask_polarity": polarity,
        "student_nu": student_nu,
        "attribution": attribution,
        "model_card": f"exported from {pt_path.name}",
        "has_cancel_lgbm_ast": False,
        "sections": sections,
        "model_spec": {
            "n_layers": int(spec["n_layers"]), "d_model": int(spec["d_model"]),
            "n_heads": int(spec["n_heads"]), "d_ff": int(spec["d_ff"]),
            "n_num_features": int(spec["n_num_features"]), "n_mask_features": int(spec["n_mask_features"]),
            "n_edge_features": int(spec["n_edge_features"]), "n_rel_types": int(spec["n_rel_types"]),
            "n_plr_freqs": int(spec["n_plr_freqs"]), "n_moln_components": int(spec["n_moln_components"]),
            "factor_dim": int(spec["factor_dim"]), "n_cat_vocab": int(spec["n_cat_vocab"]),
            "n_owner_vocab": int(spec["n_owner_vocab"]), "n_tod_vocab": int(spec["n_tod_vocab"]),
            "n_feeds": int(spec["n_feeds"]), "use_prior": use_prior,
            "prior_in_dim": int(spec["prior_in_dim"]), "sigma_min": float(spec["sigma_min"]),
            "max_factor_norm": float(spec["max_factor_norm"]),
        },
        "feature_schema": schema,
    }
    if embedded_scaler is not None:
        manifest["scaler"] = embedded_scaler
    man_text = json.dumps(manifest, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if "/Users/" in man_text:
        raise ValueError("manifest JSON must not contain local /Users/ paths")
    man_bytes = man_text.encode("utf-8")
    if len(man_bytes) > 1024 * 1024:
        raise ValueError(f"manifest JSON exceeds 1 MiB cap ({len(man_bytes)} bytes)")
    man_bytes += b" " * ((RTRM_ALIGN - (len(man_bytes) % RTRM_ALIGN)) % RTRM_ALIGN)

    p_crc = crc32c(payload_bytes)
    p_sha = hashlib.sha256(payload_bytes).digest()
    header = struct.pack(
        "<8sIfQQII32s56s", RTRM_MAGIC, RTRM_VERSION, student_nu,
        len(man_bytes), len(payload_bytes), p_crc, 0, p_sha, b"\x00" * 56,
    )
    body = header + man_bytes + payload_bytes
    sig = ed25519_sign(load_seed(key_path), body)
    trailer = sig + struct.pack("<I", p_crc) + p_sha
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(body + trailer)
    return {"bytes": len(body) + len(trailer), "student_nu": student_nu, "schema_hash": schema_hex, "sections": len(sections)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export .pt checkpoint to signed .rtrm v2 bundle")
    ap.add_argument("--pt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True, help="Ed25519 32B raw or 64-hex seed file")
    ap.add_argument("--manifest", type=Path, default=None)
    args = ap.parse_args(argv)
    info = export_rtrm_v2(args.pt, args.out, args.key, manifest_json=args.manifest)
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
