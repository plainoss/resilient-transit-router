"""Pytest-free self-check for `pipeline/rtrm_v2/export_rtrm_v2.py`."""

from __future__ import annotations

import hashlib
import json
import secrets
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pipeline.rtrm_v2.export_rtrm_v2 import (
    RTRM_ALIGN,
    RTRM_MAGIC,
    RTRM_VERSION,
    crc32c,
    ed25519_pubkey,
    export_rtrm_v2,
    feature_schema_hash,
)


def main() -> int:
    import torch

    from pipeline.phase2.train_rtrm_bakeoff import ModelSpec, RTRMModel

    # 1. RFC 3720 CRC32C check
    assert crc32c(b"123456789") == 0xE3069283, f"bad crc32c: {crc32c(b'123456789'):#x}"

    # 2. Ephemeral Ed25519 key + tiny model export
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        seed = secrets.token_bytes(32)
        key_path = tmp / "ephemeral.seed"
        key_path.write_text(seed.hex(), encoding="utf-8")
        pub = ed25519_pubkey(seed)
        assert len(pub) == 32

        torch.manual_seed(7)
        spec = ModelSpec(
            name="self_check",
            n_layers=1,
            d_model=16,
            n_heads=4,
            d_ff=32,
            n_num_features=4,
            n_mask_features=2,
            n_edge_features=6,
            n_rel_types=4,
            n_plr_freqs=2,
            n_moln_components=4,
            factor_dim=16,
            max_factor_norm=0.98,
            n_cat_vocab=8,
            n_owner_vocab=8,
            n_tod_vocab=4,
            n_feeds=2,
            softcap=15.0,
            sigma_min=0.02,
            prior_in_dim=4,
        )
        model = RTRMModel(spec, agg_mode="scatter_max", use_prior=True)
        pt_path = tmp / "m.pt"
        torch.save({"state_dict": model.state_dict(), "spec": spec.__dict__, "use_prior": True}, pt_path)

        out_path = tmp / "m.rtrm"
        info = export_rtrm_v2(pt_path, out_path, key_path)
        raw = out_path.read_bytes()

        magic, ver, nu, m_len, p_len, p_crc, flags, p_sha, reserved = struct.unpack_from("<8sIfQQII32s56s", raw, 0)
        assert magic == RTRM_MAGIC
        assert ver == RTRM_VERSION
        assert flags == 0
        assert reserved == b"\x00" * 56
        assert nu >= 3.0
        assert m_len % RTRM_ALIGN == 0
        assert len(raw) == 128 + m_len + p_len + 100

        man_bytes = raw[128 : 128 + m_len]
        payload = raw[128 + m_len : 128 + m_len + p_len]
        trailer = raw[128 + m_len + p_len :]
        assert crc32c(payload) == p_crc
        assert hashlib.sha256(payload).digest() == p_sha
        t_crc = struct.unpack_from("<I", trailer, 64)[0]
        assert t_crc == p_crc
        assert trailer[68:100] == p_sha

        man = json.loads(man_bytes.rstrip(b" ").decode("utf-8"))
        assert man["feature_schema_hash"] == feature_schema_hash(man["feature_schema"])
        assert man["feature_schema_hash"] == info["schema_hash"]
        for sec in man["sections"]:
            assert sec["byte_offset"] % RTRM_ALIGN == 0
            assert sec["byte_offset"] + sec["byte_len"] <= p_len

    print(f"export_rtrm_v2 self-check PASS (sections={info['sections']}, nu={info['student_nu']:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
