"""ARM64 `tl2cgen` LightGBM Booster Compiler & Parity Verifier.

Compiles LightGBM `.txt` models from `iter2`, `models/iter5`, `models/iter6`,
`models_v3/iter5`, `models_v3/iter6`, `models_v4/iter5`, and `models_v4/iter6`
into native Apple Silicon `.dylib` predictors under `data/processed/tl2cgen_cache/`
(or `data/processed/tl2cgen_cache_v4/`), verifying strict numerical parity
(`max |tl2cgen - lightgbm| < 1e-5`) and recording per-model speedup and checksums
in `tl2cgen_manifest.json`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import lightgbm as lgb
import numpy as np

log = logging.getLogger("compile_tl2cgen")

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
MODELS_DIR = PROC_DIR / "models"
MODELS_V3_DIR = PROC_DIR / "models_v3"
MODELS_V4_DIR = PROC_DIR / "models_v4"
MODELS_V5_DIR = PROC_DIR / "models_v5"
MODELS_V6_DIR = PROC_DIR / "models_v6"
MODELS_V7_DIR = PROC_DIR / "models_v7"
DEFAULT_OUT_DIR = PROC_DIR / "tl2cgen_cache"
DEFAULT_V4_OUT_DIR = PROC_DIR / "tl2cgen_cache_v4"
DEFAULT_V5_OUT_DIR = PROC_DIR / "tl2cgen_cache_v5"
DEFAULT_V6_OUT_DIR = PROC_DIR / "tl2cgen_cache_v6"
DEFAULT_V7_OUT_DIR = PROC_DIR / "tl2cgen_cache_v7"
DEFAULT_PARITY_TOL = 1e-5


def _effective_tl2cgen_nthread(n_threads: int) -> int:
    """Clamp requested tl2cgen threads to OMP_NUM_THREADS when set (avoids OpenMP check abort)."""
    nt = max(1, int(n_threads))
    raw_omp = os.environ.get("OMP_NUM_THREADS", "").strip()
    if raw_omp:
        try:
            omp_lim = int(raw_omp)
            if omp_lim > 0:
                nt = min(nt, omp_lim)
        except ValueError:
            pass
    return nt


def _file_sha256_prefix(path: Path, n_chars: int = 16) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()[:n_chars]


def discover_model_targets(
    groups: Sequence[str] | None = None,
    models_dir: Path = MODELS_DIR,
    models_v3_dir: Path = MODELS_V3_DIR,
    models_v4_dir: Path = MODELS_V4_DIR,
    models_v5_dir: Path = MODELS_V5_DIR,
    models_v6_dir: Path = MODELS_V6_DIR,
    models_v7_dir: Path = MODELS_V7_DIR,
) -> list[tuple[str, Path, Path]]:
    """Return `(group_name, model_dir, txt_path)` tuples for target LightGBM boosters."""
    group_dirs: dict[str, Path] = {
        "models_iter2": models_dir / "iter2",
        "models_iter5": models_dir / "iter5",
        "models_iter6": models_dir / "iter6",
        "models_v3_iter5": models_v3_dir / "iter5",
        "models_v3_iter6": models_v3_dir / "iter6",
        "models_v4_iter5": models_v4_dir / "iter5",
        "models_v4_iter6": models_v4_dir / "iter6",
        "models_v5_iter5": models_v5_dir / "iter5",
        "models_v5_iter6": models_v5_dir / "iter6",
        "models_v6_iter5": models_v6_dir / "iter5",
        "models_v6_iter6": models_v6_dir / "iter6",
        "models_v7_iter5": models_v7_dir / "iter5",
        "models_v7_iter6": models_v7_dir / "iter6",
    }
    wanted = set(groups) if groups else set(group_dirs.keys())
    targets: list[tuple[str, Path, Path]] = []
    for gname, gdir in group_dirs.items():
        if gname not in wanted or not gdir.exists():
            continue
        for txt_p in sorted(gdir.glob("*.txt")):
            targets.append((gname, gdir, txt_p))
    return targets


def build_parity_batch(
    model_dir: Path,
    n_feat: int,
    n_rows: int = 2048,
    seed: int = 42,
) -> np.ndarray:
    """Construct a realistic float32 feature batch honoring categorical indices & NaNs."""
    rng = np.random.default_rng(seed)
    X = rng.normal(loc=2.0, scale=8.0, size=(n_rows, n_feat)).astype(np.float32)

    meta_p = model_dir / "model_meta.json"
    fcols: list[str] = []
    cat_cols: set[str] = {"cat_idx", "owner_idx", "tod_bucket"}
    if meta_p.exists():
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            fcols = list(meta.get("feature_cols") or [])
            if len(fcols) > n_feat:
                rv_gated = set(
                    meta.get("rv_gated_cols")
                    or ("wx_temp_c", "ferien_pop_share", "dow_sin", "dow_cos")
                )
                rv_fcols = [c for c in fcols if c not in rv_gated]
                if len(rv_fcols) == n_feat:
                    fcols = rv_fcols
            if meta.get("cat_cols"):
                cat_cols = set(meta["cat_cols"])
        except Exception:
            pass

    for j in range(n_feat):
        cname = fcols[j] if j < len(fcols) else ""
        if cname in cat_cols:
            hi = 5 if cname in ("cat_idx", "tod_bucket") else 25
            X[:, j] = rng.integers(0, hi, size=n_rows).astype(np.float32)
        elif cname in ("h_arr_min", "h_arr_clamped_210"):
            X[:, j] = rng.uniform(5.0, 210.0, size=n_rows).astype(np.float32)
        elif cname == "is_regional":
            X[:, j] = rng.integers(0, 2, size=n_rows).astype(np.float32)

    # Inject realistic missing NaNs in non-categorical columns
    non_cat = [j for j in range(n_feat) if (fcols[j] if j < len(fcols) else "") not in cat_cols]
    if non_cat:
        n_nan = max(1, n_rows // 10)
        for j in non_cat[: min(6, len(non_cat))]:
            idx = rng.integers(0, n_rows, size=n_nan)
            X[idx, j] = np.nan
    return np.ascontiguousarray(X, dtype=np.float32)


def compile_and_verify_booster(
    *,
    txt_path: Path,
    model_dir: Path,
    dylib_out: Path,
    n_threads: int = 8,
    opt_level: str = "-O2",
    parity_tol: float = DEFAULT_PARITY_TOL,
    n_parity_rows: int = 2048,
    parallel_comp: int | None = None,
    compile_timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Compile a single LightGBM `.txt` booster to `.dylib` via treelite+tl2cgen and verify parity."""
    import tl2cgen
    import treelite

    t0 = time.perf_counter()
    size_mb = txt_path.stat().st_size / (1024.0 * 1024.0)
    sha16 = _file_sha256_prefix(txt_path)
    best_iter: int | None = None
    meta_p = model_dir / "model_meta.json"
    if meta_p.exists() and txt_path.name == "delay_lgbm.txt":
        try:
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            bi = meta.get("lgb_best_iteration", meta.get("delay_best_iteration"))
            if bi is not None:
                best_iter = int(bi)
        except Exception:
            pass

    bst = lgb.Booster(model_file=str(txt_path))
    n_feat = int(bst.num_feature())
    n_trees = int(bst.num_trees())
    n_classes = int(bst.num_model_per_iteration())
    if best_iter is not None and best_iter * n_classes < n_trees:
        return {
            "source_path": str(txt_path.resolve()),
            "sha256_16": sha16,
            "size_mb": round(size_mb, 3),
            "status": "skipped",
            "reason": f"best_iteration truncation ({best_iter * n_classes} < {n_trees})",
            "verified": False,
        }

    X = build_parity_batch(model_dir, n_feat=n_feat, n_rows=n_parity_rows)

    src_resolved = str(txt_path.resolve())
    dylib_resolved = str(dylib_out.resolve())
    # LightGBM baseline timing + reference output (use same effective thread count as tl2cgen for fair ratio)
    eff_tl_threads = _effective_tl2cgen_nthread(n_threads)
    if eff_tl_threads < max(1, int(n_threads)):
        log.warning(
            "OMP_NUM_THREADS=%s clamps tl2cgen threads from %d to %d; benchmarking LightGBM and tl2cgen at %d threads.",
            os.environ.get("OMP_NUM_THREADS", ""),
            max(1, int(n_threads)),
            eff_tl_threads,
            eff_tl_threads,
        )
    _ = bst.predict(X[:64], raw_score=True, num_threads=eff_tl_threads, predict_disable_shape_check=True)
    t_lgb0 = time.perf_counter()
    ref = np.asarray(
        bst.predict(X, raw_score=True, num_threads=eff_tl_threads, predict_disable_shape_check=True),
        dtype=np.float64,
    )
    t_lgb_ms = (time.perf_counter() - t_lgb0) * 1000.0

    # Generate C code via treelite -> tl2cgen and compile with clang
    try:
        tl_model = treelite.frontend.load_lightgbm_model(str(txt_path))
    except Exception as exc:
        return {
            "source_path": src_resolved,
            "sha256_16": sha16,
            "size_mb": round(size_mb, 3),
            "status": "skipped",
            "reason": f"treelite load failed (tl2cgen={getattr(tl2cgen, '__version__', '?')}, treelite={getattr(treelite, '__version__', '?')}): {exc}",
            "verified": False,
            "compile_sec": round(time.perf_counter() - t0, 3),
        }
    p_comp = parallel_comp if parallel_comp is not None else (8 if size_mb < 8.0 else (32 if size_mb < 30.0 else 64))
    eff_opt = opt_level if size_mb < 10.0 else "-O1"

    dylib_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_dylib = dylib_out.with_name(f".{dylib_out.name}.tmp.{os.getpid()}")
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tl2cgen.generate_c_code(
                tl_model,
                str(td_p),
                params={"parallel_comp": int(p_comp), "native_lib_name": dylib_out.stem},
                verbose=False,
            )
            c_files = sorted(td_p.glob("*.c"))
            deadline = t0 + compile_timeout_sec

            def _compile_tu(cf: Path) -> str:
                rem = max(5.0, deadline - time.perf_counter())
                of = cf.with_suffix(".o")
                subprocess.run(
                    ["clang", "-c", eff_opt, "-fPIC", "-std=c99", str(cf), "-o", str(of)],
                    check=True,
                    timeout=rem,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                return str(of)

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(n_threads, len(c_files))) as ex:
                obj_files = list(ex.map(_compile_tu, c_files))

            subprocess.run(
                ["clang", "-shared", eff_opt, *obj_files, "-lm", "-o", str(tmp_dylib)],
                check=True,
                timeout=max(10.0, deadline - time.perf_counter()),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        os.replace(tmp_dylib, dylib_out)
    except Exception as exc:
        if tmp_dylib.exists():
            tmp_dylib.unlink(missing_ok=True)
        if dylib_out.exists():
            dylib_out.unlink(missing_ok=True)
        return {
            "source_path": src_resolved,
            "sha256_16": sha16,
            "size_mb": round(size_mb, 3),
            "status": "skipped",
            "reason": f"compile failed: {exc}",
            "verified": False,
            "compile_sec": round(time.perf_counter() - t0, 3),
        }

    # Parity & latency check on compiled .dylib
    try:
        pred = tl2cgen.Predictor(str(dylib_out), nthread=eff_tl_threads)
        dm = tl2cgen.DMatrix(X, dtype="float32")
        _ = pred.predict(tl2cgen.DMatrix(X[:64], dtype="float32"), pred_margin=True)
        t_tl0 = time.perf_counter()
        out = np.asarray(pred.predict(dm, pred_margin=True), dtype=np.float64).reshape(ref.shape)
        t_tl_ms = (time.perf_counter() - t_tl0) * 1000.0
        max_abs_diff = float(np.max(np.abs(ref - out)))
        mean_abs_diff = float(np.mean(np.abs(ref - out)))
        speedup = t_lgb_ms / max(t_tl_ms, 1e-6)
        verified = bool(np.isfinite(max_abs_diff) and max_abs_diff < parity_tol)
        if not verified:
            dylib_out.unlink(missing_ok=True)
            status = "parity_failed"
        else:
            status = "compiled"
        return {
            "source_path": src_resolved,
            "dylib_path": dylib_resolved if verified else None,
            "sha256_16": sha16,
            "size_mb": round(size_mb, 3),
            "n_features": n_feat,
            "n_trees": n_trees,
            "n_classes": n_classes,
            "opt_level": eff_opt,
            "parallel_comp": int(p_comp),
            "lgb_ms": round(t_lgb_ms, 3),
            "tl2cgen_ms": round(t_tl_ms, 3),
            "speedup": round(speedup, 3),
            "n_threads_bench": eff_tl_threads,
            "max_abs_diff": max_abs_diff,
            "mean_abs_diff": mean_abs_diff,
            "verified": verified,
            "status": status,
            "compile_sec": round(time.perf_counter() - t0, 3),
        }
    except Exception as exc:
        dylib_out.unlink(missing_ok=True)
        return {
            "source_path": src_resolved,
            "sha256_16": sha16,
            "size_mb": round(size_mb, 3),
            "status": "skipped",
            "reason": f"verify failed: {exc}",
            "verified": False,
            "compile_sec": round(time.perf_counter() - t0, 3),
        }


def compile_targets(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    groups: Sequence[str] | None = None,
    models_dir: Path = MODELS_DIR,
    models_v3_dir: Path = MODELS_V3_DIR,
    models_v4_dir: Path = MODELS_V4_DIR,
    models_v5_dir: Path = MODELS_V5_DIR,
    models_v6_dir: Path = MODELS_V6_DIR,
    models_v7_dir: Path = MODELS_V7_DIR,
    max_size_mb: float = 12.0,
    n_threads: int = 8,
    opt_level: str = "-O2",
    parity_tol: float = DEFAULT_PARITY_TOL,
    n_parity_rows: int = 2048,
    compile_timeout_sec: float = 120.0,
    force: bool = False,
) -> dict[str, Any]:
    """Compile eligible LightGBM boosters, skip oversized/failing models cleanly, and write manifest."""
    targets = discover_model_targets(
        groups=groups,
        models_dir=models_dir,
        models_v3_dir=models_v3_dir,
        models_v4_dir=models_v4_dir,
        models_v5_dir=models_v5_dir,
        models_v6_dir=models_v6_dir,
        models_v7_dir=models_v7_dir,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "tl2cgen_manifest.json"
    existing_models: dict[str, Any] = {}
    if manifest_path.exists() and not force:
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            existing_models = dict(old.get("models") or {})
        except Exception:
            existing_models = {}

    results: dict[str, Any] = {}
    t_all = time.perf_counter()
    lib_ext = ".dylib" if sys.platform == "darwin" else ".so"
    for gname, mdir, txt_p in targets:
        rel_key = f"{gname}/{txt_p.name}"
        size_mb = txt_p.stat().st_size / (1024.0 * 1024.0)
        sha16 = _file_sha256_prefix(txt_p)
        dylib_p = out_dir / gname / f"{txt_p.stem}{lib_ext}"

        prev = existing_models.get(rel_key)
        if (
            not force
            and isinstance(prev, dict)
            and prev.get("verified") is True
            and prev.get("sha256_16") == sha16
            and prev.get("dylib_path")
            and Path(prev["dylib_path"]).exists()
        ):
            results[rel_key] = prev
            continue

        if max_size_mb > 0.0 and size_mb > max_size_mb:
            log.info("Skipping %s (%.1f MiB > --max-size-mb %.1f MiB; fallback LightGBM C++)", rel_key, size_mb, max_size_mb)
            results[rel_key] = {
                "source_path": str(txt_p.resolve()),
                "sha256_16": sha16,
                "size_mb": round(size_mb, 3),
                "status": "skipped_oversize",
                "reason": f"size {size_mb:.1f} MiB > max_size_mb {max_size_mb:.1f} MiB",
                "verified": False,
            }
            continue

        res = compile_and_verify_booster(
            txt_path=txt_p,
            model_dir=mdir,
            dylib_out=dylib_p,
            n_threads=n_threads,
            opt_level=opt_level,
            parity_tol=parity_tol,
            n_parity_rows=n_parity_rows,
            compile_timeout_sec=compile_timeout_sec,
        )
        results[rel_key] = res
        log.info(
            "[%s] status=%s diff=%.2e speedup=%sx (%.2fs)",
            rel_key,
            res.get("status"),
            res.get("max_abs_diff", float("nan")),
            res.get("speedup", "n/a"),
            res.get("compile_sec", 0.0),
        )

    n_verified = sum(1 for r in results.values() if r.get("verified") is True)
    n_skipped = len(results) - n_verified
    manifest = {
        "version": "tl2cgen_manifest_v1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "platform": os.uname().machine,
        "parity_tol": parity_tol,
        "max_size_mb": max_size_mb,
        "total_targets": len(results),
        "n_verified": n_verified,
        "n_skipped": n_skipped,
        "total_seconds": round(time.perf_counter() - t_all, 3),
        "models": results,
    }
    tmp_m = manifest_path.with_name(f".manifest.tmp.{os.getpid()}")
    tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    os.replace(tmp_m, manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v5", action="store_true", help="Compile models_v5/iter5+iter6 into tl2cgen_cache_v5")
    parser.add_argument("--v6", action="store_true", help="Compile models_v6/iter5+iter6 into tl2cgen_cache_v6")
    parser.add_argument("--v7", action="store_true", help="Compile models_v7/iter5+iter6 into tl2cgen_cache_v7")
    parser.add_argument("--models-v5-dir", type=Path, default=MODELS_V5_DIR)
    parser.add_argument("--models-v6-dir", type=Path, default=MODELS_V6_DIR)
    parser.add_argument("--models-v7-dir", type=Path, default=MODELS_V7_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--groups", nargs="*", default=None, help="Subset of groups to compile")
    parser.add_argument("--max-size-mb", type=float, default=None, help="Skip boosters larger than N MiB (0=no limit)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--opt", type=str, default="O2", choices=["O1", "O2", "O3", "-O1", "-O2", "-O3"])
    parser.add_argument("--tol", type=float, default=DEFAULT_PARITY_TOL)
    parser.add_argument("--parity-rows", type=int, default=2048)
    parser.add_argument("--timeout-sec", type=float, default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    any_ver = bool(args.v5 or args.v6 or args.v7)
    if args.out_dir is not None:
        out_dir = args.out_dir
    elif args.v7:
        out_dir = DEFAULT_V7_OUT_DIR
    elif args.v6:
        out_dir = DEFAULT_V6_OUT_DIR
    elif args.v5:
        out_dir = DEFAULT_V5_OUT_DIR
    else:
        out_dir = DEFAULT_OUT_DIR
    if args.groups is not None:
        groups = args.groups
    elif args.v7:
        groups = ["models_v7_iter5", "models_v7_iter6"]
    elif args.v6:
        groups = ["models_v6_iter5", "models_v6_iter6"]
    elif args.v5:
        groups = ["models_v5_iter5", "models_v5_iter6"]
    else:
        groups = None
    max_size_mb = float(args.max_size_mb) if args.max_size_mb is not None else (0.0 if any_ver else 12.0)
    timeout_sec = float(args.timeout_sec) if args.timeout_sec is not None else (300.0 if any_ver else 120.0)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    manifest = compile_targets(
        out_dir=out_dir,
        groups=groups,
        models_v5_dir=args.models_v5_dir,
        models_v6_dir=args.models_v6_dir,
        models_v7_dir=args.models_v7_dir,
        max_size_mb=max_size_mb,
        n_threads=max(1, args.threads),
        opt_level=args.opt if args.opt.startswith("-") else f"-{args.opt}",
        parity_tol=args.tol,
        n_parity_rows=args.parity_rows,
        compile_timeout_sec=timeout_sec,
        force=args.force,
    )
    print(
        json.dumps(
            {
                "manifest_path": str(out_dir / "tl2cgen_manifest.json"),
                "total_targets": manifest["total_targets"],
                "n_verified": manifest["n_verified"],
                "n_skipped": manifest["n_skipped"],
                "total_seconds": manifest["total_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
