"""Unit tests for Option A Bronze -> R2 uploader (`scripts/sync_bronze_r2.py`)."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import fcntl
import io
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sync_bronze_r2 as mod


class SyncBronzeR2Tests(unittest.TestCase):
    def _tmp(self) -> Path:
        import tempfile

        return Path(tempfile.mkdtemp(prefix="rtr_sync_test_"))

    def test_scan_filters_disallowed_and_tracks_per_bucket_watermarks(self) -> None:
        root = self._tmp()
        try:
            siri = root / "bronze/license=cc_by_4/feed=siri_hasaname/dt=2026-12-24/hr=10"
            gtfs = root / "bronze/license=cc_by_sa_4/feed=gtfs_de_rt/dt=2026-12-24/hr=10"
            gated = root / "bronze/license=commercial_gated/feed=openboards_v1/dt=2026-12-24/hr=10"
            for d in (siri, gtfs, gated):
                d.mkdir(parents=True)

            (siri / "raw_5min_1798106400_aabbccddeeff.xml.zst").write_bytes(b"s1")
            (siri / "raw_5min_1798106400_aabbccddeeff.xml.zst.meta.json").write_text("{}")
            (siri / "raw_5min_1798106700_aabbccddeef1.xml.zst").write_bytes(b"s2")
            (siri / "raw_5min_1798106700_aabbccddeef1.xml.zst.meta.json").write_text("{}")
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst").write_bytes(b"g1")
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst.meta.json").write_text("{}")
            (gtfs / "ignored.pb.zst.tmp").write_bytes(b"tmp")
            (gtfs / "ignored.rtrp.zlib").write_bytes(b"bad")
            (gated / "raw_5min_1798106800_deadbeef0000.json.zst").write_bytes(b"secret")
            (root / "bronze/.upload_ack.json").write_text("{}")

            rels, watermarks, total = mod.scan_bronze_snapshot(root / "bronze")
            self.assertEqual(len(rels), 6)
            self.assertFalse(any("commercial_gated" in r for r in rels))
            self.assertFalse(any(".tmp" in r or ".rtrp" in r or "upload_ack" in r for r in rels))
            self.assertEqual(
                watermarks,
                {
                    "cc_by_4/siri_hasaname": 1798106700,
                    "cc_by_sa_4/gtfs_de_rt": 1798106500,
                },
            )
            self.assertEqual(total, 12)
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_update_upload_ack_is_monotonic(self) -> None:
        root = self._tmp()
        try:
            bronze = root / "bronze"
            bronze.mkdir(parents=True)
            m1 = mod.update_upload_ack(bronze, {"cc_by_4/siri_hasaname": 200, "cc_by_sa_4/gtfs_de_rt": 300})
            self.assertEqual(m1["cc_by_4/siri_hasaname"], 200)
            m2 = mod.update_upload_ack(bronze, {"cc_by_4/siri_hasaname": 150, "cc_by_sa_4/gtfs_de_rt": 450})
            self.assertEqual(m2["cc_by_4/siri_hasaname"], 200)
            self.assertEqual(m2["cc_by_sa_4/gtfs_de_rt"], 450)
            saved = json.loads((bronze / ".upload_ack.json").read_text())
            self.assertEqual(saved, m2)
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_sync_once_advances_ack_only_on_success(self) -> None:
        root = self._tmp()
        try:
            gtfs = root / "bronze/license=cc_by_sa_4/feed=gtfs_de_rt/dt=2026-12-24/hr=10"
            gtfs.mkdir(parents=True)
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst").write_bytes(b"g1")
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst.meta.json").write_text("{}")

            with patch.object(mod.subprocess, "run", side_effect=subprocess.CalledProcessError(1, "rclone")):
                with self.assertRaises(subprocess.CalledProcessError):
                    mod.sync_once(archive_dir=root, remote="r2", bucket="bkt")
            self.assertFalse((root / "bronze/.upload_ack.json").exists())

            with patch.object(mod.subprocess, "run") as mock_run:
                res = mod.sync_once(archive_dir=root, remote="r2", bucket="bkt")
                self.assertTrue(res["uploaded"])
                cmd = mock_run.call_args[0][0]
                self.assertIn("--files-from-raw", cmd)
            ack = json.loads((root / "bronze/.upload_ack.json").read_text())
            self.assertEqual(ack, {"cc_by_sa_4/gtfs_de_rt": 1798106500})
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_scan_holds_watermark_when_fresh_new_format_sidecar_missing(self) -> None:
        root = self._tmp()
        try:
            gtfs = root / "bronze/license=cc_by_sa_4/feed=gtfs_de_rt/dt=2026-12-24/hr=10"
            gtfs.mkdir(parents=True)
            # Fresh new-format frame without `.meta.json` must NOT advance watermark yet.
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst").write_bytes(b"g1")
            # Lock file must never appear in snapshot.
            (root / "bronze" / mod.SYNC_LOCK_FILENAME).write_text("")
            rels, watermarks, _total = mod.scan_bronze_snapshot(root / "bronze")
            self.assertEqual(len(rels), 1)
            self.assertNotIn("cc_by_sa_4/gtfs_de_rt", watermarks)
            # Once sidecar appears, watermark advances cleanly.
            (gtfs / "raw_5min_1798106500_112233445566.pb.zst.meta.json").write_text("{}")
            rels2, watermarks2, _total2 = mod.scan_bronze_snapshot(root / "bronze")
            self.assertEqual(len(rels2), 2)
            self.assertEqual(watermarks2, {"cc_by_sa_4/gtfs_de_rt": 1798106500})
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_scan_holds_watermark_when_older_frame_missing_sidecar(self) -> None:
        root = self._tmp()
        try:
            gtfs = root / "bronze/license=cc_by_sa_4/feed=gtfs_de_rt/dt=2026-12-24/hr=10"
            gtfs.mkdir(parents=True)
            # Older frame t=200 missing sidecar; newer frame t=300 complete.
            (gtfs / "raw_5min_1798106200_111111111111.pb.zst").write_bytes(b"g1")
            (gtfs / "raw_5min_1798106300_222222222222.pb.zst").write_bytes(b"g2")
            (gtfs / "raw_5min_1798106300_222222222222.pb.zst.meta.json").write_text("{}")
            _rels, watermarks, _total = mod.scan_bronze_snapshot(root / "bronze")
            self.assertLess(watermarks["cc_by_sa_4/gtfs_de_rt"], 1798106200)
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_update_upload_ack_refuses_corrupt_json_overwrite(self) -> None:
        root = self._tmp()
        try:
            bronze = root / "bronze"
            bronze.mkdir(parents=True)
            ack = bronze / mod.UPLOAD_ACK_FILENAME
            ack.write_text("{corrupt")
            with self.assertRaises(RuntimeError):
                mod.update_upload_ack(bronze, {"cc_by_4/siri_hasaname": 1798106500})
            self.assertEqual(ack.read_text(), "{corrupt")
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_static_archive_license_isolation(self) -> None:
        self.assertEqual(mod.STATIC_ARCHIVE_SPECS["fv_free.zip"][0], "cc_by_4")
        self.assertEqual(mod.STATIC_ARCHIVE_SPECS["rv_free.zip"][0], "cc_by_4")
        self.assertEqual(mod.STATIC_ARCHIVE_SPECS["delfi_static.zip"][0], "cc_by_4")
        self.assertEqual(mod.STATIC_ARCHIVE_SPECS["stations.csv"][0], "odbl_1")

    def test_sync_once_skips_when_lock_held(self) -> None:
        root = self._tmp()
        try:
            bronze = root / "bronze"
            bronze.mkdir(parents=True)
            lock_path = bronze / mod.SYNC_LOCK_FILENAME
            with lock_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with patch.object(mod.subprocess, "run") as mock_run:
                        res = mod.sync_once(archive_dir=root, remote="r2", bucket="bkt")
                        self.assertEqual(res["status"], "skipped_locked")
                        self.assertFalse(res["uploaded"])
                        self.assertEqual(res["files_in_snapshot"], 0)
                        mock_run.assert_not_called()

                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = mod.main(
                            [
                                "--archive-dir",
                                str(root),
                                "--remote",
                                "r2",
                                "--bucket",
                                "bkt",
                                "--once",
                            ]
                        )
                    self.assertEqual(rc, 0)
                    payload = json.loads(out.getvalue().strip())
                    self.assertEqual(payload["status"], "skipped_locked")
                    self.assertFalse(payload["uploaded"])
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_sync_once_lock_covers_static_sync(self) -> None:
        root = self._tmp()
        static_dir = root / "static"
        try:
            (root / "bronze").mkdir(parents=True)
            static_dir.mkdir(parents=True)
            lock_path = root / "bronze" / mod.SYNC_LOCK_FILENAME
            with lock_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with patch.object(mod, "sync_static_dir_to_r2") as mock_static:
                        res = mod.sync_once(
                            archive_dir=root,
                            remote="r2",
                            bucket="bkt",
                            static_dir=static_dir,
                        )
                        self.assertEqual(res["status"], "skipped_locked")
                        mock_static.assert_not_called()
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_strict_static_exits_nonzero_in_once_mode_only_when_enabled(self) -> None:
        root = self._tmp()
        static_dir = root / "static"
        try:
            (root / "bronze").mkdir(parents=True)
            static_dir.mkdir(parents=True)
            for status in ("error", "skipped_missing_tool"):
                fake_static = [{"file": "fv_free.zip", "status": status}]
                with patch.object(mod, "sync_static_dir_to_r2", return_value=fake_static):
                    # Backwards compat: without --strict-static, exits 0.
                    out_default = io.StringIO()
                    with redirect_stdout(out_default):
                        rc_default = mod.main(
                            [
                                "--archive-dir",
                                str(root),
                                "--remote",
                                "r2",
                                "--bucket",
                                "bkt",
                                "--sync-static-dir",
                                str(static_dir),
                                "--once",
                            ]
                        )
                    self.assertEqual(rc_default, 0)
                    p_default = json.loads(out_default.getvalue().strip())
                    self.assertTrue(p_default["static_error"])
                    self.assertEqual(p_default["static_error_count"], 1)

                    # With --strict-static, exits 1 and logs clearly to stderr.
                    out_strict = io.StringIO()
                    err_strict = io.StringIO()
                    with redirect_stdout(out_strict), redirect_stderr(err_strict):
                        rc_strict = mod.main(
                            [
                                "--archive-dir",
                                str(root),
                                "--remote",
                                "r2",
                                "--bucket",
                                "bkt",
                                "--sync-static-dir",
                                str(static_dir),
                                "--strict-static",
                                "--once",
                            ]
                        )
                    self.assertEqual(rc_strict, 1)
                    p_strict = json.loads(out_strict.getvalue().strip())
                    self.assertTrue(p_strict["static_error"])
                    self.assertIn("static archive failed", err_strict.getvalue())

            # Healthy static statuses pass even with --strict-static.
            healthy_static = [
                {"file": "fv_free.zip", "status": "uploaded"},
                {"file": "rv_free.zip", "status": "already_archived"},
            ]
            with patch.object(mod, "sync_static_dir_to_r2", return_value=healthy_static):
                out_ok = io.StringIO()
                with redirect_stdout(out_ok):
                    rc_ok = mod.main(
                        [
                            "--archive-dir",
                            str(root),
                            "--remote",
                            "r2",
                            "--bucket",
                            "bkt",
                            "--sync-static-dir",
                            str(static_dir),
                            "--strict-static",
                            "--once",
                        ]
                    )
                self.assertEqual(rc_ok, 0)
                self.assertNotIn("static_error", json.loads(out_ok.getvalue().strip()))
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)

    def test_loop_mode_logs_static_error_without_crashing_and_skips_locked(self) -> None:
        root = self._tmp()
        static_dir = root / "static"
        try:
            (root / "bronze").mkdir(parents=True)
            static_dir.mkdir(parents=True)
            fake_static = [{"file": "fv_free.zip", "status": "error", "error": "boom"}]
            out = io.StringIO()
            err = io.StringIO()
            with (
                patch.object(mod, "sync_static_dir_to_r2", return_value=fake_static),
                patch.object(mod.time, "sleep", side_effect=KeyboardInterrupt),
                redirect_stdout(out),
                redirect_stderr(err),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    mod.main(
                        [
                            "--archive-dir",
                            str(root),
                            "--remote",
                            "r2",
                            "--bucket",
                            "bkt",
                            "--sync-static-dir",
                            str(static_dir),
                            "--strict-static",
                            "--loop",
                        ]
                    )
            payload = json.loads(out.getvalue().strip())
            self.assertTrue(payload["static_error"])
            self.assertIn("static archive failed", err.getvalue())

            # Loop mode also skips cleanly when locked without calling sleep crash or rclone.
            lock_path = root / "bronze" / mod.SYNC_LOCK_FILENAME
            out_locked = io.StringIO()
            with lock_path.open("a+", encoding="utf-8") as fh:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with (
                        patch.object(mod.time, "sleep", side_effect=KeyboardInterrupt),
                        redirect_stdout(out_locked),
                    ):
                        with self.assertRaises(KeyboardInterrupt):
                            mod.main(
                                [
                                    "--archive-dir",
                                    str(root),
                                    "--remote",
                                    "r2",
                                    "--bucket",
                                    "bkt",
                                    "--loop",
                                ]
                            )
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            locked_payload = json.loads(out_locked.getvalue().strip())
            self.assertEqual(locked_payload["status"], "skipped_locked")
        finally:
            import shutil

            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
