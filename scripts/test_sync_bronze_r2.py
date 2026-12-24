"""Unit tests for Option A Bronze -> R2 uploader (`scripts/sync_bronze_r2.py`)."""

from __future__ import annotations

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


if __name__ == "__main__":
    unittest.main()
