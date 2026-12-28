"""Unit tests for `scripts/check_health.py`."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import check_health as mod  # noqa: E402


def _healthy_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "ready": True,
        "degraded": False,
        "degraded_reason": "none",
        "degraded_flags": [],
        "inference_failed": False,
        "forecast": {
            "availability": {"status": "available"},
            "age_sec": 30,
        },
        "rt": {"matched_trips": 500},
    }
    payload.update(overrides)
    return payload


class CheckHealthTests(unittest.TestCase):
    def _run(self, payload: dict[str, object], argv: list[str], status: int = 200) -> tuple[int, str, str]:
        out = io.StringIO()
        err = io.StringIO()
        with (
            patch.object(mod, "_fetch_json", return_value=(status, payload)),
            redirect_stdout(out),
            redirect_stderr(err),
        ):
            rc = mod.main(argv)
        return rc, out.getvalue(), err.getvalue()

    def test_default_behavior_and_output_preserved(self) -> None:
        rc, out, err = self._run(_healthy_payload(degraded_flags=["rt_siri_degraded"]), [])
        self.assertEqual(rc, 0)
        self.assertEqual(err, "")
        self.assertIn("OK: http=200 ready=True degraded=False", out)
        self.assertNotIn("degraded_flags=", out)
        self.assertNotIn("ack_buckets=", out)

    def test_fail_degraded_flags(self) -> None:
        rc, _out, err = self._run(
            _healthy_payload(degraded_flags=["rt_siri_degraded", "other_flag"]),
            ["--fail-degraded-flags", "rt_primary_fallback_active, rt_siri_degraded"],
        )
        self.assertEqual(rc, 1)
        self.assertIn("FAIL: degraded_flags=rt_siri_degraded", err)

        rc_ok, out_ok, err_ok = self._run(
            _healthy_payload(degraded_flags=["unrelated_flag"]),
            ["--fail-degraded-flags", "rt_primary_fallback_active,rt_siri_degraded"],
        )
        self.assertEqual(rc_ok, 0)
        self.assertEqual(err_ok, "")
        self.assertIn("degraded_flags=unrelated_flag", out_ok)

        rc_missing, _out_m, err_m = self._run(
            {k: v for k, v in _healthy_payload().items() if k != "degraded_flags"},
            ["--fail-degraded-flags", "rt_siri_degraded"],
        )
        self.assertEqual(rc_missing, 1)
        self.assertIn("degraded_flags=None", err_m)

    def test_check_ack_file_fresh_passes(self) -> None:
        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            ack = Path(td) / ".upload_ack.json"
            ack.write_text(
                json.dumps(
                    {
                        "cc_by_4/siri_hasaname": int(now - 120),
                        "cc_by_sa_4/gtfs_de_rt": int(now - 300),
                    }
                ),
                encoding="utf-8",
            )
            rc, out, err = self._run(
                _healthy_payload(),
                ["--check-ack-file", str(ack), "--max-ack-age-sec", "1800"],
            )
            self.assertEqual(rc, 0)
            self.assertEqual(err, "")
            self.assertIn("ack_buckets=2", out)
            self.assertIn("ack_max_age=", out)

    def test_check_ack_file_missing_corrupt_empty_and_stale(self) -> None:
        now = time.time()
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "missing.json"
            rc_m, _out, err_m = self._run(_healthy_payload(), ["--check-ack-file", str(missing)])
            self.assertEqual(rc_m, 1)
            self.assertIn("ack_file_missing=", err_m)

            corrupt = Path(td) / "corrupt.json"
            corrupt.write_text("{broken", encoding="utf-8")
            rc_c, _out, err_c = self._run(_healthy_payload(), ["--check-ack-file", str(corrupt)])
            self.assertEqual(rc_c, 1)
            self.assertIn("ack_file_corrupt=", err_c)

            empty = Path(td) / "empty.json"
            empty.write_text("{}", encoding="utf-8")
            rc_e, _out, err_e = self._run(_healthy_payload(), ["--check-ack-file", str(empty)])
            self.assertEqual(rc_e, 1)
            self.assertIn("ack_file_empty=", err_e)

            non_obj = Path(td) / "list.json"
            non_obj.write_text("[]", encoding="utf-8")
            rc_n, _out, err_n = self._run(_healthy_payload(), ["--check-ack-file", str(non_obj)])
            self.assertEqual(rc_n, 1)
            self.assertIn("ack_file_invalid=", err_n)

            stale = Path(td) / "stale.json"
            stale.write_text(
                json.dumps(
                    {
                        "cc_by_4/siri_hasaname": int(now - 60),
                        "cc_by_sa_4/gtfs_de_rt": int(now - 2400),
                    }
                ),
                encoding="utf-8",
            )
            rc_s, _out, err_s = self._run(
                _healthy_payload(),
                ["--check-ack-file", str(stale), "--max-ack-age-sec", "1800"],
            )
            self.assertEqual(rc_s, 1)
            self.assertIn("ack_stale[cc_by_sa_4/gtfs_de_rt]=", err_s)

            bad_ts = Path(td) / "bad_ts.json"
            bad_ts.write_text(json.dumps({"cc_by_4/siri": True}), encoding="utf-8")
            rc_b, _out, err_b = self._run(_healthy_payload(), ["--check-ack-file", str(bad_ts)])
            self.assertEqual(rc_b, 1)
            self.assertIn("ack_invalid_ts[cc_by_4/siri]=True", err_b)

    def test_check_ack_file_negative_max_age(self) -> None:
        issues, summary = mod._check_ack_file(Path("/nonexistent"), -1)
        self.assertIsNone(summary)
        self.assertEqual(issues, ["max_ack_age_sec=-1 (must be >= 0)"])


if __name__ == "__main__":
    unittest.main()
