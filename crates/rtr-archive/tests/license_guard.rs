//! Automated CI License Firewall Guard (`DATA_LICENSES.md` enforcement).
//!
//! Verifies at `cargo test` time:
//! 1. Every data file under `fixtures/replay/` is listed in `LICENSE_MANIFEST.json`
//!    with matching SHA-256, `OpenLicense` in `{Cc0, CcBy4, Odbl1, CcBySa4}`, and
//!    valid Zstandard decompression.
//! 2. Zero files anywhere under `fixtures/` contain live DB OpenBoards endpoints,
//!    API credentials, or non-`synthetic-*` OpenBoards `journeyId` identifiers.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use rtr_archive::{ArchiveWriter, BronzeFrameRequest, ZstdNdjsonCodec};
use rtr_core::{OpenLicense, OpenPayload, sha256_hex};
use serde_json::Value;

fn fixtures_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../fixtures")
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if !dir.is_dir() {
        return;
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            collect_files(&path, out);
        } else if path.is_file() {
            out.push(path);
        }
    }
}

#[test]
fn test_replay_manifest_sha256_licenses_and_zstd_integrity() {
    let replay_dir = fixtures_root().join("replay");
    let manifest_path = replay_dir.join("LICENSE_MANIFEST.json");
    let notice_path = replay_dir.join("NOTICE.md");
    assert!(
        manifest_path.is_file(),
        "missing fixtures/replay/LICENSE_MANIFEST.json"
    );
    assert!(notice_path.is_file(), "missing fixtures/replay/NOTICE.md");

    let doc: Value =
        serde_json::from_str(&std::fs::read_to_string(&manifest_path).unwrap()).unwrap();
    assert_eq!(doc["version"].as_u64(), Some(1));
    let entries = doc["entries"].as_array().unwrap();
    assert!(
        entries.len() >= 6,
        "expected >= 6 replay slices, got {}",
        entries.len()
    );

    let mut manifest_files: BTreeSet<String> = BTreeSet::new();
    let mut total_bytes = 0usize;

    for entry in entries {
        let rel = entry["file"].as_str().unwrap();
        let license_tag = entry["license_tag"].as_str().unwrap();
        let expected_sha = entry["sha256"].as_str().unwrap();
        let open_license = OpenLicense::from_tag(license_tag).unwrap_or_else(|_| {
            panic!("replay entry {rel} has disallowed or non-open license_tag {license_tag:?}")
        });
        assert!(matches!(
            open_license,
            OpenLicense::Cc0 | OpenLicense::CcBy4 | OpenLicense::Odbl1 | OpenLicense::CcBySa4
        ));
        assert!(
            rel.starts_with(&format!("{license_tag}/")),
            "replay entry {rel} must live inside its matching license subdirectory {license_tag}/"
        );

        let full = replay_dir.join(rel);
        assert!(full.is_file(), "manifest entry missing on disk: {rel}");
        let bytes = std::fs::read(&full).unwrap();
        total_bytes += bytes.len();
        assert_eq!(
            sha256_hex(&bytes),
            expected_sha,
            "SHA-256 mismatch for replay slice {rel}"
        );

        // Verify valid Zstandard decompression & non-empty payload
        let decoded = zstd::stream::decode_all(bytes.as_slice())
            .unwrap_or_else(|e| panic!("zstd decode failed for {rel}: {e}"));
        assert!(!decoded.is_empty(), "empty decompressed payload for {rel}");
        if rel.ends_with(".xml.zst") {
            let text = std::str::from_utf8(&decoded).expect("SIRI slice must be valid UTF-8");
            assert!(
                text.contains("EstimatedVehicleJourney"),
                "SIRI slice {rel} missing EVJ"
            );
        }
        assert!(
            manifest_files.insert(rel.to_string()),
            "duplicate manifest entry {rel}"
        );
    }

    // Total replay pack MUST stay compact (< 2 MB compressed)
    assert!(
        total_bytes < 2 * 1024 * 1024,
        "fixtures/replay/ exceeded 2 MB budget: {total_bytes} bytes"
    );

    // Every data file on disk under fixtures/replay/ must be declared in LICENSE_MANIFEST.json
    let mut disk_files = Vec::new();
    collect_files(&replay_dir, &mut disk_files);
    for path in disk_files {
        let rel = path
            .strip_prefix(&replay_dir)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        if rel == "LICENSE_MANIFEST.json" || rel == "NOTICE.md" {
            continue;
        }
        assert!(
            manifest_files.contains(&rel),
            "untracked file under fixtures/replay/ not in LICENSE_MANIFEST.json: {rel}"
        );
    }
}

#[test]
fn test_zero_commercial_openboards_leakage_under_fixtures() {
    let root = fixtures_root();
    let mut files = Vec::new();
    collect_files(&root, &mut files);
    assert!(!files.is_empty());

    let forbidden_literals = [
        "apis.deutschebahn.com",
        "db-api-key",
        "db-client-id",
        "open-boards/v1",
    ];

    for path in files {
        let rel = path
            .strip_prefix(&root)
            .unwrap()
            .to_str()
            .unwrap()
            .replace('\\', "/");
        let raw = std::fs::read(&path).unwrap();
        let bytes = if rel.ends_with(".zst") {
            zstd::stream::decode_all(raw.as_slice()).unwrap()
        } else {
            raw
        };
        let lower = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
        for tok in forbidden_literals {
            assert!(
                !lower.contains(tok),
                "forbidden DB OpenBoards token {tok:?} found in fixtures/{rel}"
            );
        }
        if rel.starts_with("replay/") {
            for tok in ["commercial_gated", "openboards"] {
                if rel != "replay/NOTICE.md" {
                    assert!(
                        !lower.contains(tok),
                        "forbidden commercial marker {tok:?} found in fixtures/{rel}"
                    );
                }
            }
        }
        if rel.contains("openboards_cassettes/") && rel.ends_with(".json") {
            let doc: Value = serde_json::from_slice(&bytes).unwrap();
            for list_key in ["departures", "arrivals"] {
                if let Some(arr) = doc.get(list_key).and_then(Value::as_array) {
                    for entry in arr {
                        if let Some(jid) = entry.get("journeyId").and_then(Value::as_str) {
                            assert!(
                                jid.starts_with("synthetic-"),
                                "non-synthetic journeyId {jid:?} in fixtures/{rel}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_bronze_archiver_accepts_open_replay_frames_and_keeps_commercial_lane_empty() {
    let tmp = tempfile::TempDir::new().unwrap();
    let writer = ArchiveWriter::new(tmp.path(), ZstdNdjsonCodec::default());
    let replay_dir = fixtures_root().join("replay");

    let siri_zst =
        std::fs::read(replay_dir.join("cc_by_4/siri_hasaname/midnight_rollover.xml.zst")).unwrap();
    let siri_xml = zstd::stream::decode_all(siri_zst.as_slice()).unwrap();
    let siri_payload = OpenPayload::new(OpenLicense::CcBy4, siri_xml.as_slice());
    let siri_req = BronzeFrameRequest {
        feed_id: "siri_hasaname",
        fmt: "xml",
        cadence: "siri_60s",
        captured_ts_sec: 1_766_707_368,
        etag: Some("\"siri-v1\""),
        last_modified: None,
        header_ts_sec: Some(1_766_707_368),
    };
    let siri_res = writer
        .write_bronze_open_with_meta(&siri_payload, &siri_req)
        .unwrap();
    assert!(siri_res.path.is_file());
    assert!(siri_res.path.to_string_lossy().contains("license=cc_by_4"));

    let gtfs_zst =
        std::fs::read(replay_dir.join("cc_by_sa_4/gtfs_de_rt/midnight_rollover.pb.zst")).unwrap();
    let gtfs_pb = zstd::stream::decode_all(gtfs_zst.as_slice()).unwrap();
    let gtfs_payload = OpenPayload::new(OpenLicense::CcBySa4, gtfs_pb.as_slice());
    let gtfs_req = BronzeFrameRequest {
        feed_id: "gtfs_de_rt",
        fmt: "pb",
        cadence: "gtfsrt_60s",
        captured_ts_sec: 1_766_707_365,
        etag: Some("\"gtfsrt-v1\""),
        last_modified: None,
        header_ts_sec: Some(1_766_707_365),
    };
    let gtfs_res = writer
        .write_bronze_open_with_meta(&gtfs_payload, &gtfs_req)
        .unwrap();
    assert!(gtfs_res.path.is_file());
    assert!(
        gtfs_res
            .path
            .to_string_lossy()
            .contains("license=cc_by_sa_4")
    );

    // Commercial-gated lane MUST receive 0 bytes when only open feeds are observed.
    assert!(
        !tmp.path().join("bronze/license=commercial_gated").exists(),
        "commercial_gated bronze directory must remain absent for open feeds"
    );
}
