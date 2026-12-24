//! Display-only train label, platform label, and station name normalization helpers.

use rtr_timetable::{RtOverlay, StopIdx, Timetable, TripIdx};

/// Canonical key for comparing/deduplicating train labels across feeds
/// (e.g. `"IC87"` from `rv_free` and `"IC 87"` from `fv_free` both yield `"IC87"`).
pub(super) fn canonical_route_short_key(label: &str) -> String {
    label
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(char::to_uppercase)
        .collect()
}

/// Collapses exact repeated leading category tokens (e.g. `"IC IC"` -> `"IC"`,
/// `"EC EC"` -> `"EC"`, `"ICE ICE 11"` -> `"ICE 11"`) without stripping
/// legitimate multi-word names like `"S Shuttle"` or `"RE Regio"`.
pub(super) fn dedup_exact_doubled_prefix(label: &str) -> String {
    if let Some((first, rest)) = label.split_once(' ') {
        let rest_t = rest.trim_start();
        let first_up = first.to_ascii_uppercase();
        let second = rest_t
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if !first_up.is_empty() && second == first_up {
            return rest_t.to_string();
        }
    }
    label.to_string()
}

/// Deduplicates doubled leading category tokens emitted by cross-border GTFS
/// feeds (e.g. `"IC IC"` -> `"IC"`, `"EC ECM"` -> `"ECM"`, `"ICE ICE 11"` -> `"ICE 11"`).
pub(super) fn dedup_doubled_prefix(label: &str) -> String {
    if let Some((first, rest)) = label.split_once(' ') {
        let rest_t = rest.trim_start();
        let first_up = first.to_ascii_uppercase();
        let second = rest_t
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if !first_up.is_empty()
            && (second == first_up
                || (second.starts_with(&first_up)
                    && second
                        .as_bytes()
                        .get(first_up.len())
                        .is_some_and(u8::is_ascii_alphanumeric)))
        {
            return rest_t.to_string();
        }
    }
    label.to_string()
}

pub(super) fn format_train_label(raw_short: &str, train_cat: &str) -> String {
    let formatted = rtr_routing::format_display_train_label(raw_short, train_cat);
    dedup_doubled_prefix(&formatted)
}

pub(super) fn resolve_route_short(
    is_long_distance: bool,
    line_short: &str,
    trip_short: &str,
    train_cat: &str,
) -> String {
    let raw = if !is_long_distance && !line_short.is_empty() {
        line_short
    } else if !trip_short.is_empty() {
        trip_short
    } else {
        line_short
    };
    format_train_label(raw, train_cat)
}

/// Shared train-label resolver used consistently across `/api/trip`, itinerary
/// legs, transfer fallbacks, and origin-cancel backups.
///
/// Prefers the live numeric `train_number_override` from `overlay` on
/// long-distance Fernverkehr trips (so `gtfs.de` `fv_free` `"ICE 11"` displays
/// as `"ICE 593"`), while keeping regional lines (`RE`, `RB`, `S`, `MEX`) untouched.
pub(super) fn effective_train_label(
    tt: &Timetable,
    overlay: Option<&RtOverlay>,
    trip_idx: TripIdx,
    line_short: &str,
    service_class: &str,
    is_long_distance: bool,
) -> String {
    let static_trip_short = tt
        .trip(trip_idx)
        .map(|t| t.short_name.as_str())
        .unwrap_or("");
    let live_override = if is_long_distance {
        overlay
            .and_then(|ov| ov.trip_rt(trip_idx))
            .and_then(|tr| tr.train_number_override.as_deref())
            .filter(|s| !s.is_empty())
    } else {
        None
    };
    let eff_trip_short = live_override.unwrap_or(static_trip_short);
    resolve_route_short(is_long_distance, line_short, eff_trip_short, service_class)
}

pub(super) fn clean_platform_label(raw: Option<&str>) -> Option<String> {
    let s = raw?.trim();
    if s.is_empty() {
        return None;
    }
    // DELFI occasionally emits raw IFOPT identifiers (e.g. "de:07334:35001:4:2")
    // in platform_code; suppress them so the UI never displays "Gl. de:...".
    if s.len() >= 3
        && s.get(0..3).is_some_and(|p| p.eq_ignore_ascii_case("de:"))
        && s.matches(':').count() >= 2
    {
        return None;
    }
    Some(s.to_string())
}

/// True for short platform/bus-bay codes such as `"a1"`, `"b2"`, `"c10"`
/// (1 ASCII letter followed by 1..=2 ASCII digits).
fn is_short_bay_token(tok: &str) -> bool {
    let bytes = tok.as_bytes();
    matches!(bytes.len(), 2 | 3)
        && bytes.first().is_some_and(u8::is_ascii_alphabetic)
        && bytes
            .get(1..)
            .is_some_and(|rest| !rest.is_empty() && rest.iter().all(u8::is_ascii_digit))
}

fn generic_hauptbahnhof_level_suffix(name: &str) -> Option<&'static str> {
    let trimmed = name.trim();
    let low = trimmed.to_ascii_lowercase();
    let (base, suffix) = if let Some(rest) = low.strip_suffix(" (tief)") {
        (rest.trim_end(), " (tief)")
    } else if let Some(rest) = low.strip_suffix(" (oben)") {
        (rest.trim_end(), " (oben)")
    } else if let Some((head, tail)) = low.rsplit_once(char::is_whitespace)
        && is_short_bay_token(tail)
    {
        let head_t = head.trim_end();
        if let Some(rest) = head_t.strip_suffix(" (tief)") {
            (rest.trim_end(), " (tief)")
        } else if let Some(rest) = head_t.strip_suffix(" (oben)") {
            (rest.trim_end(), " (oben)")
        } else {
            (head_t, "")
        }
    } else {
        (low.as_str(), "")
    };
    (base == "hauptbahnhof" || base == "hbf").then_some(suffix)
}

fn is_bare_generic_stop_name(name: &str) -> bool {
    generic_hauptbahnhof_level_suffix(name).is_some()
}

fn is_valid_baked_track_token(tok: &str) -> bool {
    !tok.is_empty()
        && tok.bytes().any(|b| b.is_ascii_digit())
        && tok
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'/' || b == b'-')
}

/// Strips trailing baked-in platform suffixes such as `" Gl. 2"`, `" Gl.27-36"`,
/// `" Gl. 2/3"`, `" Gl. 10a"`, `" Gl. 1-2"`, or `" Gleis 4"` (case-insensitive,
/// with optional whitespace after the marker) from display station names while
/// preserving level qualifiers like `"(tief)"` / `"(oben)"`.
pub(super) fn strip_baked_track_suffix(name: &str) -> &str {
    let trimmed = name.trim_end();
    let Some((before_last, last_tok)) = trimmed.rsplit_once(char::is_whitespace) else {
        return trimmed;
    };
    let head_trimmed = before_last.trim_end();
    if head_trimmed.is_empty() {
        return trimmed;
    }
    for (marker_len, marker_lit) in [(5, "gleis"), (3, "gl."), (2, "gl")] {
        if let (Some(prefix), Some(rest)) = (last_tok.get(..marker_len), last_tok.get(marker_len..))
            && prefix.eq_ignore_ascii_case(marker_lit)
            && is_valid_baked_track_token(rest)
        {
            return head_trimmed;
        }
    }
    if !is_valid_baked_track_token(last_tok) {
        return trimmed;
    }
    let Some((head, marker)) = head_trimmed.rsplit_once(char::is_whitespace) else {
        return trimmed;
    };
    let is_marker = marker.eq_ignore_ascii_case("gl.")
        || marker.eq_ignore_ascii_case("gl")
        || marker.eq_ignore_ascii_case("gleis");
    if is_marker {
        let head_clean = head.trim_end();
        if !head_clean.is_empty() {
            return head_clean;
        }
    }
    trimmed
}

/// Normalizes inverted DELFI station names of the form
/// `"Hauptbahnhof, <City>"`, `"Hbf, <City>"`, `"Hauptbahnhof (tief), <City>"`,
/// `"Bahnhof, <City>"`, or `"Bf, <City>"` into natural `"<City> Hbf"` /
/// `"<City> Bf"` display names (display-only; never changes IDs or aliases).
pub(super) fn normalize_inverted_station_name(name: &str) -> Option<String> {
    let (raw_head, raw_city) = name.split_once(',')?;
    if raw_city.contains(',') {
        return None;
    }
    let city = raw_city.trim();
    if city.is_empty() {
        return None;
    }
    let head = raw_head.trim();
    let head_low = head.to_ascii_lowercase();
    let (kind_base, level_suffix) = if let Some(rest) = head_low.strip_suffix(" (tief)") {
        (rest.trim_end(), " (tief)")
    } else if let Some(rest) = head_low.strip_suffix(" (oben)") {
        (rest.trim_end(), " (oben)")
    } else {
        (head_low.as_str(), "")
    };
    let short_kind = match kind_base {
        "hauptbahnhof" | "hbf" => "Hbf",
        "bahnhof" | "bf" => "Bf",
        _ => return None,
    };
    Some(format!("{city} {short_kind}{level_suffix}"))
}

/// True when a raw stop name carries English/operator/forecourt junk that
/// should defer to the enclosing cluster's clean display name.
pub(super) fn is_display_junk_stop_name(raw: &str) -> bool {
    let low = raw.to_ascii_lowercase();
    low.contains("(flixtrain)")
        || low.contains("central station")
        || low.contains("hbf /europaplatz")
        || low.contains("hbf/europaplatz")
}

pub(super) fn resolve_display_stop_name(
    tt: &Timetable,
    stop_idx: Option<StopIdx>,
    raw_name: &str,
) -> String {
    let cleaned_raw = strip_baked_track_suffix(raw_name);
    let cluster_name_opt = stop_idx
        .and_then(|s| tt.cluster_of(s))
        .and_then(|c| tt.cluster(c))
        .map(|c| strip_baked_track_suffix(&c.name))
        .filter(|cn| !cn.is_empty() && !is_bare_generic_stop_name(cn));

    if let Some(suffix) = generic_hauptbahnhof_level_suffix(cleaned_raw) {
        let Some(cluster_name) = cluster_name_opt else {
            return cleaned_raw.to_string();
        };
        let normalized_cluster = normalize_inverted_station_name(cluster_name);
        let display_cluster = normalized_cluster.as_deref().unwrap_or(cluster_name);
        return if suffix.is_empty() {
            display_cluster.to_string()
        } else {
            let lower_cluster = display_cluster.to_ascii_lowercase();
            let needle = suffix.trim().to_ascii_lowercase();
            let word = needle.trim_matches(|c| c == '(' || c == ')');
            if lower_cluster.contains(&needle)
                || lower_cluster
                    .split(|c: char| !c.is_alphanumeric())
                    .any(|tok| tok == word)
            {
                display_cluster.to_string()
            } else {
                format!("{display_cluster}{suffix}")
            }
        };
    }

    if is_display_junk_stop_name(cleaned_raw)
        && let Some(cluster_name) = cluster_name_opt
        && !is_display_junk_stop_name(cluster_name)
    {
        return normalize_inverted_station_name(cluster_name)
            .unwrap_or_else(|| cluster_name.to_string());
    }

    if let Some(flipped) = normalize_inverted_station_name(cleaned_raw) {
        return flipped;
    }

    cleaned_raw.to_string()
}
