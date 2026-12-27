//! Deduplicated hub-level autocomplete and station query resolution over an
//! immutable [`Timetable`].
//!
//! Salvaged from `engine/src/station_search.rs` and adapted to
//! epoch-versioned [`Cluster`]s so split multi-level stations (e.g.
//! `Frankfurt(Main)Hbf` + `Frankfurt Hbf (tief)`) appear as a single clean hub
//! entry while explicit level/zone queries still target the right child stop.

use rtr_core::{ClusterEpoch, ClusterId, LevelTag, StopId};
use serde::{Deserialize, Serialize};

use crate::idx::{ClusterIdx, StopIdx};
use crate::timetable::Timetable;

/// Hub autocomplete suggestion returned by [`search_hubs`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StationSuggestion {
    pub cluster_id: ClusterId,
    pub cluster: ClusterIdx,
    pub anchor_stop_id: StopId,
    pub name: String,
    pub served_stop_count: usize,
    pub total_stop_count: usize,
    pub departure_count: u32,
}

/// Resolved origin/destination query: the matched cluster (when a hub or
/// parent query matched), concrete served [`StopIdx`] list, and display name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedQuery {
    pub cluster: ClusterIdx,
    pub stops: Vec<StopIdx>,
    pub name: String,
    /// True when the user explicitly narrowed to a level (`(tief)` / `(oben)`).
    pub level_filtered: bool,
}

fn norm_station_with_umlaut_mode(raw: &str, fold_plain_umlaut: bool) -> String {
    let mut folded = String::with_capacity(raw.len());
    let mut prev_space = true;
    for ch in raw.chars() {
        for lower in ch.to_lowercase() {
            let mapped = match lower {
                'ä' => {
                    if fold_plain_umlaut {
                        "a"
                    } else {
                        "ae"
                    }
                }
                'ö' => {
                    if fold_plain_umlaut {
                        "o"
                    } else {
                        "oe"
                    }
                }
                'ü' => {
                    if fold_plain_umlaut {
                        "u"
                    } else {
                        "ue"
                    }
                }
                'ß' => "ss",
                'à' | 'á' | 'â' | 'ã' => "a",
                'è' | 'é' | 'ê' | 'ë' => "e",
                'ì' | 'í' | 'î' | 'ï' => "i",
                'ò' | 'ó' | 'ô' | 'õ' => "o",
                'ù' | 'ú' | 'û' => "u",
                'ç' => "c",
                c if c.is_alphanumeric() => {
                    folded.push(c);
                    prev_space = false;
                    continue;
                }
                _ => " ",
            };
            if mapped == " " {
                if !prev_space {
                    folded.push(' ');
                    prev_space = true;
                }
            } else {
                folded.push_str(mapped);
                prev_space = false;
            }
        }
    }
    let mut out = String::with_capacity(folded.len());
    for tok in folded.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        let mapped = match tok {
            "hauptbahnhof" => "hbf",
            "bahnhof" => "bf",
            "strasse" => "str",
            other => other,
        };
        out.push_str(mapped);
    }
    out
}

/// Normalizes a station name for fuzzy matching: lowercases, folds German
/// umlauts/ß, replaces punctuation with spaces, and maps German rail tokens
/// (`hauptbahnhof` -> `hbf`, `bahnhof` -> `bf`, `strasse` -> `str`).
pub fn norm_station(raw: &str) -> String {
    norm_station_with_umlaut_mode(raw, false)
}

/// Like [`norm_station`], but strips umlaut diacritics to plain ASCII vowels
/// (`ä->a`, `ö->o`, `ü->u`) so umlaut-free queries such as `munchen`, `koln`,
/// `munster`, and `furth` match German station names.
fn norm_station_ascii(raw: &str) -> String {
    norm_station_with_umlaut_mode(raw, true)
}

/// Maps common English/German whole-token city exonyms to their canonical
/// normalized timetable spelling (e.g. `munich -> muenchen`, `genf -> geneve`).
/// Whole-token only so unrelated substrings (e.g. `Langenfelde`) are unaffected.
fn map_exonym_token(tok: &str) -> &str {
    match tok {
        "munich" => "muenchen",
        "nuremberg" => "nuernberg",
        "cologne" => "koeln",
        "hanover" => "hannover",
        "geneva" | "genf" => "geneve",
        "zurich" => "zuerich",
        other => other,
    }
}

fn norm_query(raw: &str) -> String {
    let base = norm_station(raw);
    let mut out = String::with_capacity(base.len() + 8);
    for tok in base.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(map_exonym_token(tok));
    }
    out
}

/// Strips leading standalone `s` / `u` transit-mode prefix tokens (e.g. from
/// `S+U`, `U+S`, `S `, `U `) when at least one non-prefix token remains.
fn strip_su_prefix(norm: &str) -> &str {
    let mut rest = norm;
    while let Some(after) = rest.strip_prefix("s ").or_else(|| rest.strip_prefix("u ")) {
        rest = after;
    }
    if rest.is_empty() || rest == "s" || rest == "u" {
        norm
    } else {
        rest
    }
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

/// True when a normalized stop/cluster name consists only of generic station
/// words and qualifiers without a city/locality name (e.g. `"Hauptbahnhof"`,
/// `"Hauptbahnhof (tief)"`, `"Hauptbahnhof A1"`, `"Hbf"`, `"S+U Hauptbahnhof"`,
/// `"Bahnhof"`).
pub(crate) fn is_generic_station_name(raw: &str) -> bool {
    let norm = norm_station(raw);
    if norm.is_empty() {
        return true;
    }
    let mut has_station_word = false;
    for tok in norm.split_whitespace() {
        if matches!(tok, "hbf" | "bf") {
            has_station_word = true;
            continue;
        }
        let is_qualifier = matches!(
            tok,
            "s" | "u"
                | "tief"
                | "oben"
                | "zob"
                | "nord"
                | "sued"
                | "ost"
                | "west"
                | "mitte"
                | "vorplatz"
                | "gleis"
                | "gl"
                | "bahn"
                | "b"
                | "stg"
                | "bus"
                | "bussteig"
                | "tram"
        ) || tok.chars().all(|c| c.is_ascii_digit())
            || is_short_bay_token(tok);
        if !is_qualifier {
            return false;
        }
    }
    has_station_word
}

fn has_token(norm: &str, needle: &str) -> bool {
    norm.split_whitespace().any(|t| t == needle)
}

fn is_su_prefixed(norm: &str) -> bool {
    norm.starts_with("s u ") || norm.starts_with("u s ")
}

/// Display-name penalty for sub-level (`tief`), bus-bay (`zob`, `kirchenallee`,
/// `bus*`), `S+U` / `U+S`, or standalone leading `S ` / `U ` transit-mode
/// prefixes when selecting a clean human-readable cluster display name.
pub(crate) fn display_name_sub_hub_penalty(raw: &str) -> i32 {
    let norm = norm_station(raw);
    let mut penalty = 0i32;
    if has_token(&norm, "tief") {
        penalty += 100;
    }
    let is_kirchenallee_or_bus = has_token(&norm, "kirchenallee")
        || has_token(&norm, "bus")
        || has_token(&norm, "bussteig")
        || has_token(&norm, "busbf")
        || has_token(&norm, "busbahnhof");
    if is_kirchenallee_or_bus {
        penalty += 120;
    } else if has_token(&norm, "zob") {
        penalty += 35;
    }
    if is_su_prefixed(&norm) {
        penalty += 80;
    } else if strip_su_prefix(&norm) != norm {
        penalty += 40;
    }
    let low = raw.to_ascii_lowercase();
    let has_hbf_slash = low.contains("hbf/") || low.contains("hbf /");
    let has_plaza = has_token(&norm, "pl")
        || has_token(&norm, "platz")
        || has_token(&norm, "vorplatz")
        || norm.split_whitespace().any(|t| t.ends_with("platz"));
    if has_token(&norm, "hbf") && has_plaza && (has_hbf_slash || has_token(&norm, "vorplatz")) {
        penalty += 25;
    }
    penalty
}

/// True when a display name contains platform/mode/operator qualifier suffixes
/// that should be avoided as a cluster headline (`Gl.`, `(FlixTrain)`, `(S-Bahn)`,
/// `Central Station`).
pub(crate) fn has_display_qualifier_junk(raw: &str) -> bool {
    let norm = norm_station(raw);
    let low = raw.to_ascii_lowercase();
    has_token(&norm, "gl")
        || has_token(&norm, "gleis")
        || has_token(&norm, "flixtrain")
        || norm.contains("s bahn")
        || norm.contains("central station")
        || low.contains("(gl.")
        || low.contains("(flixtrain)")
        || low.contains("(s-bahn)")
}

/// Penalty for sub-level (`tief`), bus-bay (`zob`, `kirchenallee`, `bus*`), or
/// `S+U` satellite cluster names when the user did NOT ask for them explicitly.
fn sub_hub_penalty(q_norm: &str, hay_norm: &str) -> i32 {
    let mut penalty = 0i32;
    if has_token(hay_norm, "tief") && !has_token(q_norm, "tief") {
        penalty += 100;
    }
    let is_kirchenallee_or_bus = has_token(hay_norm, "kirchenallee")
        || has_token(hay_norm, "bus")
        || has_token(hay_norm, "bussteig")
        || has_token(hay_norm, "busbf")
        || has_token(hay_norm, "busbahnhof");
    let q_asks_bus = has_token(q_norm, "zob")
        || has_token(q_norm, "kirchenallee")
        || has_token(q_norm, "bus")
        || has_token(q_norm, "bussteig")
        || has_token(q_norm, "busbf")
        || has_token(q_norm, "busbahnhof");
    if is_kirchenallee_or_bus && !q_asks_bus {
        penalty += 120;
    } else if has_token(hay_norm, "zob") && !q_asks_bus {
        // Smaller penalty than pure bus stops because some major German rail hubs
        // (e.g. Bremen Hbf ZOB) carry `ZOB` in the cluster anchor name.
        penalty += 35;
    }
    if is_su_prefixed(hay_norm) && !is_su_prefixed(q_norm) {
        penalty += 80;
    }
    penalty
}

fn match_score_for_name_single(
    q_norm: &str,
    q_core: &str,
    q_core_tokens: &[&str],
    hay_norm: &str,
) -> Option<i32> {
    let hay_core = strip_su_prefix(hay_norm);
    let exact = hay_norm == q_norm || hay_core == q_core;
    let starts = hay_norm.starts_with(q_norm) || hay_core.starts_with(q_core);
    let contains = hay_norm.contains(q_norm) || hay_core.contains(q_core);
    let all_tokens =
        !q_core_tokens.is_empty() && q_core_tokens.iter().all(|t| hay_core.contains(t));
    if !contains && !all_tokens {
        return None;
    }
    let match_score = if exact {
        400
    } else if starts {
        300
    } else if contains {
        200
    } else {
        100
    };
    // Strong Hbf bonus so major hubs like `Fürth (Bay) Hbf` (`starts` + Hbf)
    // cleanly outrank small village exact matches like `Furth` (`exact`, non-Hbf)
    // while exact non-umlaut matches still win near-ties.
    let hbf_bonus = if has_token(hay_norm, "hbf") { 90 } else { 0 };
    let penalty = sub_hub_penalty(q_norm, hay_norm);
    Some(match_score + hbf_bonus - penalty)
}

fn match_score_for_name_dual(
    q_norm: &str,
    q_core: &str,
    q_core_tokens: &[&str],
    hay_norm: &str,
    hay_ascii: &str,
) -> Option<i32> {
    let primary = match_score_for_name_single(q_norm, q_core, q_core_tokens, hay_norm);
    if hay_ascii == hay_norm {
        return primary;
    }
    // Small -5 tie-break so exact non-umlaut matches win ties between equal-sized
    // stops, while major Hbf hubs (e.g. Münster Hbf, Fürth(Bay)Hbf) still beat tiny
    // non-umlaut towns (Munster(Örtze), Furth im Wald).
    let ascii_fallback =
        match_score_for_name_single(q_norm, q_core, q_core_tokens, hay_ascii).map(|s| s - 5);
    match (primary, ascii_fallback) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

const MAX_FUZZY_QUERY_CHARS: usize = 64;
const MAX_FUZZY_TOKENS: usize = 6;
const MAX_FUZZY_TOKEN_CHARS: usize = 32;

/// Returns `true` when the normalized query is small enough for typo-tolerant
/// fallback without risking multi-token/long-token amplification.
fn fuzzy_query_allowed(q_norm: &str, q_core_tokens: &[&str]) -> bool {
    q_norm.chars().count() <= MAX_FUZZY_QUERY_CHARS
        && !q_core_tokens.is_empty()
        && q_core_tokens.len() <= MAX_FUZZY_TOKENS
        && q_core_tokens.iter().any(|t| t.chars().count() >= 4)
        && q_core_tokens
            .iter()
            .all(|t| t.chars().count() <= MAX_FUZZY_TOKEN_CHARS)
}

/// Zero-allocation bounded Optimal String Alignment (Damerau-Levenshtein) distance
/// returning `Some(d)` when `d <= max_d`, else `None`. Handles insertions, deletions,
/// substitutions, and adjacent transpositions (e.g. `"frankfrut"` <-> `"frankfurt"`).
fn osa_distance_bounded(a: &str, b: &str, max_d: usize) -> Option<usize> {
    let m = a.chars().count();
    let n = b.chars().count();
    if m > MAX_FUZZY_TOKEN_CHARS || n > MAX_FUZZY_TOKEN_CHARS || m.abs_diff(n) > max_d {
        return None;
    }
    if m == 0 {
        return (n <= max_d).then_some(n);
    }
    if n == 0 {
        return (m <= max_d).then_some(m);
    }
    let mut ac = ['\0'; MAX_FUZZY_TOKEN_CHARS];
    for (dst, ch) in ac.iter_mut().zip(a.chars()) {
        *dst = ch;
    }
    let mut bc = ['\0'; MAX_FUZZY_TOKEN_CHARS];
    for (dst, ch) in bc.iter_mut().zip(b.chars()) {
        *dst = ch;
    }
    let mut prev2 = [0usize; MAX_FUZZY_TOKEN_CHARS + 1];
    let mut prev1 = [0usize; MAX_FUZZY_TOKEN_CHARS + 1];
    let mut curr = [0usize; MAX_FUZZY_TOKEN_CHARS + 1];
    for (j, slot) in prev1.iter_mut().take(n + 1).enumerate() {
        *slot = j;
    }
    for i in 1..=m {
        curr[0] = i;
        let mut row_min = i;
        for j in 1..=n {
            let cost = usize::from(ac[i - 1] != bc[j - 1]);
            let mut v = (prev1[j] + 1).min(curr[j - 1] + 1).min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && ac[i - 1] == bc[j - 2] && ac[i - 2] == bc[j - 1] {
                v = v.min(prev2[j - 2] + 1);
            }
            curr[j] = v;
            row_min = row_min.min(v);
        }
        if row_min > max_d {
            return None;
        }
        prev2 = prev1;
        prev1 = curr;
    }
    let d = prev1[n];
    (d <= max_d).then_some(d)
}

fn fuzzy_score_for_name_single(
    q_norm: &str,
    q_core_tokens: &[&str],
    hay_norm: &str,
) -> Option<i32> {
    if q_core_tokens.is_empty() {
        return None;
    }
    let hay_core = strip_su_prefix(hay_norm);
    let hay_tokens: Vec<&str> = hay_core.split_whitespace().collect();
    if hay_tokens.is_empty() {
        return None;
    }
    let mut total_dist = 0usize;
    let mut saw_fuzzy = false;
    for &qt in q_core_tokens {
        let qt_len = qt.chars().count();
        if hay_tokens.iter().any(|ht| ht.contains(qt)) {
            continue;
        }
        if qt_len < 4 {
            return None;
        }
        let max_d = if qt_len >= 8 { 2 } else { 1 };
        let best_d = hay_tokens
            .iter()
            .filter_map(|ht| osa_distance_bounded(qt, ht, max_d))
            .min()?;
        total_dist = total_dist.saturating_add(best_d);
        saw_fuzzy = true;
    }
    if !saw_fuzzy {
        return None;
    }
    let hbf_bonus = if has_token(hay_norm, "hbf") { 90 } else { 0 };
    let penalty = sub_hub_penalty(q_norm, hay_norm);
    // Keep fuzzy scores strictly below exact/prefix/substring/token scores and
    // separate edit-distance-1 from edit-distance-2 strongly (600 pts after *10).
    let match_score = 60 - (total_dist.min(4) as i32) * 60;
    Some(match_score + hbf_bonus - penalty)
}

fn fuzzy_score_for_name_dual(
    q_norm: &str,
    q_core_tokens: &[&str],
    hay_norm: &str,
    hay_ascii: &str,
) -> Option<i32> {
    let primary = fuzzy_score_for_name_single(q_norm, q_core_tokens, hay_norm);
    if hay_ascii == hay_norm {
        return primary;
    }
    let ascii_fallback =
        fuzzy_score_for_name_single(q_norm, q_core_tokens, hay_ascii).map(|s| s - 5);
    match (primary, ascii_fallback) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

fn cluster_departure_count(tt: &Timetable, c: ClusterIdx) -> (u32, usize) {
    let Some(cl) = tt.cluster(c) else {
        return (0, 0);
    };
    let mut deps = 0u32;
    let mut served = 0usize;
    for &s in &cl.members {
        let mut stop_deps = 0u32;
        for rs in tt.routes_at_stop(s) {
            if let Some(r) = tt.route(rs.route) {
                stop_deps = stop_deps.saturating_add(r.n_trips);
            }
        }
        if stop_deps > 0 {
            served += 1;
            deps = deps.saturating_add(stop_deps);
        }
    }
    (deps, served)
}

fn to_suggestion(
    tt: &Timetable,
    cidx: ClusterIdx,
    departure_count: u32,
    served_stop_count: usize,
) -> Option<StationSuggestion> {
    let cl = tt.cluster(cidx)?;
    let anchor = tt.stop(cl.anchor)?;
    Some(StationSuggestion {
        cluster_id: cl.id.clone(),
        cluster: cidx,
        anchor_stop_id: anchor.id.clone(),
        name: cl.name.clone(),
        served_stop_count,
        total_stop_count: cl.members.len(),
        departure_count,
    })
}

/// Pre-normalized hub autocomplete index built once per immutable [`Timetable`]
/// so `/api/stations` skips re-normalizing every stop name and recounting
/// departures on each request.
#[derive(Debug, Clone)]
pub struct StationSearchIndex {
    entries: Vec<IndexedStation>,
    top_empty: Vec<StationSuggestion>,
}

#[derive(Debug, Clone)]
struct IndexedStation {
    cluster_id: ClusterId,
    cluster: ClusterIdx,
    anchor_stop_id: StopId,
    name: String,
    names_norm: Vec<(String, String)>,
    served_stop_count: usize,
    total_stop_count: usize,
    departure_count: u32,
    dep_bonus: i32,
}

impl StationSearchIndex {
    pub fn build(tt: &Timetable) -> Self {
        let mut entries = Vec::with_capacity(tt.clusters().len());
        let mut top: Vec<(u32, usize, ClusterIdx)> = Vec::new();
        for (i, cl) in tt.clusters().iter().enumerate() {
            let Some(cidx) = ClusterIdx::from_usize(i) else {
                continue;
            };
            let (deps, served) = cluster_departure_count(tt, cidx);
            if deps == 0 {
                continue;
            }
            let Some(anchor) = tt.stop(cl.anchor) else {
                continue;
            };
            let mut seen_raw: Vec<&str> = Vec::new();
            let mut names_norm: Vec<(String, String)> = Vec::new();
            let cl_norm = norm_station(&cl.name);
            let cl_ascii = norm_station_ascii(&cl.name);
            seen_raw.push(cl.name.as_str());
            names_norm.push((cl_norm, cl_ascii));
            for &sidx in &cl.members {
                let Some(st) = tt.stop(sidx) else {
                    continue;
                };
                if seen_raw.contains(&st.name.as_str()) {
                    continue;
                }
                seen_raw.push(st.name.as_str());
                let m_norm = norm_station(&st.name);
                if !names_norm.iter().any(|(n, _)| n == &m_norm) {
                    let m_ascii = norm_station_ascii(&st.name);
                    names_norm.push((m_norm, m_ascii));
                }
            }
            let dep_bonus = ((f64::from(deps) + 1.0).log10() * 700.0).round() as i32;
            top.push((deps, served, cidx));
            entries.push(IndexedStation {
                cluster_id: cl.id.clone(),
                cluster: cidx,
                anchor_stop_id: anchor.id.clone(),
                name: cl.name.clone(),
                names_norm,
                served_stop_count: served,
                total_stop_count: cl.members.len(),
                departure_count: deps,
                dep_bonus,
            });
        }
        top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        let top_empty = top
            .into_iter()
            .filter_map(|(deps, served, cidx)| to_suggestion(tt, cidx, deps, served))
            .collect();
        Self { entries, top_empty }
    }

    pub fn search(&self, query: &str, limit: usize) -> Vec<StationSuggestion> {
        if limit == 0 {
            return Vec::new();
        }
        let q_norm = norm_query(query);
        if q_norm.is_empty() {
            return self.top_empty.iter().take(limit).cloned().collect();
        }
        let q_core = strip_su_prefix(&q_norm);
        let q_core_tokens: Vec<&str> = q_core.split_whitespace().collect();
        let mut scored: Vec<(i32, u32, usize)> = Vec::new();
        for (idx, e) in self.entries.iter().enumerate() {
            let mut best_score: Option<i32> = None;
            for (name_norm, name_ascii) in &e.names_norm {
                if let Some(s) = match_score_for_name_dual(
                    &q_norm,
                    q_core,
                    &q_core_tokens,
                    name_norm,
                    name_ascii,
                ) {
                    best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
                }
            }
            if let Some(name_score) = best_score {
                scored.push((name_score * 10 + e.dep_bonus, e.departure_count, idx));
            }
        }
        scored.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| self.entries[a.2].cluster.cmp(&self.entries[b.2].cluster))
        });
        if scored.is_empty()
            && let Some(stripped) = strip_parenthetical_qualifiers(query)
        {
            return self.search(&stripped, limit);
        }
        if scored.is_empty() && fuzzy_query_allowed(&q_norm, &q_core_tokens) {
            for (idx, e) in self.entries.iter().enumerate() {
                let mut best_score: Option<i32> = None;
                for (name_norm, name_ascii) in &e.names_norm {
                    if let Some(s) =
                        fuzzy_score_for_name_dual(&q_norm, &q_core_tokens, name_norm, name_ascii)
                    {
                        best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
                    }
                }
                if let Some(name_score) = best_score {
                    scored.push((name_score * 10 + e.dep_bonus, e.departure_count, idx));
                }
            }
            scored.sort_unstable_by(|a, b| {
                b.0.cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| self.entries[a.2].cluster.cmp(&self.entries[b.2].cluster))
            });
        }
        scored
            .into_iter()
            .take(limit)
            .map(|(_, _, idx)| {
                let e = &self.entries[idx];
                StationSuggestion {
                    cluster_id: e.cluster_id.clone(),
                    cluster: e.cluster,
                    anchor_stop_id: e.anchor_stop_id.clone(),
                    name: e.name.clone(),
                    served_stop_count: e.served_stop_count,
                    total_stop_count: e.total_stop_count,
                    departure_count: e.departure_count,
                }
            })
            .collect()
    }
}

/// Deduplicated hub-level autocomplete over `tt.clusters()`.
///
/// Only clusters with at least one served departure are returned, ranked by
/// match quality (exact > prefix > substring > all tokens), an Hbf bonus, and
/// total scheduled departures.
pub fn search_hubs(tt: &Timetable, query: &str, limit: usize) -> Vec<StationSuggestion> {
    if limit == 0 {
        return Vec::new();
    }
    let q_norm = norm_query(query);
    if q_norm.is_empty() {
        let mut top: Vec<(u32, usize, ClusterIdx)> = tt
            .clusters()
            .iter()
            .enumerate()
            .filter_map(|(i, _)| {
                let cidx = ClusterIdx::from_usize(i)?;
                let (deps, served) = cluster_departure_count(tt, cidx);
                (deps > 0).then_some((deps, served, cidx))
            })
            .collect();
        top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.2.cmp(&b.2)));
        return top
            .into_iter()
            .take(limit)
            .filter_map(|(deps, served, cidx)| to_suggestion(tt, cidx, deps, served))
            .collect();
    }

    let q_core = strip_su_prefix(&q_norm);
    let q_core_tokens: Vec<&str> = q_core.split_whitespace().collect();
    let mut scored: Vec<(i32, u32, usize, ClusterIdx)> = Vec::new();
    let mut seen_raw: Vec<&str> = Vec::new();
    let mut seen_norms: Vec<String> = Vec::new();

    for (i, cl) in tt.clusters().iter().enumerate() {
        let Some(cidx) = ClusterIdx::from_usize(i) else {
            continue;
        };
        seen_raw.clear();
        seen_norms.clear();

        let cl_norm = norm_station(&cl.name);
        let cl_ascii = norm_station_ascii(&cl.name);
        let mut best_score =
            match_score_for_name_dual(&q_norm, q_core, &q_core_tokens, &cl_norm, &cl_ascii);
        seen_raw.push(cl.name.as_str());
        seen_norms.push(cl_norm);

        for &sidx in &cl.members {
            let Some(st) = tt.stop(sidx) else {
                continue;
            };
            if seen_raw.contains(&st.name.as_str()) {
                continue;
            }
            seen_raw.push(st.name.as_str());
            let m_norm = norm_station(&st.name);
            if seen_norms.iter().any(|n| n == &m_norm) {
                continue;
            }
            let m_ascii = norm_station_ascii(&st.name);
            if let Some(s) =
                match_score_for_name_dual(&q_norm, q_core, &q_core_tokens, &m_norm, &m_ascii)
            {
                best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
            }
            seen_norms.push(m_norm);
        }

        let Some(name_score) = best_score else {
            continue;
        };
        let (deps, served) = cluster_departure_count(tt, cidx);
        if deps == 0 {
            continue;
        }
        // Factor log10(deps + 1) into primary ranking so a major hub (e.g. 615-dep
        // `e1:100h`) beats a tiny <10-dep exact-name duplicate (e.g. 4-dep `e1:asjv`).
        let dep_bonus = ((f64::from(deps) + 1.0).log10() * 700.0).round() as i32;
        scored.push((name_score * 10 + dep_bonus, deps, served, cidx));
    }

    scored.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.cmp(&a.1))
            .then_with(|| a.3.cmp(&b.3))
    });
    if scored.is_empty()
        && let Some(stripped) = strip_parenthetical_qualifiers(query)
    {
        return search_hubs(tt, &stripped, limit);
    }
    if scored.is_empty() && fuzzy_query_allowed(&q_norm, &q_core_tokens) {
        for (i, cl) in tt.clusters().iter().enumerate() {
            let Some(cidx) = ClusterIdx::from_usize(i) else {
                continue;
            };
            seen_raw.clear();
            seen_norms.clear();
            let cl_norm = norm_station(&cl.name);
            let cl_ascii = norm_station_ascii(&cl.name);
            let mut best_score =
                fuzzy_score_for_name_dual(&q_norm, &q_core_tokens, &cl_norm, &cl_ascii);
            seen_raw.push(cl.name.as_str());
            seen_norms.push(cl_norm);
            for &sidx in &cl.members {
                let Some(st) = tt.stop(sidx) else {
                    continue;
                };
                if seen_raw.contains(&st.name.as_str()) {
                    continue;
                }
                seen_raw.push(st.name.as_str());
                let m_norm = norm_station(&st.name);
                if seen_norms.iter().any(|n| n == &m_norm) {
                    continue;
                }
                let m_ascii = norm_station_ascii(&st.name);
                if let Some(s) =
                    fuzzy_score_for_name_dual(&q_norm, &q_core_tokens, &m_norm, &m_ascii)
                {
                    best_score = Some(best_score.map_or(s, |prev| prev.max(s)));
                }
                seen_norms.push(m_norm);
            }
            let Some(name_score) = best_score else {
                continue;
            };
            let (deps, served) = cluster_departure_count(tt, cidx);
            if deps == 0 {
                continue;
            }
            let dep_bonus = ((f64::from(deps) + 1.0).log10() * 700.0).round() as i32;
            scored.push((name_score * 10 + dep_bonus, deps, served, cidx));
        }
        scored.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| a.3.cmp(&b.3))
        });
    }
    scored
        .into_iter()
        .take(limit)
        .filter_map(|(_, deps, served, cidx)| to_suggestion(tt, cidx, deps, served))
        .collect()
}

/// Removes balanced parenthetical qualifiers (e.g. DB/HAFAS `"(b Herrenberg)"`,
/// `"(Breisgau)"`, `"(Westf)"`) when a full query misses in feeds such as DELFI
/// that omit them. Returns `None` if nothing was stripped or `< 3` chars remain.
pub(crate) fn strip_parenthetical_qualifiers(raw: &str) -> Option<String> {
    if !raw.contains('(') || !raw.contains(')') {
        return None;
    }
    let mut out = String::with_capacity(raw.len());
    let mut depth = 0usize;
    let mut removed = false;
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth = depth.saturating_add(1);
                removed = true;
            }
            ')' if depth > 0 => {
                depth = depth.saturating_sub(1);
                out.push(' ');
            }
            _ if depth == 0 => out.push(ch),
            _ => {}
        }
    }
    if !removed || depth != 0 {
        return None;
    }
    let collapsed = out.split_whitespace().collect::<Vec<_>>().join(" ");
    (collapsed.chars().count() >= 3 && collapsed != raw.trim()).then_some(collapsed)
}

/// Resolves a user query (cluster id, stop id, or hub name with optional
/// `(tief)` / `(oben)` qualifier) into concrete served [`StopIdx`]es.
///
/// General hub queries always expand to ALL served child stops in the cluster
/// (never dropping platforms). Explicit level qualifiers narrow to matching
/// stops within the matched cluster when at least one exists.
pub fn resolve_query_stops(tt: &Timetable, query: &str) -> Option<ResolvedQuery> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Exact stop id match: if anchor/station, expand whole cluster; else that stop.
    if let Some(sidx) = tt.stop_idx_str(trimmed) {
        let st = tt.stop(sidx)?;
        let cl = tt.cluster(st.cluster)?;
        if cl.anchor == sidx || !st.kind.is_boardable() {
            let stops: Vec<StopIdx> = tt.cluster_served_stops(st.cluster).collect();
            return Some(ResolvedQuery {
                cluster: st.cluster,
                stops,
                name: cl.name.clone(),
                level_filtered: false,
            });
        }
        return Some(ResolvedQuery {
            cluster: st.cluster,
            stops: vec![sidx],
            name: st.name.clone(),
            level_filtered: false,
        });
    }

    // 1b. Canonical cluster id match: "e<N>:<anchor>".
    if let Some((epoch_str, anchor_str)) = trimmed.split_once(':')
        && let Some(num_str) = epoch_str.strip_prefix('e')
        && !num_str.is_empty()
        && let Ok(epoch_val) = num_str.parse::<u32>()
        && let Ok(anchor_id) = StopId::new(anchor_str)
    {
        let cid = ClusterId::new(ClusterEpoch(epoch_val), anchor_id);
        if let Some(cidx) = tt.cluster_idx(&cid) {
            let cl = tt.cluster(cidx)?;
            let stops: Vec<StopIdx> = tt.cluster_served_stops(cidx).collect();
            return Some(ResolvedQuery {
                cluster: cidx,
                stops,
                name: cl.name.clone(),
                level_filtered: false,
            });
        }
    }

    // 2. Detect explicit vertical level qualifier.
    let low = trimmed.to_lowercase();
    let (explicit_level, base_query) = if low.contains("(tief)") {
        (Some(LevelTag::Tief), low.replace("(tief)", " "))
    } else if low.ends_with(" tief") {
        (
            Some(LevelTag::Tief),
            low.trim_end_matches(" tief").to_string(),
        )
    } else if low.contains("(oben)") {
        (Some(LevelTag::Oben), low.replace("(oben)", " "))
    } else if low.ends_with(" oben") {
        (
            Some(LevelTag::Oben),
            low.trim_end_matches(" oben").to_string(),
        )
    } else {
        (None, low)
    };

    let q_for_search = if explicit_level.is_some() {
        base_query.trim()
    } else {
        trimmed
    };
    let hit = search_hubs(tt, q_for_search, 1).into_iter().next()?;
    let all_served: Vec<StopIdx> = tt.cluster_served_stops(hit.cluster).collect();

    if let Some(level) = explicit_level {
        let narrowed: Vec<StopIdx> = all_served
            .iter()
            .copied()
            .filter(|&s| tt.stop(s).is_some_and(|st| st.level == level))
            .collect();
        if !narrowed.is_empty() {
            return Some(ResolvedQuery {
                cluster: hit.cluster,
                stops: narrowed,
                name: format!("{} ({})", hit.name, level.as_str()),
                level_filtered: true,
            });
        }
    }

    Some(ResolvedQuery {
        cluster: hit.cluster,
        stops: all_served,
        name: hit.name,
        level_filtered: false,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;
    use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
    use crate::model::{LocationKind, StopTime, TransferPolicy};
    use chrono::NaiveDate;
    use rtr_core::{ClusterEpoch, FeedId, OpenLicense, RouteId, SchedEpoch, TripId, TzId};

    #[test]
    fn norm_station_folds_umlauts_punctuation_and_rail_tokens() {
        assert_eq!(norm_station("München Hbf"), "muenchen hbf");
        assert_eq!(norm_station("München Hauptbahnhof"), "muenchen hbf");
        assert_eq!(norm_station("Frankfurt(Main)Hbf"), "frankfurt main hbf");
        assert_eq!(
            norm_station("Frankfurt (Main) Hauptbahnhof"),
            "frankfurt main hbf"
        );
        assert_eq!(norm_station("Große Straße"), "grosse str");
        assert_eq!(norm_station("Mainz, Hauptbahnhof"), "mainz hbf");
        assert_eq!(norm_station("S+U Berlin Hauptbahnhof"), "s u berlin hbf");
        assert_eq!(norm_station("Bahnhof Zoo"), "bf zoo");
        assert_eq!(strip_su_prefix("s u berlin hbf"), "berlin hbf");
        assert_eq!(strip_su_prefix("u s alexanderplatz"), "alexanderplatz");
        assert_eq!(strip_su_prefix("s u"), "s u");
        assert_eq!(strip_su_prefix("berlin s"), "berlin s");
    }

    #[test]
    fn generic_station_name_detection_preserves_city_names() {
        for generic in [
            "",
            "Hauptbahnhof",
            "Hauptbahnhof A1",
            "Hbf B2",
            "Bf C10",
            "Hauptbahnhof (tief)",
            "Hauptbahnhof (oben)",
            "Hauptbahnhof / ZOB",
            "Hbf",
            "Hbf (tief)",
            "Hbf Gl. 1-4",
            "S+U Hauptbahnhof",
            "Bahnhof",
            "Bahnhof (tief)",
            "Hauptbahnhof (S-Bahn)",
        ] {
            assert!(
                is_generic_station_name(generic),
                "expected generic: {generic:?}"
            );
        }
        for specific in [
            "Stuttgart Hbf",
            "Frankfurt (Main) Hauptbahnhof",
            "Frankfurt(Main)Hbf",
            "München Hbf",
            "S+U Berlin Hauptbahnhof",
            "Mainz, Hauptbahnhof",
            "Mannheim, Hauptbahnhof",
            "Bremen Hauptbahnhof",
            "Hauptbahnhof Berlin",
            "Kiel Hauptbahnhof",
            "Hauptbahnhof A100",
            "A1",
            "Bahnhofstraße",
            "Mitte",
            "ZOB",
        ] {
            assert!(
                !is_generic_station_name(specific),
                "expected specific (non-generic): {specific:?}"
            );
        }
    }

    #[test]
    fn rv_free_hauptbahnhof_and_su_prefixes_match_hbf_queries() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let rv = b
            .add_feed(
                FeedId::new("rv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let hubs = [
            (
                "ber",
                "S+U Berlin Hauptbahnhof",
                52.525,
                13.369,
                "Berlin Hbf",
            ),
            (
                "fra",
                "Frankfurt (Main) Hauptbahnhof",
                50.107,
                8.663,
                "Frankfurt Hbf",
            ),
            (
                "han",
                "Hannover Hauptbahnhof",
                52.377,
                9.741,
                "Hannover Hbf",
            ),
            ("mz", "Mainz, Hauptbahnhof", 50.001, 8.258, "Mainz Hbf"),
            ("dd", "Dresden Hauptbahnhof", 51.040, 13.732, "Dresden Hbf"),
            (
                "ka",
                "Karlsruhe Hauptbahnhof",
                48.993,
                8.401,
                "Karlsruhe Hbf",
            ),
            (
                "wi",
                "Wiesbaden Hauptbahnhof",
                50.070,
                8.243,
                "Wiesbaden Hbf",
            ),
            (
                "ma",
                "Mannheim, Hauptbahnhof",
                49.479,
                8.469,
                "Mannheim Hbf",
            ),
        ];
        let mut keys = Vec::new();
        for (id, name, lat, lon, _) in hubs {
            keys.push(
                b.add_stop(RawStop {
                    feed: rv,
                    id: StopId::new(id).unwrap(),
                    name: name.into(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap(),
            );
        }
        // Also add a Bahnhof <-> Bf pair and verify exact alias still works.
        let zoo = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("zoo").unwrap(),
                name: "Bahnhof Zoo".into(),
                lat: 52.507,
                lon: 13.332,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        // Add Berlin Spandau to prove trailing "S" in autocomplete is NOT stripped.
        let spandau = b
            .add_stop(RawStop {
                feed: rv,
                id: StopId::new("spa").unwrap(),
                name: "Berlin Spandau".into(),
                lat: 52.534,
                lon: 13.197,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: rv,
                id: RouteId::new("RE1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 1".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let mut all_stops = keys.clone();
        all_stops.push(zoo);
        all_stops.push(spandau);
        b.add_trip(RawTrip {
            feed: rv,
            line_key: line,
            id: TripId::new("T_ALL").unwrap(),
            service_date: d,
            short_name: "RE 1".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: all_stops
                .into_iter()
                .enumerate()
                .map(|(i, s)| {
                    let t = 1_000 + (i as i64) * 600;
                    (
                        s,
                        StopTime {
                            arr: SchedEpoch::from_utc(t),
                            dep: SchedEpoch::from_utc(t),
                            seq: (i + 1) as u32,
                            pickup: true,
                            drop_off: true,
                        },
                    )
                })
                .collect(),
        });
        let tt = b.build().unwrap();

        for (id, _, _, _, query) in hubs {
            let hits = search_hubs(&tt, query, 5);
            assert!(
                !hits.is_empty(),
                "expected match for {query:?}, got 0 results"
            );
            assert_eq!(
                hits[0].anchor_stop_id.as_str(),
                id,
                "wrong top hub for {query:?}: {:?}",
                hits[0]
            );
        }

        // Exact alias query with S+U prefix still hits Berlin Hbf.
        let alias_hits = search_hubs(&tt, "S+U Berlin Hauptbahnhof", 5);
        assert_eq!(alias_hits[0].anchor_stop_id.as_str(), "ber");

        // Bf <-> Bahnhof folding.
        let bf_hits = search_hubs(&tt, "Bf Zoo", 5);
        assert_eq!(bf_hits[0].anchor_stop_id.as_str(), "zoo");

        // Trailing "S" must NOT be stripped during autocomplete.
        let auto_hits = search_hubs(&tt, "Berlin S", 5);
        assert_eq!(auto_hits.len(), 1);
        assert_eq!(auto_hits[0].anchor_stop_id.as_str(), "spa");
    }

    #[test]
    fn stuttgart_hbf_matches_member_names_and_refines_generic_display_name() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let _parent = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("1rk4").unwrap(),
                name: "Hauptbahnhof".into(),
                lat: 48.784,
                lon: 9.182,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let mut plat_keys = Vec::new();
        for p in 1..=4 {
            plat_keys.push(
                b.add_stop(RawStop {
                    feed: fv,
                    id: StopId::new(format!("1rk4_p{p}")).unwrap(),
                    name: "Stuttgart Hbf".into(),
                    lat: 48.784,
                    lon: 9.182,
                    kind: LocationKind::Platform,
                    parent_id: Some(StopId::new("1rk4").unwrap()),
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: Some(p.to_string()),
                    global_ref: None,
                })
                .unwrap(),
            );
        }
        let tief = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("1rk4_tief").unwrap(),
                name: "Stuttgart Hbf (tief)".into(),
                lat: 48.784,
                lon: 9.182,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("1rk4").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: Some("101".into()),
                global_ref: None,
            })
            .unwrap();
        // Add a non-generic anchor hub to ensure its name is preserved untouched.
        let fra_parent = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8").unwrap(),
                name: "Frankfurt (Main) Hauptbahnhof".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let fra_plat = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8_p1").unwrap(),
                name: "Frankfurt Hbf".into(),
                lat: 50.107,
                lon: 8.663,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("2or8").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("1".into()),
                global_ref: None,
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("muc").unwrap(),
                name: "München Hbf".into(),
                lat: 48.140,
                lon: 11.558,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let _ = fra_parent;
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("ICE1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 1".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let add_dep = |b: &mut TimetableBuilder, from: u32, id: &str, t: i64| {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: "ICE 1".into(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        from,
                        StopTime {
                            arr: SchedEpoch::from_utc(t),
                            dep: SchedEpoch::from_utc(t),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        dest,
                        StopTime {
                            arr: SchedEpoch::from_utc(t + 3600),
                            dep: SchedEpoch::from_utc(t + 3600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        // 4 surface platforms × 10 deps = 40 total for "Stuttgart Hbf" vs 25 for "Stuttgart Hbf (tief)".
        for (pi, &pk) in plat_keys.iter().enumerate() {
            for j in 0..10i64 {
                add_dep(&mut b, pk, &format!("S_{pi}_{j}"), 1_000 + j * 60);
            }
        }
        for j in 0..25i64 {
            add_dep(&mut b, tief, &format!("ST_{j}"), 1_000 + j * 60);
        }
        for j in 0..5i64 {
            add_dep(&mut b, fra_plat, &format!("F_{j}"), 1_000 + j * 60);
        }
        let mut tt = b.build().unwrap();

        // ClusterId/anchor stay immutable; display name refined to "Stuttgart Hbf".
        let st_cid = ClusterId::new(ClusterEpoch(1), StopId::new("1rk4").unwrap());
        let st_cidx = tt.cluster_idx(&st_cid).unwrap();
        let st_cl = tt.cluster(st_cidx).unwrap();
        assert_eq!(st_cl.id.canonical_key(), "e1:1rk4");
        assert_eq!(st_cl.name, "Stuttgart Hbf");

        // Non-generic parent name is preserved cleanly.
        let fra_cid = ClusterId::new(ClusterEpoch(1), StopId::new("2or8").unwrap());
        let fra_cidx = tt.cluster_idx(&fra_cid).unwrap();
        assert_eq!(
            tt.cluster(fra_cidx).unwrap().name,
            "Frankfurt (Main) Hauptbahnhof"
        );

        for q in ["Stuttgart", "Stuttgart Hbf"] {
            let hits = search_hubs(&tt, q, 5);
            assert_eq!(hits.len(), 1, "expected 1 hit for {q:?}");
            assert_eq!(hits[0].cluster_id.canonical_key(), "e1:1rk4");
            assert_eq!(hits[0].name, "Stuttgart Hbf");
            assert_eq!(hits[0].departure_count, 65);
        }

        // Also verify search_hubs matches member stop names even if cluster.name
        // itself stays generic (e.g., "Hauptbahnhof").
        tt.clusters[st_cidx.idx()].name = "Hauptbahnhof".into();
        let hits = search_hubs(&tt, "Stuttgart Hbf", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].cluster_id.canonical_key(), "e1:1rk4");

        let resolved = resolve_query_stops(&tt, "Stuttgart Hbf (tief)").unwrap();
        assert!(resolved.level_filtered);
        assert_eq!(resolved.stops.len(), 1);
    }

    #[test]
    fn bremen_hauptbahnhof_beats_tiny_exact_duplicate() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let hub = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("100h").unwrap(),
                name: "Bremen Hauptbahnhof".into(),
                lat: 53.083,
                lon: 8.813,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let tiny = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("asjv").unwrap(),
                name: "Bremen Hbf".into(),
                lat: 53.183,
                lon: 8.913,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("ham").unwrap(),
                name: "Hamburg Hbf".into(),
                lat: 53.553,
                lon: 10.007,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("RE1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 1".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let add_dep = |b: &mut TimetableBuilder, from: u32, id: &str, t: i64| {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: "RE 1".into(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        from,
                        StopTime {
                            arr: SchedEpoch::from_utc(t),
                            dep: SchedEpoch::from_utc(t),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        dest,
                        StopTime {
                            arr: SchedEpoch::from_utc(t + 3600),
                            dep: SchedEpoch::from_utc(t + 3600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        for i in 0..615i64 {
            add_dep(&mut b, hub, &format!("HUB_{i}"), 1_000 + i * 60);
        }
        for i in 0..4i64 {
            add_dep(&mut b, tiny, &format!("TINY_{i}"), 1_000 + i * 60);
        }
        let tt = b.build().unwrap();

        let hits = search_hubs(&tt, "Bremen Hbf", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].anchor_stop_id.as_str(), "100h");
        assert_eq!(hits[0].departure_count, 615);
        assert_eq!(hits[1].anchor_stop_id.as_str(), "asjv");
        assert_eq!(hits[1].departure_count, 4);
    }

    #[test]
    fn search_and_resolve_cluster_and_level() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let p = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8").unwrap(),
                name: "Frankfurt(Main)Hbf".into(),
                lat: 50.10716,
                lon: 8.66376,
                kind: LocationKind::Station,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let gl7 = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("2or8_p7").unwrap(),
                name: "Frankfurt(Main)Hbf Gl. 7".into(),
                lat: 50.1072,
                lon: 8.6638,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("2or8").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: Some("7".into()),
                global_ref: None,
            })
            .unwrap();
        let tief = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("1ok1_tief").unwrap(),
                name: "Frankfurt Hbf (tief)".into(),
                lat: 50.1071,
                lon: 8.6637,
                kind: LocationKind::Platform,
                parent_id: Some(StopId::new("2or8").unwrap()),
                tz: tz.clone(),
                level: LevelTag::Tief,
                platform_code: Some("101".into()),
                global_ref: None,
            })
            .unwrap();
        let muc = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("11vv").unwrap(),
                name: "München Hbf".into(),
                lat: 48.1402,
                lon: 11.5583,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("ICE22").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "ICE 22".into(),
                long_name: String::new(),
                route_type: 101,
                service_class: "ICE".into(),
                is_long_distance: true,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: d,
            short_name: "ICE 22".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    gl7,
                    StopTime {
                        arr: SchedEpoch::from_utc(1000),
                        dep: SchedEpoch::from_utc(1000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(5000),
                        dep: SchedEpoch::from_utc(5000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        b.add_trip(RawTrip {
            feed: fv,
            line_key: line,
            id: TripId::new("T2").unwrap(),
            service_date: d,
            short_name: "S1".into(),
            headsign: String::new(),
            direction_id: None,
            block_id: None,
            stop_times: vec![
                (
                    tief,
                    StopTime {
                        arr: SchedEpoch::from_utc(2000),
                        dep: SchedEpoch::from_utc(2000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    muc,
                    StopTime {
                        arr: SchedEpoch::from_utc(6000),
                        dep: SchedEpoch::from_utc(6000),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let _ = p;
        let tt = b.build().unwrap();

        let hits = search_hubs(&tt, "frankfurt", 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].served_stop_count, 2);

        let all = resolve_query_stops(&tt, "Frankfurt Hbf").unwrap();
        assert_eq!(all.stops.len(), 2);
        assert!(!all.level_filtered);

        let only_tief = resolve_query_stops(&tt, "Frankfurt Hbf (tief)").unwrap();
        assert_eq!(only_tief.stops.len(), 1);
        assert!(only_tief.level_filtered);
        assert_eq!(
            tt.stop(only_tief.stops[0]).unwrap().id.as_str(),
            "1ok1_tief"
        );

        // Canonical cluster id resolution ("e<N>:<anchor>").
        let cid_str = all.cluster;
        let cid_key = tt.cluster(cid_str).unwrap().id.canonical_key();
        let by_cluster_id = resolve_query_stops(&tt, &cid_key).unwrap();
        assert_eq!(by_cluster_id.cluster, all.cluster);
        assert_eq!(by_cluster_id.stops.len(), 2);
        assert!(!by_cluster_id.level_filtered);
    }

    #[test]
    fn bremen_hbf_prefers_high_dep_hub_over_tiny_exact_match() {
        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let fv = b
            .add_feed(
                FeedId::new("fv").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let hub = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("100h").unwrap(),
                name: "Bremen Hbf ZOB".into(),
                lat: 53.083,
                lon: 8.813,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let tiny = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("asjv").unwrap(),
                name: "Bremen Hbf".into(),
                lat: 53.183,
                lon: 8.913,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let dest = b
            .add_stop(RawStop {
                feed: fv,
                id: StopId::new("ham").unwrap(),
                name: "Hamburg Hbf".into(),
                lat: 53.553,
                lon: 10.007,
                kind: LocationKind::Platform,
                parent_id: None,
                tz,
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap();
        let line = b
            .add_line(RawLine {
                feed: fv,
                id: RouteId::new("RE1").unwrap(),
                agency: None,
                operator_uid: None,
                agency_name: None,
                short_name: "RE 1".into(),
                long_name: String::new(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        let d = NaiveDate::from_ymd_opt(2026, 12, 22).unwrap();
        let add_dep = |b: &mut TimetableBuilder, from: u32, id: &str, t: i64| {
            b.add_trip(RawTrip {
                feed: fv,
                line_key: line,
                id: TripId::new(id).unwrap(),
                service_date: d,
                short_name: "RE 1".into(),
                headsign: String::new(),
                direction_id: None,
                block_id: None,
                stop_times: vec![
                    (
                        from,
                        StopTime {
                            arr: SchedEpoch::from_utc(t),
                            dep: SchedEpoch::from_utc(t),
                            seq: 1,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                    (
                        dest,
                        StopTime {
                            arr: SchedEpoch::from_utc(t + 3600),
                            dep: SchedEpoch::from_utc(t + 3600),
                            seq: 2,
                            pickup: true,
                            drop_off: true,
                        },
                    ),
                ],
            });
        };
        for i in 0..615i64 {
            add_dep(&mut b, hub, &format!("HUB_{i}"), 1_000 + i * 60);
        }
        for i in 0..4i64 {
            add_dep(&mut b, tiny, &format!("TINY_{i}"), 1_000 + i * 60);
        }
        let tt = b.build().unwrap();

        let hits = search_hubs(&tt, "Bremen Hbf", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].anchor_stop_id.as_str(), "100h");
        assert_eq!(hits[0].departure_count, 615);
        assert_eq!(hits[1].anchor_stop_id.as_str(), "asjv");
        assert_eq!(hits[1].departure_count, 4);

        let resolved = resolve_query_stops(&tt, "Bremen Hbf").unwrap();
        assert_eq!(
            tt.cluster(resolved.cluster).unwrap().id.canonical_key(),
            "e1:100h"
        );

        let by_id = resolve_query_stops(&tt, "e1:asjv").unwrap();
        assert_eq!(
            tt.cluster(by_id.cluster).unwrap().id.canonical_key(),
            "e1:asjv"
        );
    }

    #[test]
    fn parenthetical_qualifiers_and_bare_stuttgart_delfi_resolve_cleanly() {
        assert_eq!(
            strip_parenthetical_qualifiers("Bondorf (b Herrenberg)").as_deref(),
            Some("Bondorf")
        );
        assert_eq!(
            strip_parenthetical_qualifiers("Freiburg (Breisgau) Hbf").as_deref(),
            Some("Freiburg Hbf")
        );
        assert_eq!(strip_parenthetical_qualifiers("Stuttgart Hbf"), None);
        assert_eq!(strip_parenthetical_qualifiers("A (unclosed"), None);

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let f = b
            .add_feed(
                FeedId::new("delfi").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mk_stop = |b: &mut TimetableBuilder, id: &str, name: &str, lat: f64, lon: f64| {
            b.add_stop(RawStop {
                feed: f,
                id: StopId::new(id).unwrap(),
                name: name.into(),
                lat,
                lon,
                kind: LocationKind::Platform,
                parent_id: None,
                tz: tz.clone(),
                level: LevelTag::Surface,
                platform_code: None,
                global_ref: None,
            })
            .unwrap()
        };
        let stu = mk_stop(&mut b, "de:08111:6115", "Hauptbahnhof", 48.7847, 9.1832);
        let bon = mk_stop(&mut b, "de:08115:4510", "Bondorf", 48.5236, 8.8318);
        let line = b
            .add_line(RawLine {
                feed: f,
                id: RouteId::new("RE1").unwrap(),
                agency: None,
                agency_name: None,
                operator_uid: None,
                short_name: "RE 1".into(),
                long_name: "RE 1".into(),
                route_type: 106,
                service_class: "RE".into(),
                is_long_distance: false,
            })
            .unwrap();
        b.add_trip(RawTrip {
            feed: f,
            line_key: line,
            id: TripId::new("T1").unwrap(),
            service_date: NaiveDate::from_ymd_opt(2026, 12, 22).unwrap(),
            short_name: "RE1".into(),
            headsign: String::new(),
            block_id: None,
            direction_id: Some(0),
            stop_times: vec![
                (
                    stu,
                    StopTime {
                        arr: SchedEpoch::from_utc(1_000),
                        dep: SchedEpoch::from_utc(1_000),
                        seq: 1,
                        pickup: true,
                        drop_off: true,
                    },
                ),
                (
                    bon,
                    StopTime {
                        arr: SchedEpoch::from_utc(3_600),
                        dep: SchedEpoch::from_utc(3_600),
                        seq: 2,
                        pickup: true,
                        drop_off: true,
                    },
                ),
            ],
        });
        let tt = b.build().unwrap();
        assert_eq!(
            resolve_query_stops(&tt, "Bondorf (b Herrenberg)")
                .unwrap()
                .name,
            "Bondorf"
        );
        assert_eq!(
            search_hubs(&tt, "Bondorf (b Herrenberg)", 1)[0].name,
            "Bondorf"
        );
        assert_eq!(
            resolve_query_stops(&tt, "Stuttgart Hbf").unwrap().name,
            "Stuttgart Hauptbahnhof"
        );
        assert_eq!(
            search_hubs(&tt, "Stuttgart", 1)[0].name,
            "Stuttgart Hauptbahnhof"
        );
    }

    #[test]
    fn umlaut_free_queries_and_major_hub_ranking() {
        use crate::builder::{RawLine, RawStop, RawTrip, TimetableBuilder};
        use crate::model::{LocationKind, StopTime, TransferPolicy};
        use chrono::NaiveDate;
        use rtr_core::{
            ClusterEpoch, FeedId, LevelTag, OpenLicense, RouteId, SchedEpoch, StopId, TripId, TzId,
        };

        let mut b = TimetableBuilder::new(ClusterEpoch(1), TransferPolicy::default());
        let feed = b
            .add_feed(
                FeedId::new("fv_free").unwrap(),
                OpenLicense::CcBy4,
                None,
                "00".into(),
            )
            .unwrap();
        let tz = TzId::new("Europe/Berlin").unwrap();
        let mut idx_seq = 0usize;
        let mut add_hub = |id: &str, name: &str, n_trips: u32| {
            let lat = 47.0 + idx_seq as f64 * 0.25;
            let lon = 7.0 + idx_seq as f64 * 0.25;
            idx_seq += 1;
            let sid = b
                .add_stop(RawStop {
                    feed,
                    id: StopId::new(id).unwrap(),
                    name: name.to_string(),
                    lat,
                    lon,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap();
            let dst = b
                .add_stop(RawStop {
                    feed,
                    id: StopId::new(format!("{id}_dst")).unwrap(),
                    name: format!("{name} Dest"),
                    lat: lat + 0.05,
                    lon: lon + 0.05,
                    kind: LocationKind::Platform,
                    parent_id: None,
                    tz: tz.clone(),
                    level: LevelTag::Surface,
                    platform_code: None,
                    global_ref: None,
                })
                .unwrap();
            let line = b
                .add_line(RawLine {
                    feed,
                    id: RouteId::new(format!("r_{id}")).unwrap(),
                    agency: None,
                    agency_name: None,
                    operator_uid: None,
                    short_name: "RE 1".into(),
                    long_name: "RE 1".into(),
                    route_type: 106,
                    service_class: "RE".into(),
                    is_long_distance: false,
                })
                .unwrap();
            for i in 0..n_trips {
                b.add_trip(RawTrip {
                    feed,
                    line_key: line,
                    id: TripId::new(format!("t_{id}_{i}")).unwrap(),
                    service_date: NaiveDate::from_ymd_opt(2026, 12, 23).unwrap(),
                    short_name: "RE1".into(),
                    headsign: String::new(),
                    block_id: None,
                    direction_id: Some(0),
                    stop_times: vec![
                        (
                            sid,
                            StopTime {
                                arr: SchedEpoch::from_utc(1_000 + i64::from(i) * 60),
                                dep: SchedEpoch::from_utc(1_000 + i64::from(i) * 60),
                                seq: 1,
                                pickup: true,
                                drop_off: true,
                            },
                        ),
                        (
                            dst,
                            StopTime {
                                arr: SchedEpoch::from_utc(3_600 + i64::from(i) * 60),
                                dep: SchedEpoch::from_utc(3_600 + i64::from(i) * 60),
                                seq: 2,
                                pickup: true,
                                drop_off: true,
                            },
                        ),
                    ],
                });
            }
        };

        // Umlaut hubs vs non-umlaut small towns (including exact village "Furth" with
        // substantial local departures vs major rail hub "Fürth (Bay) Hbf").
        add_hub("ms_hbf", "Münster Hauptbahnhof", 20);
        add_hub("ms_ortze", "Munster(Örtze)", 2);
        add_hub("fu_hbf", "Fürth (Bay) Hbf", 60);
        add_hub("fu_exact", "Furth", 20);
        add_hub("fu_wald", "Furth im Wald", 2);
        add_hub("muc", "München Hbf", 10);
        add_hub("cgn", "Köln Hbf", 10);
        add_hub("nue", "Nürnberg Hbf", 10);
        add_hub("han", "Hannover Hbf", 10);
        add_hub("wue", "Würzburg Hbf", 10);
        add_hub("dus", "Düsseldorf Hbf", 10);
        add_hub("goe", "Göttingen", 10);
        add_hub("lbc", "Lübeck Hbf", 10);
        add_hub("sbr", "Saarbrücken Hbf", 10);
        add_hub("tue", "Tübingen Hbf", 10);
        add_hub("osn", "Osnabrück Hbf", 10);
        add_hub("zrh", "Zürich HB", 10);
        add_hub("gva", "Genève", 10);
        add_hub("hh_lf", "Hamburg, Langenfelde", 40);

        // Major hubs vs sub-levels / bus stops / S+U satellites (satellites have up to 10x more raw trips)
        add_hub("hh_hbf", "Hamburg Hbf", 10);
        add_hub("hh_bus", "Hamburg, HBF/Kirchenallee", 100);
        add_hub("b_hbf", "Berlin Hbf", 10);
        add_hub("b_su", "S+U Berlin Hauptbahnhof", 100);
        add_hub("f_hbf", "Frankfurt (Main) Hbf", 10);
        add_hub("f_tief", "Frankfurt (Main) Hauptbahnhof tief", 100);
        add_hub("l_hbf", "Leipzig Hbf", 10);
        add_hub("l_tief", "Leipzig Hbf (tief)", 100);

        let tt = b.build().unwrap();
        let idx = StationSearchIndex::build(&tt);

        for (q, expected) in [
            ("munster", "Münster Hauptbahnhof"),
            ("furth", "Fürth (Bay) Hbf"),
            ("munchen", "München Hbf"),
            ("munich", "München Hbf"),
            ("koln", "Köln Hbf"),
            ("cologne", "Köln Hbf"),
            ("nurnberg", "Nürnberg Hbf"),
            ("nuremberg", "Nürnberg Hbf"),
            ("hanover", "Hannover Hbf"),
            ("wurzburg", "Würzburg Hbf"),
            ("dusseldorf", "Düsseldorf Hbf"),
            ("gottingen", "Göttingen"),
            ("lubeck", "Lübeck Hbf"),
            ("saarbrucken", "Saarbrücken Hbf"),
            ("tubingen", "Tübingen Hbf"),
            ("osnabruck", "Osnabrück Hbf"),
            ("zurich", "Zürich HB"),
            ("geneva", "Genève"),
            ("genf", "Genève"),
            ("Langenfelde", "Hamburg, Langenfelde"),
            ("Hamburg", "Hamburg Hbf"),
            ("Berlin", "Berlin Hbf"),
            ("Frankfurt", "Frankfurt (Main) Hbf"),
            ("Leipzig", "Leipzig Hbf"),
            ("Frankfurt Hbf (tief)", "Frankfurt (Main) Hauptbahnhof tief"),
            ("Frankfrut", "Frankfurt (Main) Hbf"),
            ("Frankfrut Hbf", "Frankfurt (Main) Hbf"),
            ("Frankfrut (Main)", "Frankfurt (Main) Hbf"),
            ("Hambrg", "Hamburg Hbf"),
            ("Düseldorf", "Düsseldorf Hbf"),
            ("Dusseldrof", "Düsseldorf Hbf"),
            ("Klon", "Köln Hbf"),
            ("Muncen", "München Hbf"),
            ("Brelin", "Berlin Hbf"),
            ("Fraknfrut", "Frankfurt (Main) Hbf"),
        ] {
            let hits_fn = search_hubs(&tt, q, 1);
            let hits_idx = idx.search(q, 1);
            assert_eq!(
                hits_fn.first().map(|h| h.name.as_str()),
                Some(expected),
                "search_hubs({q:?}) mismatch"
            );
            assert_eq!(
                hits_idx.first().map(|h| h.name.as_str()),
                Some(expected),
                "StationSearchIndex::search({q:?}) mismatch"
            );
        }
        // Unrelated garbage, short (<4 char) non-matching tokens, and oversized DoS queries return empty.
        let huge = format!("{}frankfrut", "hbf ".repeat(50));
        for bad in ["xyz", "qqqqqq", huge.as_str()] {
            assert!(idx.search(bad, 5).is_empty(), "idx.search({bad:?})");
            assert!(search_hubs(&tt, bad, 5).is_empty(), "search_hubs({bad:?})");
        }
        // Direct OSA unit assertions.
        assert_eq!(osa_distance_bounded("", "", 0), Some(0));
        assert_eq!(osa_distance_bounded("", "a", 1), Some(1));
        assert_eq!(osa_distance_bounded("abc", "acb", 1), Some(1));
        assert_eq!(osa_distance_bounded("abc", "acb", 0), None);
        assert_eq!(osa_distance_bounded("ca", "abc", 2), None); // OSA != full DL
        assert_eq!(osa_distance_bounded("frankfrut", "frankfurt", 1), Some(1));
    }
}
