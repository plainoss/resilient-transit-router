# RTRP v1 — Resilient Transit Router Prediction Snapshot Binary Specification

**Status:** Canonical v1 (`magic = b"RTRP"`, `version = 1`)  
**Endianness:** Little-endian for all multi-byte integers and IEEE-754 floats  
**Strings:** UTF-8 without NUL terminators  

---

## 1. Purpose & Design Goals

`RTRP` v1 is a compact, zero-parse-overhead binary snapshot format for serving ML-predicted delay distributions, cancellation probabilities, and 16-factor latent Gaussian copula loadings from the Python Het-ST-GATv2 / ensemble pipeline into the Rust routing engine.

Key properties:
- **Wait-free atomic hot-reload:** Loaded into `Arc<ArcSwap<Option<RtrpSnapshot>>>` and swapped via `POST /api/rt/reload_snapshot`.
- **Integrity-checked:** Trailing IEEE CRC-32 over the entire header + payload rejects truncated or corrupted snapshots before swapping.
- **Fast lookup:** `O(1)` trip lookup (`internal_id` or GTFS `trip_id`) followed by `O(log K)` binary search over sorted per-trip stop events by `stop_seq`.
- **Compact memory footprint:** 68 bytes per `(trip, stop_seq, event_kind)` record.

---

## 2. Canonical 20-Bin Delay Grid

All `pmf_q16` vectors correspond to the unified 20-bin delay grid from `pipeline/models/common.py`:

| Bin | Interval (min) | `bin_edges_hi[b]` | `bin_centers[b]` | MC Continuous Sampling Interval |
|---:|---|---:|---:|---|
| 0 | `(-inf, 0.5]` | `0.5` | `0.0` | Point mass at `0.0` |
| 1 | `(0.5, 1.5]` | `1.5` | `1.0` | `[0.5, 1.5]` |
| 2 | `(1.5, 2.5]` | `2.5` | `2.0` | `[1.5, 2.5]` |
| 3 | `(2.5, 3.5]` | `3.5` | `3.0` | `[2.5, 3.5]` |
| 4 | `(3.5, 4.5]` | `4.5` | `4.0` | `[3.5, 4.5]` |
| 5 | `(4.5, 6.5]` | `6.5` | `5.5` | `[4.5, 6.5]` |
| 6 | `(6.5, 8.5]` | `8.5` | `7.5` | `[6.5, 8.5]` |
| 7 | `(8.5, 11.5]` | `11.5` | `10.0` | `[8.5, 11.5]` |
| 8 | `(11.5, 15.5]` | `15.5` | `13.5` | `[11.5, 15.5]` |
| 9 | `(15.5, 20.5]` | `20.5` | `18.0` | `[15.5, 20.5]` |
| 10 | `(20.5, 26.5]` | `26.5` | `23.5` | `[20.5, 26.5]` |
| 11 | `(26.5, 35.5]` | `35.5` | `31.0` | `[26.5, 35.5]` |
| 12 | `(35.5, 45.5]` | `45.5` | `40.5` | `[35.5, 45.5]` |
| 13 | `(45.5, 60.5]` | `60.5` | `53.0` | `[45.5, 60.5]` |
| 14 | `(60.5, 75.5]` | `75.5` | `68.0` | `[60.5, 75.5]` |
| 15 | `(75.5, 95.5]` | `95.5` | `85.5` | `[75.5, 95.5]` |
| 16 | `(95.5, 120.5]` | `120.5` | `108.0` | `[95.5, 120.5]` |
| 17 | `(120.5, 150.5]` | `150.5` | `135.5` | `[120.5, 150.5]` |
| 18 | `(150.5, 180.5]` | `180.5` | `165.5` | `[150.5, 180.5]` |
| 19 | `(180.5, +inf)` | `+inf` | `210.0` | `[180.5, 239.5]` |

Note: Each continuous MC interval midpoint matches `bin_centers[b]` (`0.0` for bin 0, `(180.5 + 239.5) / 2 = 210.0` for bin 19).

---

## 3. Binary Wire Layout

```
+-------------------------------------------------------+  offset 0
| Header (200 bytes)                                    |
+-------------------------------------------------------+  offset 200
| Section 1: Trip ID String Table (string_table_bytes)  |
+-------------------------------------------------------+  offset 200 + string_table_bytes
| Section 2: Trip Index Table (n_trips * 12 bytes)      |
+-------------------------------------------------------+  offset 200 + string_table_bytes + n_trips * 12
| Section 3: Event Table (n_events * 68 bytes)          |
+-------------------------------------------------------+  offset EOF - 4
| Trailer: CRC-32 Footer (4 bytes)                      |
+-------------------------------------------------------+  EOF
```

Total expected file size in bytes:
```
total_bytes = 200 + string_table_bytes + n_trips * 12 + n_events * 68 + 4
```

### 3.1 Header (`200 bytes`, `0x0000..0x00C8`)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| `0x00` | 4 | `[u8; 4]` | `magic` | Must equal `b"RTRP"` (`[0x52, 0x54, 0x52, 0x50]`) |
| `0x04` | 2 | `u16` | `version` | Must equal `1` |
| `0x06` | 2 | `u16` | `num_bins` | Must equal `20` |
| `0x08` | 2 | `u16` | `rank_r` | Must equal `16` |
| `0x0A` | 2 | `u16` | `header_flags` | Reserved (`0` in v1) |
| `0x0C` | 4 | `u32` | `n_trips` | Number of entries in Trip Index Table |
| `0x10` | 4 | `u32` | `n_events` | Number of entries in Event Table |
| `0x14` | 4 | `u32` | `string_table_bytes` | Byte length of Section 1 UTF-8 string pool |
| `0x18` | 8 | `i64` | `snapshot_ts` | Snapshot generation Unix timestamp (UTC seconds) |
| `0x20` | 8 | `i64` | `horizon_end_ts` | Prediction horizon end Unix timestamp (UTC seconds) |
| `0x28` | 80 | `[f32; 20]` | `bin_edges_hi` | Upper edges of the 20 delay bins (`bin_edges_hi[19]` is `+inf`) |
| `0x78` | 80 | `[f32; 20]` | `bin_centers` | Canonical centers of the 20 delay bins |

Validation rules on Header:
1. `magic == b"RTRP"`, `version == 1`, `num_bins == 20`, `rank_r == 16`.
2. `bin_edges_hi[0..19]` match canonical edges within `1e-3`, and `bin_edges_hi[19]` is `+inf` (or `> 180.5`).
3. `bin_centers[0..20]` match canonical centers within `1e-3`.

### 3.2 Section 1 — Trip ID String Table (`string_table_bytes` bytes)

Raw concatenated UTF-8 bytes of trip identifiers (either GTFS `raw_trip_id` or engine `internal_id` such as `"fv:12345"`). Strings are referenced by `(str_offset, str_len)` in the Trip Index Table.

### 3.3 Section 2 — Trip Index Table (`n_trips * 12` bytes)

Each entry is **12 bytes**:

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| `0x00` | 4 | `u32` | `str_offset` | Byte offset into Section 1 String Table |
| `0x04` | 2 | `u16` | `str_len` | UTF-8 byte length of `trip_id` |
| `0x06` | 2 | `u16` | `event_count` | Number of contiguous event records for this trip |
| `0x08` | 4 | `u32` | `event_start` | Starting index in Section 3 Event Table (`0..n_events`) |

Invariants:
- `str_offset + str_len <= string_table_bytes` and the slice is valid UTF-8.
- `event_start + event_count <= n_events`.
- The slice `events[event_start .. event_start + event_count]` **must be sorted ascending** by `(stop_seq, flags & 0x03)` so binary search by `stop_seq` is exact.

### 3.4 Section 3 — Event Table (`n_events * 68` bytes)

Each `RtrpEventRecord` is **68 bytes** (naturally aligned):

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| `0x00` | 4 | `f32` | `p_cancel` | Cancellation probability in `[0.0, 1.0]` |
| `0x04` | 40 | `[u16; 20]` | `pmf_q16` | Quantized 20-bin delay PMF (`sum ≈ 65535`) |
| `0x2C` | 16 | `[i8; 16]` | `factor_loadings_q8` | Quantized 16-factor loadings `round(L_e[k] * 127).clamp(-127, 127)` |
| `0x3C` | 2 | `u16` | `stop_seq` | 0-based stop position along `Trip::stop_indices` (`0..N-1`) |
| `0x3E` | 2 | `i16` | `d_obs_min` | Observed live delay in minutes (`-32768` = `i16::MIN` = unobserved) |
| `0x40` | 1 | `u8` | `overtake_wait_lb_min` | Physical overtaking conflict wait lower bound (minutes, `0` = none) |
| `0x41` | 1 | `u8` | `umlauf_wait_lb_min` | Physical vehicle turnaround (Umlauf) wait lower bound (minutes, `0` = none) |
| `0x42` | 2 | `u16` | `flags` | Bitmask (see below) |

#### Event `flags` Bitmask:
- `0x0001` (`FLAG_ARRIVAL`): Record holds arrival prediction at `stop_seq`.
- `0x0002` (`FLAG_DEPARTURE`): Record holds departure prediction at `stop_seq`.
- `0x0004` (`FLAG_CANCELED`): Trip/stop is canceled in live state (`p_cancel` treated as `1.0`).
- `0x0008` (`FLAG_HAS_D_OBS`): `d_obs_min` contains a valid live delay observation (`d_obs_min != i16::MIN`).
- `0x0010` (`FLAG_HAS_OVERTAKE_LB`): Overtaking wait lower bound `overtake_wait_lb_min` is active.
- `0x0020` (`FLAG_HAS_UMLAUF_LB`): Turnaround (Umlauf) wait lower bound `umlauf_wait_lb_min` is active.

If a producer emits a single combined record per `(trip_id, stop_seq)`, it should set `FLAG_ARRIVAL | FLAG_DEPARTURE` (`0x0003`) or `0x0000`. If separate arrival and departure records are emitted for the same `stop_seq`, the arrival record (`FLAG_ARRIVAL`) must precede the departure record (`FLAG_DEPARTURE`).

### 3.5 Trailer — CRC-32 Footer (`4 bytes`, `EOF - 4 .. EOF`)

| Offset | Size | Type | Name | Description |
|---:|---:|---|---|---|
| `EOF - 4` | 4 | `u32` | `crc32` | IEEE 802.3 CRC-32 (`zlib.crc32` / `crc32fast::hash`) over `file[0 .. EOF - 4]` |

---

## 4. Dequantization & 16-Factor Copula Sampling

1. **PMF Dequantization:**
   $$S = \sum_{b=0}^{19} \text{pmf\_q16}[b], \qquad p_b = \begin{cases} \text{pmf\_q16}[b] / S & S > 0 \\ \mathbb{1}[b = 0] & S = 0 \end{cases}$$

2. **Factor Loadings Dequantization:**
   $$L_e[k] = \frac{\text{factor\_loadings\_q8}[k]}{127.0}, \quad k \in \{0, \dots, 15\}$$
   $$\|L_e\|_2^2 = \sum_{k=0}^{15} L_e[k]^2, \qquad \sigma_{\text{idio}} = \sqrt{\max\left(0, 1 - \|L_e\|_2^2\right)}$$

3. **Per-Trial Copula Draw:**
   For each Monte Carlo trial, sample shared macro factor vector $z_{\text{macro}} \sim \mathcal{N}(0, I_{16})$.  
   For event $e$, sample idiosyncratic shock $\varepsilon_e \sim \mathcal{N}(0, 1)$:
   $$z_e = L_e^\top z_{\text{macro}} + \sigma_{\text{idio}} \varepsilon_e, \qquad u = \Phi(z_e)$$
   - If `FLAG_CANCELED` is set or $u \ge 1 - p_{\text{cancel}}$: event is **canceled**.
   - Otherwise, compute survival-conditioned quantile:
     $$u_{\text{cond}} = \frac{u}{1 - p_{\text{cancel}}} \in [0, 1)$$
     and invert the cumulative sum of $p_0, \dots, p_{19}$ piecewise-linearly over the Section 2 continuous intervals.
   - Apply any active physical lower bound:
     $$d_e = \max\left(d_{\text{inv}}, \text{overtake\_wait\_lb\_min}, \text{umlauf\_wait\_lb\_min}\right)$$

---

## 5. Precedence & Fallback Contract

1. **`?sim=` Manual Overrides (Highest Priority):** Request-scoped `SimOverride` always overrides both `RTRP` and GTFS-RT for the targeted trip(s) without mutating global state.
2. **GTFS-RT Live Cancellations:** If GTFS-RT marks a trip canceled (`canceled == true`), effective `p_cancel` is `1.0` even if an older `RTRP` snapshot has `p_cancel < 1.0`.
3. **`RTRP` ML Snapshot:** When no `?sim=` override applies to a leg and `(trip_id, stop_seq)` matches an `RTRP` event, Monte Carlo uses the 16-factor copula + 20-bin `pmf_q16` + `p_cancel`.
4. **Static/Live Fallback:** When `RTRP` is not loaded or does not contain `(trip_id, stop_seq)`, the engine falls back to `DelayModel` (15-bin) + `LiveOverlay` + Gram-Schmidt hub correlation (`c_hub = 0.1225 / 0.605`).
