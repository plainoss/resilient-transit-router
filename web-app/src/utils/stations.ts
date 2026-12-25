/**
 * Normalize text for umlaut-free station/hotspot matching.
 * Supports both `wurzburg` and `wuerzburg` matching `Würzburg`.
 */
export function normalizeStationFold(s: string): string {
  return String(s || '')
    .toLowerCase()
    .replace(/ä/g, 'ae')
    .replace(/ö/g, 'oe')
    .replace(/ü/g, 'ue')
    .replace(/ß/g, 'ss')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

export function normalizeStationPlain(s: string): string {
  return String(s || '')
    .toLowerCase()
    .replace(/ß/g, 'ss')
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '');
}

export function matchesStationFilter(name: string, query: string): boolean {
  const qRaw = query.trim().toLowerCase();
  if (!qRaw) return true;
  if (name.toLowerCase().includes(qRaw)) return true;
  const qPlain = normalizeStationPlain(qRaw);
  const qFold = normalizeStationFold(qRaw);
  const nPlain = normalizeStationPlain(name);
  const nFold = normalizeStationFold(name);
  return nPlain.includes(qPlain) || nFold.includes(qFold) || nFold.includes(qPlain) || nPlain.includes(qFold);
}

/** Convert raw `/api/route` error bodies (often JSON) into concise plain English. */
export function extractApiErrorMessage(status: number, body: string): string {
  if (status >= 500) return "Couldn't load connections. Try again in a moment.";
  const trimmed = (body || '').trim();
  if (!trimmed) return "Couldn't load connections. Try again in a moment.";
  let rawMsg = trimmed;
  if (trimmed.startsWith('{')) {
    try {
      const parsed = JSON.parse(trimmed) as { message?: unknown; error?: unknown };
      if (typeof parsed.message === 'string' && parsed.message.trim()) {
        rawMsg = parsed.message.trim();
      } else if (typeof parsed.error === 'string' && parsed.error.trim()) {
        rawMsg = parsed.error.trim();
      }
    } catch {
      // fall through to raw text cleanup
    }
  }
  const lower = rawMsg.toLowerCase();
  if (lower.includes('origin and destination') && lower.includes('differ')) {
    return 'Origin and destination must be different stations.';
  }
  const unknownMatch = /unknown\s+`?(from|to)`?\s+station\s+["“]?([^"”]+)["”]?/i.exec(rawMsg);
  if (unknownMatch) {
    const side = unknownMatch[1].toLowerCase() === 'from' ? 'origin' : 'destination';
    const st = unknownMatch[2].trim();
    return `We couldn't find the ${side} station “${st}”. Try choosing a station from the suggestions.`;
  }
  const cleaned = rawMsg.replace(/^invalid query request:\s*/i, '').replace(/`/g, '').trim();
  if (!cleaned || cleaned.length > 160) return "Couldn't load connections. Try again in a moment.";
  return cleaned.charAt(0).toUpperCase() + cleaned.slice(1);
}

export function isRawStationId(raw?: string | null): boolean {
  return /^e\d+:\S+$/i.test((raw ?? '').trim());
}

/**
 * Replaces an opaque internal station/cluster ID (e.g. `e1:4030`) with the
 * server-resolved human name (`Berlin Hbf`) whenever available.
 */
export function displayEndpointName(raw: string, resolvedName?: string | null): string {
  if (isRawStationId(raw) && resolvedName && resolvedName.trim() && !isRawStationId(resolvedName)) {
    return resolvedName.trim();
  }
  return raw;
}

export function shortHubName(name: string): string {
  return String(name || '')
    .replace(/\s*\(Main\)\s*/g, ' ')
    .replace(/\s*\(b Herrenberg\)\s*/g, ' ')
    .replace(/\s*\(Breisgau\)\s*/g, ' ')
    .replace(/\s{2,}/g, ' ')
    .replace(/\s+(,|-(?!\s))/g, '$1')
    .replace(/,\s*$/, '')
    .trim()
    .replace(/,?\s+Hbf$/i, '')
    .replace(/,?\s+Hauptbahnhof$/i, '')
    .replace(/,?\s+Bahnhof$/i, '')
    .replace(/,\s*$/, '')
    .trim();
}
