import { test, expect, type Page } from '@playwright/test';
import { spawn, type ChildProcessWithoutNullStreams } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import readline from 'node:readline';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, '../..');

const EPOCH_2026_12_27_0730_CET = 1798353000;
const EPOCH_2026_12_27_0005_CET = 1798326300;

let serverProc: ChildProcessWithoutNullStreams | null = null;
let baseUrl = '';

function findFixtureServerBinary(): { cmd: string; args: string[] } {
  const envBin = process.env.ADVERSARIAL_SERVER_BIN;
  if (envBin && fs.existsSync(envBin)) {
    return { cmd: envBin, args: [] };
  }
  const candidates = [
    path.join(repoRoot, 'target/debug/examples/adversarial_fixture_server'),
    path.join(repoRoot, 'target/release/examples/adversarial_fixture_server'),
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) {
      return { cmd: c, args: [] };
    }
  }
  return {
    cmd: 'cargo',
    args: ['run', '-p', 'rtr-serve', '--example', 'adversarial_fixture_server', '--locked'],
  };
}

test.beforeAll(async () => {
  const { cmd, args } = findFixtureServerBinary();
  serverProc = spawn(cmd, args, {
    cwd: repoRoot,
    env: { ...process.env, RUST_LOG: 'warn' },
  });

  baseUrl = await new Promise<string>((resolve, reject) => {
    const timer = setTimeout(() => reject(new Error('adversarial_fixture_server boot timeout')), 25_000);
    const rl = readline.createInterface({ input: serverProc!.stdout });
    rl.on('line', (line) => {
      const trimmed = line.trim();
      if (trimmed.startsWith('READY http://127.0.0.1:')) {
        clearTimeout(timer);
        rl.close();
        resolve(trimmed.slice('READY '.length));
      }
    });
    serverProc!.stderr.on('data', (chunk) => {
      process.stderr.write(chunk);
    });
    serverProc!.once('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`adversarial_fixture_server exited prematurely with code ${code}`));
    });
  });
});

test.afterAll(async () => {
  if (serverProc && !serverProc.killed) {
    serverProc.kill('SIGTERM');
    await new Promise((r) => setTimeout(r, 200));
  }
});

/**
 * Hard zero-network guard:
 * - Static Google Fonts stylesheet links in index.html are fulfilled locally with empty CSS
 *   so zero bytes ever touch the external network in offline CI.
 * - ANY other non-127.0.0.1 request is aborted and recorded in `leaked` as a hard test failure.
 */
async function enforceLocalhostOnly(page: Page): Promise<string[]> {
  const leaked: string[] = [];
  await page.route('**/*', async (route) => {
    const url = route.request().url();
    if (
      url.startsWith('http://127.0.0.1:') ||
      url.startsWith('data:') ||
      url.startsWith('blob:') ||
      url.startsWith('about:')
    ) {
      await route.continue();
    } else if (
      url.startsWith('https://fonts.googleapis.com/') ||
      url.startsWith('https://fonts.gstatic.com/')
    ) {
      await route.fulfill({ status: 200, contentType: 'text/css', body: '' });
    } else {
      leaked.push(url);
      await route.abort('blockedbyclient');
    }
  });
  return leaked;
}

async function openPlanner(page: Page, qs: Record<string, string>) {
  const sp = new URLSearchParams(qs);
  await page.goto(`${baseUrl}/?${sp.toString()}`, { waitUntil: 'domcontentloaded' });
  await expect(page.locator('[data-testid="itinerary-row"]').first()).toBeVisible();
}

test('1 & 2: Planner list has 0 Gl. pills; Detail renders dep+arr Gl. and strips IFOPT', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await openPlanner(page, {
    from: 'Frankfurt(Main)Hbf',
    to: 'München Hbf',
    date: '2026-12-27',
    time: '08:00',
    fastest: 'false',
  });

  // Rule #1 (`681a4df`): ZERO `Gl. <n>` pills in Planner list view rows
  const rows = page.locator('[data-testid="itinerary-row"]');
  const rowCount = await rows.count();
  expect(rowCount).toBeGreaterThan(0);
  for (let i = 0; i < rowCount; i++) {
    const txt = (await rows.nth(i).textContent()) ?? '';
    expect(txt, `Gl. leaked into Planner row ${i}`).not.toMatch(/\bGl\.\s*\d/);
    expect(txt, `IFOPT leaked into Planner row ${i}`).not.toContain('de:07334:');
  }

  // Rule #2: Open ICE 701 (or first row with tracks) into Connection Detail; assert dep+arr Gl. & zero IFOPT
  const ice701Row = rows.filter({ hasText: 'ICE 701' }).first();
  if ((await ice701Row.count()) > 0) {
    await ice701Row.click();
  } else {
    await rows.first().click();
  }
  await expect(page.locator('.itin-leg-card').first()).toBeVisible();
  const glPills = page.locator('.itin-leg-card .gl-pill');
  expect(await glPills.count()).toBeGreaterThanOrEqual(2);
  const detailText = (await page.locator('main, body').first().textContent()) ?? '';
  expect(detailText).toMatch(/\bGl\.\s*\d/);
  expect(detailText).not.toContain('de:07334:');
  expect(leaked).toEqual([]);
});

test('3: Early-RT NJ 420 -13m renders (model plans ...) copy with non-contradictory fallback', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await openPlanner(page, {
    from: 'Nürnberg Hbf',
    to: 'München Hbf',
    date: '2026-12-27',
    time: '05:30',
    fastest: 'false',
  });

  // Click the NJ 420 -> ICE 49 connection
  const njRow = page.locator('[data-testid="itinerary-row"]').filter({ hasText: 'ICE 49' }).first();
  await expect(njRow).toBeVisible();
  await njRow.click();

  const txRow = page.locator('.itin-transfer-row').first();
  await expect(txRow).toBeVisible();
  const txText = (await txRow.textContent()) ?? '';
  expect(txText).toMatch(/(?:^|\D)[0-5]% (?:catch|· Alt)/);
  expect(txText).toContain('(model plans -2m)');
  const bodyText = (await page.locator('body').textContent()) ?? '';
  expect(bodyText).not.toMatch(/If \+1[2-9]\.\./);
  expect(leaked).toEqual([]);
});

test('4: Partially canceled itinerary strikes ONLY canceled leg with 0 boarding tips', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await openPlanner(page, {
    from: 'Schifferstadt',
    to: 'Bondorf (b Herrenberg)',
    date: '2026-12-27',
    time: '12:00',
    fastest: 'false',
  });

  const cancRow = page.locator('[data-testid="itinerary-row"].row-canceled').first();
  await expect(cancRow).toBeVisible();
  await cancRow.click();

  const legCards = page.locator('.itin-leg-card');
  await expect(legCards).toHaveCount(2);

  // Leg 0 (RE 1) is NOT canceled; Leg 1 (IC 87) IS canceled
  const leg0Canceled = await legCards.nth(0).locator('.is-canceled, .u-times-canceled, [class*="canceled"]').count();
  const leg1Text = (await legCards.nth(1).textContent()) ?? '';
  const leg1Struck = await legCards.nth(1).evaluate((el) => {
    const nodes = el.querySelectorAll('*');
    for (const n of nodes) {
      if (getComputedStyle(n).textDecorationLine.includes('line-through')) return true;
    }
    return false;
  });
  expect(leg0Canceled).toBe(0);
  expect(leg1Struck || leg1Text.toLowerCase().includes('cancel')).toBe(true);
  // Zero boarding-tip suggestions on canceled itinerary
  expect(await page.locator('[data-testid="boarding-suggestion"]').count()).toBe(0);
  expect(leaked).toEqual([]);
});

test('5: Hub walk override 7m -> 9m reduces catch_prob and Reset clears override', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await openPlanner(page, {
    from: 'Schifferstadt',
    to: 'Bondorf (b Herrenberg)',
    date: '2026-12-27',
    time: '08:30',
    fastest: 'false',
  });

  // Capture baseline 7m catch_prob for the 09:00 SCH -> MAN -> BON itinerary
  const baseRouteResp = await page.request.get(
    `${baseUrl}/api/route?${new URLSearchParams({
      from: 'Schifferstadt',
      to: 'Bondorf (b Herrenberg)',
      date: '2026-12-27',
      min_dep: '08:30',
      fastest: 'false',
    }).toString()}`
  );
  expect(baseRouteResp.ok()).toBe(true);
  const baseJson = await baseRouteResp.json();
  const findManIt = (doc: { itineraries?: Array<{ dep_min?: number; transfer_nodes?: Array<{ catch_prob?: number }> }> }) =>
    (doc.itineraries || []).find((it) => it.dep_min === 540 && (it.transfer_nodes?.length ?? 0) > 0);
  const baseCatchProb = findManIt(baseJson)?.transfer_nodes?.[0]?.catch_prob;
  expect(typeof baseCatchProb).toBe('number');

  // Open the 09:00 SCH -> MAN -> BON itinerary (7m default Mannheim walk)
  const manRow = page.locator('[data-testid="itinerary-row"]').filter({ hasText: '09:00' }).first();
  await expect(manRow).toBeVisible();
  await manRow.click();

  const walkChip = page.locator('button.walk-edit-chip[data-walk-edit-idx="0"]');
  await expect(walkChip).toBeVisible();
  await walkChip.click();

  const valEl = page.locator('.walk-step-val').first();
  await expect(valEl).toHaveText('7m');

  const incBtn = page.locator('button.walk-step-btn[aria-label^="Increase walk time"]').first();
  const routeResp9 = page.waitForResponse((r) => {
    const u = r.url();
    return u.includes('/api/route') && /(?:hub_walks=[^&]*(?:=|%3D)9(?:&|$))/.test(u);
  });
  await incBtn.click();
  await incBtn.click();
  const resp9 = await routeResp9;
  expect(resp9.status()).toBe(200);
  await expect(valEl).toHaveText('9m');

  // Verify active_hub_walks updated AND catch_prob decreased monotonically from 7m -> 9m
  const json9 = await resp9.json();
  expect(Object.keys(json9.active_hub_walks || {}).length).toBeGreaterThan(0);
  const overrideCatchProb = findManIt(json9)?.transfer_nodes?.[0]?.catch_prob;
  expect(typeof overrideCatchProb).toBe('number');
  expect(overrideCatchProb!).toBeLessThanOrEqual(baseCatchProb! + 1e-6);

  // Step back to 7m (default) -> override resets cleanly (URL param & stored hub_walks cleared)
  const decBtn = page.locator('button.walk-step-btn[aria-label^="Decrease walk time"]').first();
  await decBtn.click();
  await decBtn.click();
  await expect(valEl).toHaveText('7m');
  expect(page.url()).not.toContain('hub_walks=');
  await expect
    .poll(async () =>
      page.evaluate(() => {
        const raw = window.localStorage.getItem('resilient_rail_hub_walks_v1');
        return raw ? Object.keys(JSON.parse(raw)).length : 0;
      })
    )
    .toBe(0);
  expect(leaked).toEqual([]);
});

test('6: Later / Earlier non-destructive append & Arrive-by skips silent-refresh pagination', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await openPlanner(page, {
    from: 'Frankfurt(Main)Hbf',
    to: 'München Hbf',
    date: '2026-12-27',
    time: '10:00',
    fastest: 'false',
  });

  const rows = page.locator('[data-testid="itinerary-row"]');
  const initialIds = await rows.evaluateAll((els) => els.map((e) => e.getAttribute('data-dep-id')));
  expect(initialIds.length).toBeGreaterThan(0);

  // Click Later (may reveal already-loaded rows in-memory OR fetch next page) and verify non-destructive append
  const laterBtn = page.locator('#later-btn');
  await expect(laterBtn).toBeVisible();
  await laterBtn.click();
  await expect.poll(async () => rows.count()).toBeGreaterThan(initialIds.length);
  const afterLaterIds = await rows.evaluateAll((els) => els.map((e) => e.getAttribute('data-dep-id')));
  for (const id of initialIds) {
    expect(afterLaterIds).toContain(id);
  }

  // Click Earlier and verify row count increases while prior rows remain mounted
  const earlierBtn = page.locator('#earlier-btn');
  await expect(earlierBtn).toBeVisible();
  await earlierBtn.click();
  await expect.poll(async () => rows.count()).toBeGreaterThan(afterLaterIds.length);
  const afterEarlierIds = await rows.evaluateAll((els) => els.map((e) => e.getAttribute('data-dep-id')));
  for (const id of afterLaterIds) {
    expect(afterEarlierIds).toContain(id);
  }

  // Switch to Arrive by 15:00 -> assert /api/route carries deadline=, no Later/Earlier paging, no pagination cascade
  const routeCalls: string[] = [];
  page.on('request', (req) => {
    if (req.url().includes('/api/route')) routeCalls.push(req.url());
  });
  await page.goto(
    `${baseUrl}/?${new URLSearchParams({
      from: 'Frankfurt(Main)Hbf',
      to: 'München Hbf',
      date: '2026-12-27',
      time: '15:00',
      timeMode: 'arr',
    }).toString()}`,
    { waitUntil: 'domcontentloaded' }
  );
  await expect(rows.first()).toBeVisible();
  expect(routeCalls.length).toBe(1);
  expect(routeCalls[0]).toContain('deadline=' );
  expect(await page.locator('#later-btn').count()).toBe(0);
  expect(leaked).toEqual([]);
});

test('7: Midnight rollover 00:05 CET preserves coupled NJ 490 & NJ 40420 with valid Detail click', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  // Step server clock via POST /admin/test-clock to 2026-12-27T00:05:00+01:00
  const clkResp = await page.request.post(`${baseUrl}/admin/test-clock`, {
    data: { epoch: EPOCH_2026_12_27_0005_CET },
  });
  expect(clkResp.ok()).toBe(true);

  try {
    // Verify BOTH coupled overnight wings NJ 490 & NJ 40420 survive midnight on /api/departures & /api/trip
    const depsResp = await page.request.get(
      `${baseUrl}/api/departures?station=8000284&from_ts=${EPOCH_2026_12_27_0005_CET}&window_min=240&limit=50`
    );
    expect(depsResp.ok()).toBe(true);
    const depsJson = await depsResp.json();
    const depTripIds = (depsJson.departures || []).map((d: { trip_id?: string }) => d.trip_id);
    expect(depTripIds).toContain('T_S02_NJ490');
    expect(depTripIds).toContain('T_S02_NJ40420');

    const wingResp = await page.request.get(`${baseUrl}/api/trip?trip_id=T_S02_NJ40420&date=2026-12-27`);
    expect(wingResp.status()).toBe(200);

    // Also verify /api/trip for shunted NJ 490 serves post-shunt outgoing Gl. 4 at Nürnberg (not pre-shunt arr Gl. 5)
    const nj490TripResp = await page.request.get(`${baseUrl}/api/trip?trip_id=T_S02_NJ490&date=2026-12-27`);
    expect(nj490TripResp.status()).toBe(200);
    const nj490TripJson = await nj490TripResp.json();
    const nunStop = (nj490TripJson.stops || []).find((s: { station_name?: string }) =>
      (s.station_name || '').includes('Nürnberg')
    );
    expect(nunStop?.track).toBe('4');

    // Open Planner NUN -> HAM at 00:05: physical coupled wings dedup cleanly into NJ 490 + ICE 25
    await openPlanner(page, {
      from: 'Nürnberg Hbf',
      to: 'Hamburg Hbf',
      date: '2026-12-27',
      time: '00:05',
      fastest: 'false',
    });

    const rows = page.locator('[data-testid="itinerary-row"]');
    await expect(rows).toHaveCount(2);
    const listText = (await page.locator('body').textContent()) ?? '';
    expect(listText).toContain('NJ 490');
    expect(listText).toContain('01:42');

    // Click NJ 490 into Detail and verify zero /api/trip 404 and post-shunt Gl. 4 preserved!
    const failedTripReqs: number[] = [];
    page.on('response', (resp) => {
      if (resp.url().includes('/api/trip') && resp.status() >= 400) {
        failedTripReqs.push(resp.status());
      }
    });
    await rows.filter({ hasText: 'NJ 490' }).first().click();
    await expect(page.locator('.itin-leg-card').first()).toBeVisible();
    const detailText = (await page.locator('.itin-leg-card').first().textContent()) ?? '';
    expect(detailText).toContain('Gl. 4');
    expect(failedTripReqs).toEqual([]);
    expect(leaked).toEqual([]);
  } finally {
    // Restore frozen clock to 2026-12-27T07:30:00+01:00
    await page.request.post(`${baseUrl}/admin/test-clock`, { data: { epoch: EPOCH_2026_12_27_0730_CET } });
  }
});

test('8: Mobile viewport (375x812) Detail ledger has 0 overflow and 0 spine/text overlap', async ({ page }) => {
  const leaked = await enforceLocalhostOnly(page);
  await page.setViewportSize({ width: 375, height: 812 });
  await openPlanner(page, {
    from: 'Schifferstadt',
    to: 'Bondorf (b Herrenberg)',
    date: '2026-12-27',
    time: '08:30',
    fastest: 'false',
  });

  // Verify compact mobile search summary pill displays both stops + arrow before clicking into Detail
  const summaryRoute = page.locator('.search-summary-route');
  await expect(summaryRoute).toBeVisible();
  const summaryText = (await summaryRoute.textContent()) ?? '';
  expect(summaryText).toContain('Schifferstadt');
  expect(summaryText).toContain('→');
  expect(summaryText).toContain('Bondorf');

  // Open Detail View on 375px mobile viewport
  await page.locator('[data-testid="itinerary-row"]').first().click();
  await expect(page.locator('.itin-transfer-row').first()).toBeVisible();

  const metrics = await page.evaluate(() => {
    const docEl = document.documentElement;
    const overflow = docEl.scrollWidth - docEl.clientWidth;
    const spine = document.querySelector('.itin-transfer-row .itin-spine-col');
    const body = document.querySelector('.itin-transfer-row .itin-body');
    let overlapPx = 0;
    if (spine && body) {
      const sr = spine.getBoundingClientRect();
      const br = body.getBoundingClientRect();
      overlapPx = Math.max(0, sr.right - br.left);
    }
    return { overflow, overlapPx };
  });
  expect(metrics.overflow, `horizontal overflow ${metrics.overflow}px on 375px mobile`).toBeLessThanOrEqual(1);
  expect(metrics.overlapPx, `spine overlapped transfer text by ${metrics.overlapPx}px`).toBeLessThanOrEqual(1);
  expect(leaked).toEqual([]);
});
