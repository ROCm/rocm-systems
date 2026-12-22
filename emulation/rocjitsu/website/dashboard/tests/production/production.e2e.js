import { fixtureRunPath } from '../fixtures/runPath.js';
import { readdir, readFile } from 'node:fs/promises';
import { expect, test } from '@playwright/test';
import { expectRunPicker } from '../e2e/helpers/runPicker.js';
import { createMaintainedPublication } from '../fixtures/maintainedDataset.js';
import { adaptPublishedDashboardData } from '../../src/data/dashboardDataAdapter.js';
import { downloadSource, installPublication, openDashboard, RAW_DATA_PREFIX, ready } from '../e2e/helpers/dashboard.js';

async function artifactFiles(directory, prefix = '') {
  const files = [];
  for (const entry of await readdir(directory, { withFileTypes: true })) {
    const relative = `${prefix}${entry.name}`;
    if (entry.isDirectory()) files.push(...await artifactFiles(new URL(`${entry.name}/`, directory), `${relative}/`));
    else files.push({ relative, url: new URL(entry.name, directory) });
  }
  return files;
}

test('production artifact contains application assets but no fictional publication or local data directory', async ({ request }) => {
  const files = await artifactFiles(new URL('../../dist/', import.meta.url));
  expect(files.some(({ relative }) => relative === 'index.html')).toBe(true);
  expect(files.some(({ relative }) => relative.startsWith('assets/') && relative.endsWith('.js'))).toBe(true);
  expect(files.filter(({ relative }) => /(^|\/)(data|fixtures|tests)\//.test(relative) || relative.endsWith('.json'))).toEqual([]);
  for (const file of files.filter(({ relative }) => /\.(html|js|map)$/.test(relative))) {
    expect(await readFile(file.url, 'utf8'), file.relative)
      .not.toMatch(/fictional-develop-\d|fictional-branch-\d|Fictional GEMM|fictional-current\.json/);
  }
  // A Vite SPA fallback may return HTML with 200; it must never return fixture JSON.
  const response = await request.get('/data/index.json');
  expect(response.headers()['content-type'] ?? '').not.toMatch(/json/i);
  expect(await response.text()).not.toContain('fictional');
});

test('production consumer reads deterministic intercepted maintained schema 1 at the published origin without fixture fallback', async ({ page }) => {
  const localDataRequests = [];
  page.on('request', (request) => {
    const url = new URL(request.url());
    if (url.origin === new URL(page.url()).origin && url.pathname.startsWith('/data/')) localDataRequests.push(url.href);
  });
  const { publication, requests } = await installPublication(page, { prefix: RAW_DATA_PREFIX });
  await openDashboard(page, '/?view=compare&compareCandidate=fictional-branch-01&compareBaseline=fictional-develop-20&targets=gfx950&modes=default');
  await expect(page.getByTestId('fixture-data-warning')).toHaveCount(0);
  await expectRunPicker(page, 'candidate-run', 'fictional-branch-01');
  await expectRunPicker(page, 'baseline-run', 'fictional-develop-20');
  await expect(page.getByRole('img', { name: 'Performance change by benchmark comparison chart' })).toBeVisible();
  expect(await downloadSource(page)).toEqual(publication);
  expect(requests.some((url) => new URL(url).pathname.endsWith('/metadata.json'))).toBe(false);
  expect(requests).toContain(`${RAW_DATA_PREFIX}index.json`);
  expect(requests.filter((url) => url.startsWith(`${RAW_DATA_PREFIX}runs/`))).toHaveLength(publication.runs.length);
  expect(requests.some((url) => url.startsWith(`${RAW_DATA_PREFIX}test-catalogs/`))).toBe(false);
  expect(localDataRequests).toEqual([]);
  // This is an origin/consumer boundary test, not evidence of a live maintained schema-1
  // publisher, live GitHub CORS headers, or Chromium's HTTP cache hit rate.
  await page.getByRole('button', { name: 'Reload all data' }).click();
  await ready(page);
  const generation = await page.evaluate(() => localStorage.getItem('rocjitsu-data-cache-generation'));
  expect(generation).toBeTruthy();
  const refreshed = requests.filter((url) => new URL(url).searchParams.has('reload'));
  expect(refreshed).toHaveLength(publication.runs.length + 1);
  expect(refreshed.every((url) => new URL(url).searchParams.get('reload') === generation)).toBe(true);
  expect(await downloadSource(page)).toEqual(publication);
});

test('production ships the shared wordmark and a dashboard favicon', async ({ page }) => {
  await installPublication(page, { prefix: RAW_DATA_PREFIX });
  await page.goto('/');
  const logo = page.getByRole('img', { name: 'rocjitsu', exact: true });
  await expect(logo).toBeVisible();
  await expect(logo).toHaveCSS('color-scheme', 'light');
  await page.getByRole('button', { name: 'Use dark theme' }).click();
  await expect(logo).toHaveCSS('color-scheme', 'dark');

  const icon = page.locator('link[rel="icon"]');
  for (const [url, source] of [
    [await logo.evaluate((img) => img.src), '../../../../docs/assets/rocjitsu.svg'],
    [await icon.evaluate((link) => link.href), '../../src/rocjitsu-perf.svg'],
  ]) {
    const response = await page.request.get(url);
    expect(await response.body()).toEqual(await readFile(new URL(source, import.meta.url)));
  }
});

test('production rejects unsupported run version 99 with generic no-data UI and no fixture substitution', async ({ page }) => {
  const publication = createMaintainedPublication();
  publication.runs[0].schema_version = 99;
  const { requests } = await installPublication(page, { prefix: RAW_DATA_PREFIX, publication });
  await page.goto('/');
  await expect(page.getByTestId('dashboard-data-error')).toContainText('No available test data');
  await expect(page.getByTestId('dashboard-data-error')).not.toContainText('requires migration');
  await expect(page.getByTestId('dashboard-data-error').getByRole('button', { name: 'Retry', exact: true })).toBeEnabled();
  await expect(page.getByRole('button', { name: 'Download JSON' })).toBeDisabled();
  await expect(page.getByRole('button', { name: 'Reload all data' })).toBeEnabled();
  await expect(page.getByTestId('fixture-data-warning')).toHaveCount(0);
  await expect(page.getByRole('main').getByRole('img')).toHaveCount(0);
  // The document preloads index.json; a no-store consumer fetch may request it
  // again. Assert the resource boundary, not an incidental preload hit count.
  expect(requests).toContain(`${RAW_DATA_PREFIX}index.json`);
  expect([...new Set(requests.filter((url) => url.startsWith(`${RAW_DATA_PREFIX}runs/`)))].sort())
    .toEqual(publication.index.runFiles.map((file) => `${RAW_DATA_PREFIX}${file}`).sort());
  await page.getByRole('tab', { name: 'Branch runs', exact: true }).click();
  await expect(page.getByRole('heading', { name: 'No published branch runs' })).toBeVisible();
  await expect(page.getByTestId('dashboard-data-error')).toBeVisible();
  await expect(page.getByTestId('branch-config-gfx1250-single')).toHaveCount(0);
});

test('a newer publication is available on reload without rebuilding the website or fetching metadata', async ({ page }) => {
  const dataRequests = [];
  page.on('request', (request) => {
    if (request.url().startsWith(RAW_DATA_PREFIX)) dataRequests.push(request.url());
  });
  const first = createMaintainedPublication();
  await installPublication(page, { prefix: RAW_DATA_PREFIX, publication: first });
  await openDashboard(page);
  expect(await downloadSource(page)).toEqual(first);

  const next = createMaintainedPublication();
  next.index.generatedAt = '2026-10-06T12:00:00.000Z';
  const run = structuredClone(next.runs[23]);
  run.publication.id = 'fictional-next-publication';
  run.provenance.rocjitsu.rocjitsu_commit_sha = 'b'.repeat(40);
  run.provenance.rocjitsu.rocjitsu_commit_timestamp = '2026-10-06T10:00:00.000Z';
  run.execution_summary.timestamp = '2026-10-06T11:00:00.000Z';
  next.runs.push(run);
  next.index.runFiles.push(fixtureRunPath(run));
  adaptPublishedDashboardData(next);
  await installPublication(page, { prefix: RAW_DATA_PREFIX, publication: next });
  await page.getByRole('button', { name: 'Reload all data' }).click();
  await ready(page);
  expect(await downloadSource(page)).toEqual(next);
  await expect(page.getByTestId('recent-runs-table').locator('tbody tr').first()).toHaveAttribute('data-run-id', run.publication.id);
  expect(dataRequests.some((url) => new URL(url).pathname.endsWith('/metadata.json'))).toBe(false);
});
