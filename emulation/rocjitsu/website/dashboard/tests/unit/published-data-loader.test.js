import { beforeEach, expect, test, vi } from 'vitest';
import {
  MAX_CONCURRENT_RUN_REQUESTS,
  isLoadCancelled,
  loadDashboardDataFiles,
} from '../../src/data/dashboardData.js';
import { createSyntheticDataset } from '../fixtures/syntheticDataset.js';

let dataset;

function jsonResponse(body) {
  return {
    ok: true,
    status: 200,
    statusText: 'OK',
    text: async () => JSON.stringify(body),
    json: async () => structuredClone(body),
  };
}

// A fetch double that records concurrency, request options, and per-URL behavior overrides.
function createFetchDouble({ delayMs = 0, behavior = () => null } = {}) {
  const state = { active: 0, peak: 0, urls: [], options: new Map() };
  const fetchImpl = async (url, options = {}) => {
    state.active += 1;
    state.peak = Math.max(state.peak, state.active);
    state.urls.push(url);
    state.options.set(url, options);
    try {
      const override = behavior(url, options);
      if (override) return await override;
      if (delayMs) await new Promise((resolve) => setTimeout(resolve, delayMs));
      const resourceUrl = new URL(url);
      resourceUrl.search = '';
      const body = dataset.bodies.get(resourceUrl.href);
      if (!body) return { ok: false, status: 404, statusText: 'Not Found', json: async () => ({}) };
      return jsonResponse(body);
    } finally {
      state.active -= 1;
    }
  };
  return { fetchImpl, state };
}

function loadSynthetic(fetchImpl, overrides = {}) {
  return loadDashboardDataFiles({
    indexUrl: dataset.indexUrl,
    fetch: fetchImpl,
    ...overrides,
  });
}

const dataUrl = (file) => `https://dashboard.test/data/${file}`;

// Publishes the first bundleCount * runsPerBundle synthetic runs in bundles and returns their URLs.
function bundleSynthetic(runsPerBundle, bundleCount) {
  const index = dataset.bodies.get(dataset.indexUrl);
  index.bundles = Array.from({ length: bundleCount }, (_, position) => {
    const file = `bundles/synthetic-${position}.json`;
    const members = dataset.runFiles.slice(position * runsPerBundle, (position + 1) * runsPerBundle);
    dataset.bodies.set(dataUrl(file), members.map((runFile) => dataset.bodies.get(dataUrl(runFile))));
    return { file, runCount: runsPerBundle };
  });
  return index.bundles.map(({ file }) => dataUrl(file));
}

test('rejects an unsupported run version after loading the unversioned manifest', async () => {
  dataset = createSyntheticDataset(2);
  const runUrl = `https://dashboard.test/data/${dataset.runFiles[0]}`;
  dataset.bodies.get(runUrl).schema_version = 99;
  const { fetchImpl, state } = createFetchDouble();
  const onManifest = vi.fn();
  await expect(loadSynthetic(fetchImpl, { onManifest })).rejects.toThrow(/schema.*99/i);
  expect(state.urls).toContain(runUrl);
  expect(state.urls.filter((url) => url.includes('/runs/'))).toHaveLength(2);
  expect(onManifest).toHaveBeenCalledTimes(1);
});

test('loads an empty snapshot without immutable requests and preserves its raw export envelope', async () => {
  dataset = createSyntheticDataset(0);
  const { fetchImpl, state } = createFetchDouble();
  const { data, sourceData } = await loadSynthetic(fetchImpl);
  expect(data.runs).toEqual([]);
  expect(data.allRuns).toEqual([]);
  expect(sourceData.index.runFiles).toEqual([]);
  expect(sourceData.index).not.toHaveProperty('schemaVersion');
  expect(state.urls).toHaveLength(1);
});

beforeEach(() => {
  dataset = createSyntheticDataset(500);
});

test('loads 500 runs in index order with at most eight run requests in flight', async () => {
  const { fetchImpl, state } = createFetchDouble({ delayMs: 1 });

  const { data } = await loadSynthetic(fetchImpl);

  expect(data.runs).toHaveLength(dataset.runCount);
  expect(data.runs.map((run) => run.runId)).toEqual(
    dataset.runFiles.map((runFile) => runFile.split('/').at(-1).replace(/\.json$/, '')),
  );
  expect(state.peak).toBeLessThanOrEqual(MAX_CONCURRENT_RUN_REQUESTS);
  expect(state.urls).toHaveLength(dataset.runCount + 1);
});

test('honors a caller-supplied concurrency limit', async () => {
  const { fetchImpl, state } = createFetchDouble({ delayMs: 1 });

  await loadSynthetic(fetchImpl, { concurrency: 3 });

  expect(state.peak).toBeLessThanOrEqual(3);
});

test('loads bundled runs and the remaining run files in index order', async () => {
  dataset = createSyntheticDataset(10);
  const bundleUrls = bundleSynthetic(4, 2);
  const progress = [];
  const { fetchImpl, state } = createFetchDouble();

  const { data, sourceData } = await loadSynthetic(fetchImpl, { onProgress: (value) => progress.push(value) });

  expect(state.urls).toEqual([dataset.indexUrl, ...bundleUrls, ...dataset.runFiles.slice(8).map(dataUrl)]);
  expect(state.options.get(bundleUrls[0]).cache).toBe('force-cache');
  expect(sourceData.runs.map((run) => run.publication.id)).toEqual(
    dataset.runFiles.map((runFile) => runFile.split('/').at(-1).replace(/\.json$/, '')),
  );
  expect(data.runs).toHaveLength(10);
  expect(progress.at(-1)).toEqual({ loaded: 10, total: 10 });
});

test('reports an unavailable bundle once rather than once per run', async () => {
  dataset = createSyntheticDataset(8);
  const [bundleUrl] = bundleSynthetic(8, 1);
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => (url === bundleUrl
      ? Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' })
      : null),
  });

  const failure = await loadSynthetic(fetchImpl, { retryDelaysMs: [0] }).catch((error) => error);

  expect(failure.message).toBe(
    `Unable to load 1 published data resource:\n- Unable to load run bundle ${bundleUrl} (503 Service Unavailable)`,
  );
  expect(state.urls.filter((url) => url === bundleUrl)).toHaveLength(2);
});

test('rejects a bundle that does not hold the runs the index assigns to it', async () => {
  dataset = createSyntheticDataset(8);
  const [bundleUrl] = bundleSynthetic(4, 1);
  dataset.bodies.get(bundleUrl).pop();
  const { fetchImpl, state } = createFetchDouble();

  const failure = await loadSynthetic(fetchImpl).catch((error) => error);

  expect(failure.message).toBe(
    'Unable to load dashboard runs:\n'
    + `- 4 runs from ${dataset.runFiles[0]}: Run bundle bundles/synthetic-0.json must contain 4 runs`,
  );
  expect(state.urls.filter((url) => url === bundleUrl)).toHaveLength(1);
});

test('rejects bundles that cover more runs than the index lists', async () => {
  dataset = createSyntheticDataset(2);
  dataset.bodies.get(dataset.indexUrl).bundles = [{ file: 'bundles/synthetic-0.json', runCount: 3 }];
  const { fetchImpl, state } = createFetchDouble();

  await expect(loadSynthetic(fetchImpl)).rejects.toThrow('Run bundles cover more runs than the index lists');
  expect(state.urls).toEqual([dataset.indexUrl]);
});

test('revalidates mutable documents and reuses cached immutable files', async () => {
  const { fetchImpl, state } = createFetchDouble();

  await loadSynthetic(fetchImpl);

  expect(state.options.get(dataset.indexUrl).cache).toBe('no-store');
  expect(state.options.get(`https://dashboard.test/data/${dataset.runFiles[0]}`).cache).toBe('force-cache');
  expect(state.urls.some((url) => url.includes('test-catalogs'))).toBe(false);
});

test('mutable fixture loads bypass retained run/catalog HTTP cache without changing URLs', async () => {
  dataset = createSyntheticDataset(2);
  const { fetchImpl, state } = createFetchDouble();
  await loadSynthetic(fetchImpl, { mutableData: true });
  expect(state.urls.every((url) => !new URL(url).search)).toBe(true);
  expect([...state.options.values()].every(({ cache }) => cache === 'no-store')).toBe(true);
});

test('mutable fixture mode preserves explicit reload and saved-generation semantics', async () => {
  dataset = createSyntheticDataset(2);
  const fresh = createFetchDouble();
  const { cacheGeneration } = await loadSynthetic(fresh.fetchImpl, { mutableData: true, reloadAll: true });
  expect(cacheGeneration).toBeTruthy();
  expect([...fresh.state.options].every(([url, options]) => options.cache === (url.includes('/index.json') ? 'no-store' : 'reload'))).toBe(true);
  expect(fresh.state.urls.every((url) => new URL(url).searchParams.get('reload') === cacheGeneration)).toBe(true);
  const next = createFetchDouble();
  await loadSynthetic(next.fetchImpl, { mutableData: true, cacheGeneration });
  expect([...next.state.options.values()].every(({ cache }) => cache === 'no-store')).toBe(true);
  expect(next.state.urls.filter((url) => !url.includes('/index.json')).every((url) => new URL(url).searchParams.get('reload') === cacheGeneration)).toBe(true);
});

test('reloads a fresh index before every file it names and saves a new cache generation', async () => {
  const freshRunFiles = dataset.runFiles.slice(-2);
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      const requestUrl = new URL(url);
      if (
        requestUrl.pathname.endsWith('/index.json')
        && requestUrl.searchParams.has('reload')
      ) {
        return jsonResponse({
          generatedAt: '2027-06-02T00:00:00.000Z',
          runFiles: freshRunFiles,
        });
      }
      return null;
    },
  });

  const { data, cacheGeneration } = await loadSynthetic(fetchImpl, { reloadAll: true });

  const requestUrls = state.urls.map((url) => new URL(url));
  const reloadTokens = new Set(requestUrls.map((url) => url.searchParams.get('reload')));
  const indexRequest = requestUrls.findIndex((url) => url.pathname.endsWith('/index.json'));
  const firstRunRequest = requestUrls.findIndex((url) => url.pathname.includes('/runs/'));

  expect(data.runs.map((run) => `${run.runId}.json`)).toEqual(
    freshRunFiles.map((runFile) => runFile.split('/').at(-1)),
  );
  expect(requestUrls.filter((url) => url.pathname.includes('/runs/')).map(
    (url) => url.pathname.replace('/data/', ''),
  )).toEqual(freshRunFiles);
  expect([...reloadTokens]).toHaveLength(1);
  expect([...reloadTokens][0]).toBeTruthy();
  expect(cacheGeneration).toBe([...reloadTokens][0]);
  expect(indexRequest).toBeGreaterThanOrEqual(0);
  expect(firstRunRequest).toBeGreaterThan(indexRequest);
  expect([...state.options].every(([url, options]) => (
    url.includes('/index.json')
      ? options.cache === 'no-store'
      : options.cache === 'reload'
  ))).toBe(true);
});

test('reuses a saved cache generation on the next normal load', async () => {
  dataset = createSyntheticDataset(2);
  const { fetchImpl, state } = createFetchDouble();

  await loadSynthetic(fetchImpl, { cacheGeneration: 'saved-generation' });

  const requestUrls = state.urls.map((url) => new URL(url));
  const mutableRequests = requestUrls.filter((url) => (
    url.pathname.endsWith('/index.json')
  ));
  const immutableRequests = requestUrls.filter((url) => !mutableRequests.includes(url));

  expect(mutableRequests.every((url) => !url.search)).toBe(true);
  expect(immutableRequests.every(
    (url) => url.searchParams.get('reload') === 'saved-generation',
  )).toBe(true);
  expect(immutableRequests.every(
    (url) => state.options.get(url.href).cache === 'force-cache',
  )).toBe(true);
});

test('retries transient HTTP failures before failing the load', async () => {
  let remainingFailures = 2;
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url !== dataset.indexUrl || remainingFailures === 0) return null;
      remainingFailures -= 1;
      return Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' });
    },
  });

  const { data } = await loadSynthetic(fetchImpl, { retryDelaysMs: [0, 0] });

  expect(data.runs).toHaveLength(dataset.runCount);
  expect(state.urls.filter((url) => url === dataset.indexUrl)).toHaveLength(3);
});

test('backs off and bypasses the cached response when a run returns 503 with Retry-After: 0', async () => {
  dataset = createSyntheticDataset(1);
  const runUrl = `https://dashboard.test/data/${dataset.runFiles[0]}`;
  const cacheModes = [];
  const { fetchImpl } = createFetchDouble({
    behavior: (url, { cache }) => {
      if (url !== runUrl) return null;
      cacheModes.push(cache);
      if (cacheModes.length > 1) return null;
      return {
        ok: false,
        status: 503,
        statusText: 'Service Unavailable',
        headers: { get: (name) => (name === 'retry-after' ? '0' : null) },
      };
    },
  });

  vi.useFakeTimers();
  try {
    const load = loadSynthetic(fetchImpl, { retryDelaysMs: [250], random: () => 0.5 });
    await vi.advanceTimersByTimeAsync(249);
    expect(cacheModes).toEqual(['force-cache']);
    await vi.advanceTimersByTimeAsync(1);
    const { data } = await load;
    expect(cacheModes).toEqual(['force-cache', 'reload']);
    expect(data.runs).toHaveLength(1);
  } finally {
    vi.useRealTimers();
  }
});

test('a run waiting to retry gives up its request slot', async () => {
  dataset = createSyntheticDataset(2);
  const [firstRun, secondRun] = dataset.runFiles.map((runFile) => `https://dashboard.test/data/${runFile}`);
  let firstRunAttempts = 0;
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url !== firstRun) return null;
      firstRunAttempts += 1;
      if (firstRunAttempts > 1) return null;
      return Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' });
    },
  });

  vi.useFakeTimers();
  try {
    const load = loadSynthetic(fetchImpl, { concurrency: 1, retryDelaysMs: [1_000], random: () => 0.5 });
    await vi.advanceTimersByTimeAsync(999);
    expect(state.urls).toEqual([dataset.indexUrl, firstRun, secondRun]);
    await vi.advanceTimersByTimeAsync(1);
    const { data } = await load;
    expect(state.urls).toEqual([dataset.indexUrl, firstRun, secondRun, firstRun]);
    expect(state.peak).toBe(1);
    expect(data.runs).toHaveLength(2);
  } finally {
    vi.useRealTimers();
  }
});

test('by default a run gets more retries than the index', async () => {
  dataset = createSyntheticDataset(1);
  const runUrl = `https://dashboard.test/data/${dataset.runFiles[0]}`;
  const unavailableAt = (target) => createFetchDouble({
    behavior: (url) => (url === target
      ? Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' })
      : null),
  });
  const index = unavailableAt(dataset.indexUrl);
  const run = unavailableAt(runUrl);

  vi.useFakeTimers();
  try {
    const failures = Promise.all([
      loadSynthetic(index.fetchImpl).catch((error) => error),
      loadSynthetic(run.fetchImpl).catch((error) => error),
    ]);
    await vi.advanceTimersByTimeAsync(40_000);
    const [indexFailure, runFailure] = await failures;
    expect(indexFailure.message).toBe(
      `Unable to load dashboard data index ${dataset.indexUrl} (503 Service Unavailable)`,
    );
    expect(runFailure.message).toContain(`Unable to load run file ${runUrl} (503 Service Unavailable)`);
    expect(index.state.urls).toEqual(Array(3).fill(dataset.indexUrl));
    expect(run.state.urls.filter((url) => url === runUrl)).toHaveLength(9);
  } finally {
    vi.useRealTimers();
  }
});

test('retries transient response-body failures before failing the load', async () => {
  let remainingFailures = 1;
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url !== dataset.indexUrl || remainingFailures === 0) return null;
      remainingFailures -= 1;
      return Promise.resolve({
        ok: true,
        status: 200,
        statusText: 'OK',
        text: async () => {
          throw new TypeError('The connection closed while reading the body');
        },
      });
    },
  });

  const { data } = await loadSynthetic(fetchImpl, { retryDelaysMs: [0] });

  expect(data.runs).toHaveLength(dataset.runCount);
  expect(state.urls.filter((url) => url === dataset.indexUrl)).toHaveLength(2);
});

test('honors a positive Retry-After without applying jitter', async () => {
  dataset = createSyntheticDataset(1);
  let failIndex = true;
  const random = vi.fn(() => {
    throw new Error('jitter should not be used');
  });
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url !== dataset.indexUrl || !failIndex) return null;
      failIndex = false;
      return Promise.resolve({
        ok: false,
        status: 429,
        statusText: 'Too Many Requests',
        headers: { get: (name) => (name === 'retry-after' ? '1' : null) },
      });
    },
  });

  vi.useFakeTimers();
  try {
    const load = loadSynthetic(fetchImpl, { retryDelaysMs: [250], random });
    await vi.advanceTimersByTimeAsync(999);
    expect(state.urls).toEqual([dataset.indexUrl]);
    await vi.advanceTimersByTimeAsync(1);
    const { data } = await load;
    expect(data.runs).toHaveLength(dataset.runCount);
    expect(random).not.toHaveBeenCalled();
  } finally {
    vi.useRealTimers();
  }
});

test('reports determinate progress for every run file exactly once', async () => {
  const { fetchImpl } = createFetchDouble();
  const updates = [];

  await loadSynthetic(fetchImpl, { onProgress: (update) => updates.push(update) });

  expect(updates[0]).toEqual({ loaded: 0, total: dataset.runCount });
  expect(updates).toHaveLength(dataset.runCount + 1);
  expect(updates.at(-1)).toEqual({ loaded: dataset.runCount, total: dataset.runCount });
  expect(updates.every((update, index) => update.loaded === index)).toBe(true);
});

test('fails closed when a run file times out', async () => {
  const stalledUrl = `https://dashboard.test/data/${dataset.runFiles[7]}`;
  const { fetchImpl } = createFetchDouble({
    behavior: (url, options) => (url === stalledUrl
      ? new Promise((_, reject) => {
        options.signal.addEventListener('abort', () => {
          const error = new Error('aborted');
          error.name = 'AbortError';
          reject(error);
        });
      })
      : null),
  });

  await expect(loadSynthetic(fetchImpl, {
    requestTimeoutMs: 30,
    retryDelaysMs: [],
  })).rejects.toThrow(
    new RegExp(`Timed out after 30 ms[\\s\\S]*${stalledUrl.replaceAll('/', '\\/')}`),
  );
});

test('keeps the request timeout active while reading a response body', async () => {
  const stalledUrl = `https://dashboard.test/data/${dataset.runFiles[7]}`;
  const { fetchImpl } = createFetchDouble({
    behavior: (url, options) => {
      if (url !== stalledUrl) return null;
      return Promise.resolve({
        ok: true,
        status: 200,
        statusText: 'OK',
        headers: { get: () => 'application/json' },
        text: () => new Promise((_, reject) => {
          options.signal.addEventListener('abort', () => {
            const error = new Error('body read aborted');
            error.name = 'AbortError';
            reject(error);
          });
        }),
      });
    },
  });

  await expect(loadSynthetic(fetchImpl, {
    requestTimeoutMs: 30,
    retryDelaysMs: [],
  })).rejects.toThrow(
    new RegExp(`Timed out after 30 ms[\\s\\S]*${stalledUrl.replaceAll('/', '\\/')}`),
  );
});

test('fails closed for an unrelated AbortError from one run file', async () => {
  const abortedUrl = `https://dashboard.test/data/${dataset.runFiles[7]}`;
  const { fetchImpl } = createFetchDouble({
    behavior: (url) => {
      if (url !== abortedUrl) return null;
      const error = new Error('The connection was aborted');
      error.name = 'AbortError';
      return Promise.reject(error);
    },
  });

  await expect(loadSynthetic(fetchImpl, { retryDelaysMs: [] })).rejects.toThrow(
    `Unable to reach run file ${abortedUrl}: The connection was aborted`,
  );
});

test('applies a deadline to the whole load and surfaces a retryable error', async () => {
  const { fetchImpl } = createFetchDouble({
    behavior: (url, options) => {
      if (!url.includes('/runs/')) return null;
      return new Promise((_, reject) => {
        options.signal.addEventListener('abort', () => {
          const error = new Error('aborted');
          error.name = 'AbortError';
          reject(error);
        });
      });
    },
  });

  const failure = await loadSynthetic(fetchImpl, {
    loadTimeoutMs: 30,
    requestTimeoutMs: 1_000,
  }).catch((error) => error);

  expect(isLoadCancelled(failure)).toBe(false);
  expect(failure).toHaveProperty('message', 'Timed out after 30 ms loading dashboard data');
});

test('keeps the whole-load deadline active while reading response bodies', async () => {
  const stalledUrl = `https://dashboard.test/data/${dataset.runFiles[7]}`;
  const { fetchImpl } = createFetchDouble({
    behavior: (url, options) => {
      if (url !== stalledUrl) return null;
      return Promise.resolve({
        ok: true,
        status: 200,
        statusText: 'OK',
        headers: { get: () => 'application/json' },
        text: () => new Promise((_, reject) => {
          options.signal.addEventListener('abort', () => {
            const error = new Error('body read aborted');
            error.name = 'AbortError';
            reject(error);
          });
        }),
      });
    },
  });

  const failure = await loadSynthetic(fetchImpl, {
    loadTimeoutMs: 30,
    requestTimeoutMs: 1_000,
  }).catch((error) => error);

  expect(isLoadCancelled(failure)).toBe(false);
  expect(failure).toHaveProperty('message', 'Timed out after 30 ms loading dashboard data');
});

test('does not retry missing or malformed immutable resources', async () => {
  const missingUrl = `https://dashboard.test/data/${dataset.runFiles[1]}`;
  const unparsableUrl = `https://dashboard.test/data/${dataset.runFiles[2]}`;
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url === missingUrl) return Promise.resolve({ ok: false, status: 404, statusText: 'Not Found' });
      if (url === unparsableUrl) {
        return Promise.resolve({
          ok: true,
          status: 200,
          statusText: 'OK',
          text: async () => '{ invalid json',
        });
      }
      return null;
    },
  });

  const error = await loadSynthetic(fetchImpl).catch((loadError) => loadError);

  expect(error.message).toContain(`Unable to load run file ${missingUrl} (404 Not Found)`);
  expect(error.message).toContain(
    `Unable to parse run file ${unparsableUrl} as JSON:`,
  );
  expect(state.urls.filter((url) => url === missingUrl)).toHaveLength(1);
  expect(state.urls.filter((url) => url === unparsableUrl)).toHaveLength(1);
});

test('an external abort cancels the whole load instead of skipping runs', async () => {
  const controller = new AbortController();
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url) => {
      if (url.includes('/runs/') && state.urls.length > 20) controller.abort();
      return null;
    },
  });

  const failure = await loadSynthetic(fetchImpl, { signal: controller.signal }).catch((error) => error);

  expect(isLoadCancelled(failure)).toBe(true);
  expect(state.urls.length).toBeLessThan(dataset.runCount);
});

test('a terminal progress callback failure cancels pending run requests without retrying', async () => {
  dataset = createSyntheticDataset(8);
  const controller = new AbortController();
  const signals = [];
  const settle = [];
  const failure = new Error('Progress owner failed');
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url, { signal }) => {
      if (!url.includes('/runs/') || url.endsWith(dataset.runFiles[0])) return null;
      signals.push(signal);
      return new Promise((resolve, reject) => {
        settle.push(() => resolve(jsonResponse(dataset.bodies.get(url))));
        signal.addEventListener('abort', () => reject(new TypeError('Request aborted')), { once: true });
      });
    },
  });
  try {
    const result = await loadSynthetic(fetchImpl, {
      signal: controller.signal, retryDelaysMs: [0],
      onProgress: ({ loaded }) => { if (loaded > 0) throw failure; },
    }).catch((error) => error);
    expect(result).toBe(failure);
    expect(signals).toHaveLength(7);
    expect(signals.every((signal) => signal.aborted)).toBe(true);
    controller.abort();
    await new Promise((resolve) => setTimeout(resolve, 0));
    expect(state.urls).toHaveLength(9);
    expect(state.active).toBe(0);
  } finally {
    settle.forEach((resolve) => resolve());
  }
});

test('a one-shot progress owner error escapes once and promptly aborts all owned run requests', async () => {
  dataset = createSyntheticDataset(8);
  const controller = new AbortController();
  const signals = [];
  const updates = [];
  const failure = new Error('One-shot progress owner failed');
  const deadline = new Error('Independent owner regression deadline');
  let thrown = false;
  let timer;
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url, { signal }) => {
      if (!url.includes('/runs/') || url.endsWith(dataset.runFiles[0])) return null;
      signals.push(signal);
      return new Promise((_, reject) => {
        signal.addEventListener('abort', () => reject(new TypeError('Owned request aborted')), { once: true });
      });
    },
  });
  const pending = loadSynthetic(fetchImpl, {
    signal: controller.signal, retryDelaysMs: [0], requestTimeoutMs: 5_000, loadTimeoutMs: 5_000,
    onProgress: (update) => {
      updates.push(update);
      if (update.loaded > 0 && !thrown) { thrown = true; throw failure; }
    },
  }).catch((error) => error);
  try {
    const result = await Promise.race([pending, new Promise((resolve) => { timer = setTimeout(() => resolve(deadline), 500); })]);
    await new Promise((resolve) => setTimeout(resolve, 0));
    console.info('one-shot-progress-owner', JSON.stringify({
      sameOwnerError: result === failure, independentDeadline: result === deadline,
      updates, signals: signals.length, abortedBeforeExternalCleanup: signals.filter((signal) => signal.aborted).length,
      externalAbortedBeforeCleanup: controller.signal.aborted, requests: state.urls.length, active: state.active,
    }));
    expect(result).toBe(failure);
    expect(updates).toEqual([{ loaded: 0, total: 8 }, { loaded: 1, total: 8 }]);
    expect(signals).toHaveLength(7);
    expect(signals.every((signal) => signal.aborted)).toBe(true);
    expect(controller.signal.aborted).toBe(false);
    expect(state.urls).toHaveLength(9);
    expect(state.active).toBe(0);
  } finally {
    clearTimeout(timer);
    controller.abort();
    await pending;
    await new Promise((resolve) => setTimeout(resolve, 0));
    console.info('one-shot-progress-cleanup', JSON.stringify({ active: state.active, requests: state.urls.length }));
  }
});

test('a failing index is fatal rather than a warning', async () => {
  const { fetchImpl } = createFetchDouble({
    behavior: (url) => (url === dataset.indexUrl
      ? Promise.resolve({ ok: false, status: 503, statusText: 'Service Unavailable' })
      : null),
  });

  await expect(loadSynthetic(fetchImpl, { retryDelaysMs: [] })).rejects.toThrow(
    `Unable to load dashboard data index ${dataset.indexUrl} (503 Service Unavailable)`,
  );
});

test('treats an HTML fallback for the data index as missing test data', async () => {
  const parseHtml = vi.fn();
  const { fetchImpl } = createFetchDouble({
    behavior: (url) => (url === dataset.indexUrl
      ? Promise.resolve({
        ok: true,
        status: 200,
        statusText: 'OK',
        headers: { get: () => 'text/html; charset=utf-8' },
        json: parseHtml,
      })
      : null),
  });

  await expect(loadSynthetic(fetchImpl)).rejects.toThrow('No available test data');
  expect(parseHtml).not.toHaveBeenCalled();
});

test('accepts JSON served as text/plain by a raw file host', async () => {
  const { fetchImpl } = createFetchDouble({
    behavior: (url) => {
      const body = dataset.bodies.get(url);
      if (!body) return null;
      return Promise.resolve({
        ...jsonResponse(body),
        headers: { get: () => 'text/plain; charset=utf-8' },
      });
    },
  });

  const { data } = await loadSynthetic(fetchImpl);

  expect(data.runs).toHaveLength(dataset.runCount);
});

test('matches the result an unbounded loader produces', async () => {
  const { fetchImpl } = createFetchDouble();

  const bounded = await loadSynthetic(fetchImpl, { concurrency: MAX_CONCURRENT_RUN_REQUESTS });
  const unbounded = await loadSynthetic(fetchImpl, { concurrency: dataset.runCount });

  expect(JSON.stringify(bounded.data)).toBe(JSON.stringify(unbounded.data));
});

test('cancels in-flight requests when the caller aborts', async () => {
  const controller = new AbortController();
  const abortedSignals = [];
  const { fetchImpl, state } = createFetchDouble({
    behavior: (url, options) => {
      if (!url.includes('/runs/')) return null;
      return new Promise((_, reject) => {
        options.signal.addEventListener('abort', () => {
          abortedSignals.push(url);
          const error = new Error('aborted');
          error.name = 'AbortError';
          reject(error);
        });
      });
    },
  });

  const pending = loadSynthetic(fetchImpl, { signal: controller.signal }).catch((error) => error);
  await vi.waitFor(() => expect(state.active).toBe(MAX_CONCURRENT_RUN_REQUESTS));
  controller.abort();

  expect(isLoadCancelled(await pending)).toBe(true);
  expect(abortedSignals).toHaveLength(MAX_CONCURRENT_RUN_REQUESTS);
});
