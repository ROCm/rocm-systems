import { parsePublishedJson } from './publishedJson.js';
import { DASHBOARD_SITE_CONFIG } from '../config/siteConfig.js';
import { CURRENT_RUN_SCHEMA_VERSION } from './runSchema.js';
import {
  RUN_FILE_PATTERN,
  validatePublishedManifest,
  validateDashboardSiteConfig,
  adaptPublishedDashboardData,
} from './dashboardDataAdapter.js';

function withReloadToken(url, reloadToken) {
  if (!reloadToken) return url;
  const reloadedUrl = new URL(url);
  reloadedUrl.searchParams.set('reload', reloadToken);
  return reloadedUrl;
}

// Each bundle and each run not yet bundled is one HTTP request. Browsers queue beyond their own
// per-host limit anyway, and an unbounded fan-out makes every request share the same slow ramp, so
// the loader keeps a fixed number of requests in flight and reports progress as they settle.
export const MAX_CONCURRENT_RUN_REQUESTS = 8;
const DEFAULT_REQUEST_TIMEOUT_MS = 20_000;
const DEFAULT_LOAD_TIMEOUT_MS = 60_000;
const DEFAULT_INDEX_RETRY_DELAYS_MS = [250, 750];
// One unavailable bundle or run fails the whole load, and GitHub Raw can reject a sizable fraction
// of requests with HTTP 503 throughout a load, so these files get more retries than the single index.
const DEFAULT_RUN_RETRY_DELAYS_MS = [250, 500, 1_000, 2_000, 4_000, 5_000, 5_000, 5_000];
const MAX_RETRY_DELAY_MS = 5_000;

const loadCancellation = Symbol('dashboard-load-cancellation');

class LoadCancelledError extends Error {
  constructor() {
    super('Dashboard data loading was cancelled');
    this.name = 'AbortError';
    this[loadCancellation] = true;
  }
}

export function isLoadCancelled(error) {
  return error?.[loadCancellation] === true;
}

function throwIfCancelled(signal) {
  if (signal?.aborted) throw new LoadCancelledError();
}

function dashboardDataError(code, message, cause) {
  const error = new Error(message, cause ? { cause } : undefined);
  error.dashboardDataErrorCode = code;
  return error;
}

function isRetryableStatus(status) {
  return status === 408 || status === 429 || status >= 500;
}

function retryAfterDelayMs(response) {
  const value = response.headers?.get?.('retry-after')?.trim();
  if (!value) return null;
  const seconds = Number(value);
  const delay = Number.isFinite(seconds)
    ? seconds * 1_000
    : Date.parse(value) - Date.now();
  if (!Number.isFinite(delay) || delay <= 0) return null;
  return Math.min(MAX_RETRY_DELAY_MS, delay);
}

function retryDelayMs(baseDelayMs, response, random) {
  const retryAfter = response ? retryAfterDelayMs(response) : null;
  if (retryAfter !== null) return retryAfter;
  return baseDelayMs * (0.5 + random());
}

async function waitForRetry(delayMs, signal) {
  throwIfCancelled(signal);
  if (!Number.isFinite(delayMs) || delayMs <= 0) return;
  await new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(new LoadCancelledError());
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, delayMs);
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

// Admits callers in arrival order while at most `limit` hold a slot.
function createRequestSlots(limit) {
  let free = Math.max(1, limit);
  const waiting = [];
  return {
    acquire() {
      if (free > 0) {
        free -= 1;
        return Promise.resolve();
      }
      return new Promise((resolve) => waiting.push(resolve));
    },
    release() {
      const next = waiting.shift();
      if (next) next();
      else free += 1;
    },
  };
}

// With `requestSlots`, the caller holds one slot for the whole call. The slot is given up
// while waiting to retry so other resources keep loading, and reacquired before the retry.
async function fetchJsonResource(url, {
  fetchImpl,
  signal,
  timeoutMs,
  cache,
  resourceType,
  retryDelaysMs,
  random,
  requestSlots = null,
}) {
  const pauseBeforeRetry = async (delayMs) => {
    requestSlots?.release();
    try {
      await waitForRetry(delayMs, signal);
    } finally {
      await requestSlots?.acquire();
    }
  };
  for (let attempt = 0; ; attempt += 1) {
    throwIfCancelled(signal);
    const controller = new AbortController();
    const forwardAbort = () => controller.abort();
    signal?.addEventListener('abort', forwardAbort, { once: true });
    let timedOut = false;
    const timer = Number.isFinite(timeoutMs) && timeoutMs > 0
      ? setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, timeoutMs)
      : null;
    let cleanedUp = false;
    const cleanup = () => {
      if (cleanedUp) return;
      cleanedUp = true;
      if (timer) clearTimeout(timer);
      signal?.removeEventListener('abort', forwardAbort);
    };
    let response;
    try {
      // A transient HTTP error can be cached too. Fetch a fresh response on retry.
      const requestCache = attempt > 0 && cache === 'force-cache' ? 'reload' : cache;
      response = await fetchImpl(String(url), {
        signal: controller.signal,
        ...(requestCache ? { cache: requestCache } : {}),
      });
    } catch (error) {
      cleanup();
      if (signal?.aborted) throw new LoadCancelledError();
      const failure = timedOut
        ? new Error(`Timed out after ${timeoutMs} ms loading ${resourceType} ${url}`, { cause: error })
        : error;
      if (attempt >= retryDelaysMs.length) {
        throw dashboardDataError(
          'unavailable',
          `Unable to reach ${resourceType} ${url}: ${failure.message}`,
          failure,
        );
      }
      await pauseBeforeRetry(retryDelayMs(retryDelaysMs[attempt], null, random));
      continue;
    }

    if (!response.ok) {
      const failure = new Error(
        `Unable to load ${resourceType} ${url} (${response.status} ${response.statusText})`,
      );
      if (!isRetryableStatus(response.status) || attempt >= retryDelaysMs.length) {
        cleanup();
        const code = response.status === 404
          && (resourceType === 'dashboard data index')
          ? 'missing'
          : isRetryableStatus(response.status)
            ? 'unavailable'
            : 'invalid';
        throw dashboardDataError(code, failure.message, failure);
      }
      cleanup();
      await pauseBeforeRetry(retryDelayMs(retryDelaysMs[attempt], response, random));
      continue;
    }
    const contentType = response.headers?.get?.('content-type');
    const normalizedContentType = contentType?.toLowerCase();
    if (
      normalizedContentType
      && !normalizedContentType.includes('json')
      && !normalizedContentType.startsWith('text/plain')
    ) {
      cleanup();
      if (resourceType === 'dashboard data index') {
        throw dashboardDataError('missing', 'No available test data');
      }
      throw dashboardDataError(
        'invalid',
        `Unable to parse ${resourceType} ${url} as JSON: received ${contentType}`,
      );
    }
    let body;
    try {
      body = await response.text();
    } catch (bodyError) {
      if (signal?.aborted) {
        cleanup();
        throw new LoadCancelledError();
      }
      const failure = timedOut
        ? new Error(
          `Timed out after ${timeoutMs} ms loading ${resourceType} ${url}`,
          { cause: bodyError },
        )
        : bodyError;
      if (attempt >= retryDelaysMs.length) {
        cleanup();
        throw dashboardDataError(
          'unavailable',
          `Unable to reach ${resourceType} ${url}: ${failure.message}`,
          failure,
        );
      }
      cleanup();
      await pauseBeforeRetry(retryDelayMs(retryDelaysMs[attempt], null, random));
      continue;
    }
    try {
      return parsePublishedJson(body);
    } catch (parseError) {
      if (signal?.aborted) throw new LoadCancelledError();
      if (timedOut) {
        const failure = new Error(
          `Timed out after ${timeoutMs} ms loading ${resourceType} ${url}`,
          { cause: parseError },
        );
        if (attempt >= retryDelaysMs.length) {
          throw dashboardDataError(
            'unavailable',
            `Unable to reach ${resourceType} ${url}: ${failure.message}`,
            failure,
          );
        }
        cleanup();
        await pauseBeforeRetry(retryDelayMs(retryDelaysMs[attempt], null, random));
        continue;
      }
      throw dashboardDataError(
        'invalid',
        `Unable to parse ${resourceType} ${url} as JSON: ${parseError.message}`,
        parseError,
      );
    } finally {
      cleanup();
    }
  }
}

export async function loadDashboardDataFiles({
  indexUrl,
  siteConfig = DASHBOARD_SITE_CONFIG,
  onManifest,
  onProgress,
  signal,
  fetch: fetchImpl = globalThis.fetch.bind(globalThis),
  concurrency = MAX_CONCURRENT_RUN_REQUESTS,
  requestTimeoutMs = DEFAULT_REQUEST_TIMEOUT_MS,
  loadTimeoutMs = DEFAULT_LOAD_TIMEOUT_MS,
  // Overrides the default index and run retry schedules.
  retryDelaysMs = null,
  random = Math.random,
  reloadAll = false,
  cacheGeneration = null,
  mutableData = false,
}) {
  const loadController = new AbortController();
  const forwardAbort = () => loadController.abort();
  if (signal?.aborted) forwardAbort();
  else signal?.addEventListener('abort', forwardAbort, { once: true });
  let loadTimedOut = false;
  const loadTimer = Number.isFinite(loadTimeoutMs) && loadTimeoutMs > 0
    ? setTimeout(() => {
      loadTimedOut = true;
      loadController.abort();
    }, loadTimeoutMs)
    : null;

  try {
  // The mutable index must revalidate on every load. Runs and bundles are immutable by
  // contract, so cached copies remain valid beyond the hosting service's freshness window. An
  // explicit reload changes every URL as well as bypassing the browser cache, which also bypasses
  // shared CDN entries that the browser cannot purge.
  const loadSignal = loadController.signal;
  const reloadToken = reloadAll ? Date.now().toString(36) : null;
  const activeCacheGeneration = reloadToken || cacheGeneration;
  const mutableRequest = {
    fetchImpl,
    signal: loadSignal,
    timeoutMs: requestTimeoutMs,
    retryDelaysMs: retryDelaysMs ?? DEFAULT_INDEX_RETRY_DELAYS_MS,
    random,
    cache: 'no-store',
  };
  validateDashboardSiteConfig(siteConfig);
  const index = await fetchJsonResource(withReloadToken(indexUrl, reloadToken), {
    ...mutableRequest,
    resourceType: 'dashboard data index',
  });
  validatePublishedManifest(index);
  const immutableBaseUrl = new URL('./', indexUrl);
  const immutableRequest = {
    fetchImpl,
    signal: loadSignal,
    timeoutMs: requestTimeoutMs,
    retryDelaysMs: retryDelaysMs ?? DEFAULT_RUN_RETRY_DELAYS_MS,
    random,
    // Only local mutable datasets bypass retained bodies. Production resources remain
    // immutable, and an explicit reload keeps its cache refresh/token behavior.
    cache: reloadAll ? 'reload' : mutableData ? 'no-store' : 'force-cache',
  };
  onManifest?.({ ...siteConfig, schemaVersion: CURRENT_RUN_SCHEMA_VERSION, generatedAt: index.generatedAt });

  const total = index.runFiles.length;
  let loaded = 0;
  onProgress?.({ loaded, total });

  // Bundles hold consecutive runs from the start of runFiles. Each later run is its own file.
  const resources = [];
  let firstUnbundledRun = 0;
  for (const { file, runCount } of index.bundles ?? []) {
    const runFiles = index.runFiles.slice(firstUnbundledRun, firstUnbundledRun + runCount);
    resources.push({ file, runFiles, bundled: true });
    firstUnbundledRun += runCount;
  }
  for (const runFile of index.runFiles.slice(firstUnbundledRun)) {
    resources.push({ file: runFile, runFiles: [runFile], bundled: false });
  }

  const requestSlots = createRequestSlots(concurrency);
  const resourceResults = await Promise.all(resources.map(async ({ file, runFiles, bundled }) => {
    const settle = (results) => {
      loaded += runFiles.length;
      onProgress?.({ loaded, total });
      return results;
    };
    if (!bundled && (typeof file !== 'string' || !RUN_FILE_PATTERN.test(file))) {
      return settle([{ run: null, error: new Error(`Invalid run filename: ${String(file)}`) }]);
    }
    let results;
    await requestSlots.acquire();
    try {
      const body = await fetchJsonResource(
        withReloadToken(new URL(file, immutableBaseUrl), activeCacheGeneration),
        {
        ...immutableRequest,
        resourceType: bundled ? 'run bundle' : 'run file',
        requestSlots,
        },
      );
      if (!bundled) {
        results = [{ run: body, error: null }];
      } else if (Array.isArray(body) && body.length === runFiles.length) {
        results = body.map((run) => ({ run, error: null }));
      } else {
        const error = dashboardDataError('invalid', `Run bundle ${file} must contain ${runFiles.length} runs`);
        results = runFiles.map(() => ({ run: null, error }));
      }
    } catch (error) {
      // Cancellation is a caller decision about the whole load, never one skippable run.
      if (isLoadCancelled(error)) throw error;
      results = runFiles.map(() => ({ run: null, error }));
    } finally {
      requestSlots.release();
    }
    return settle(results);
  }));
  const runResults = resourceResults.flat();

  throwIfCancelled(loadSignal);
  // The runs of one bundle share its error, so each unavailable file is reported once.
  const unavailableResources = [...new Set(runResults.map((result) => result.error))]
    .filter((error) => error?.dashboardDataErrorCode === 'unavailable');
  if (unavailableResources.length > 0) {
    throw dashboardDataError(
      'unavailable',
      `Unable to load ${unavailableResources.length} published data `
      + `${unavailableResources.length === 1 ? 'resource' : 'resources'}:\n`
      + unavailableResources.map((error) => `- ${error.message}`).join('\n'),
    );
  }

  return {
    ...adaptPublishedDashboardData({
    siteConfig,
    index,
    runs: runResults.map((result) => result.run),
    runErrors: runResults.map((result) => result.error),
    }),
    cacheGeneration: activeCacheGeneration,
  };
  } catch (error) {
    if (signal?.aborted) throw new LoadCancelledError();
    if (loadTimedOut && isLoadCancelled(error)) {
      throw new Error(`Timed out after ${loadTimeoutMs} ms loading dashboard data`, { cause: error });
    }
    throw error;
  } finally {
    // Terminal exits also cancel owned requests or retries still in flight.
    loadController.abort();
    if (loadTimer) clearTimeout(loadTimer);
    signal?.removeEventListener('abort', forwardAbort);
  }
}
