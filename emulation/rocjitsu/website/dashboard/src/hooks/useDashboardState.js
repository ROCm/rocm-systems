import { compareRunExecution } from '../data/runOrdering.js';
import { selectAutomaticReference } from '../data/branchSelectors.js';
import { isJsonObject, isJsonValue } from '../data/jsonValues.js';
import { THREAD_POLICIES } from '../data/runSchema.js';
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { DEFAULT_BENCHMARK_RANGE, DEFAULT_OVERVIEW_RANGE, historyRanges } from '../config/historyRanges.js';
import { dashboardPages } from '../config/dashboardPages.js';
import { MAX_BENCHMARK_CHARTS } from '../config/benchmarkGrid.js';

const FILTER_STORAGE_KEY = 'rocjitsu-dashboard-filters';
const BENCHMARK_STORAGE_KEY = 'rocjitsu-dashboard-benchmarks';
const pages = new Set(dashboardPages.map(({ id }) => id));
const ranges = new Set(historyRanges.map(({ id }) => id));
const filterKeys = ['targets', 'suites', 'modes'];
const comparisonUrlKeys = { targets: 'compareTargets', suites: 'compareSuites', modes: 'compareModes' };
const emptyBranchSelection = { branch: null, candidateId: null, referenceId: null, manual: false, target: null, mode: null, detail: false };

export function readDashboardRoute(href = globalThis.window?.location?.href ?? 'http://localhost/') {
  const errors = [];
  let params;
  try { params = new URL(href).searchParams; } catch {
    params = new URLSearchParams();
    errors.push('Invalid dashboard URL.');
  }
  const readScope = (names) => Object.fromEntries(filterKeys.map((key) => {
    const name = names[key];
    const values = params.getAll(name);
    let selection;
    if (!values.length) selection = null;
    else if (values.length === 1 && values[0] === '') selection = [];
    else if (values.some((value) => !value || (key === 'modes' && !THREAD_POLICIES.includes(value))) || new Set(values).size !== values.length) {
      selection = [];
      errors.push(`Invalid ${name} selection in this URL.`);
    } else selection = values;
    return [key, selection];
  }));
  const preferences = readScope(Object.fromEntries(filterKeys.map((key) => [key, key])));
  const comparisonPreferences = Object.values(comparisonUrlKeys).some((key) => params.has(key)) ? readScope(comparisonUrlKeys) : null;
  const field = (key, fallback, allowed) => {
    const values = params.getAll(key);
    if (!values.length) return fallback;
    const value = values[0];
    // Published attempt/branch identities have no scalar length bound. Keep
    // exact missing identities too; only duplicate/empty/enum values are invalid.
    if (values.length !== 1 || !value || (allowed && !allowed.has(value))) {
      errors.push(`Invalid ${key} selection in this URL.`);
      return fallback;
    }
    return value;
  };
  const route = {
    tab: field('view', 'overview', pages),
    historyRange: field('range', DEFAULT_OVERVIEW_RANGE, ranges),
    benchmarkRange: field('benchmarkRange', DEFAULT_BENCHMARK_RANGE, ranges),
    overviewCatalogId: field('catalog', null),
    preferences,
    comparisonPreferences,
    branchSelection: {
      ...emptyBranchSelection,
      branch: field('branch', null),
      candidateId: field('run', null),
      referenceId: field('reference', null),
      manual: field('manual', '0', new Set(['0', '1'])) === '1',
      target: field('target', null),
      mode: field('mode', null, new Set(THREAD_POLICIES)),
      detail: field('detail', '0', new Set(['0', '1'])) === '1',
    },
    comparisonCandidateId: field('compareCandidate', null),
    comparisonBaselineId: field('compareBaseline', null),
  };
  return { ...route, routeError: errors.join(' ') };
}

export function buildDashboardUrl(href, snapshot) {
  const url = new URL(href);
  const params = url.searchParams;
  const fields = {
    view: snapshot.tab,
    range: snapshot.historyRange,
    benchmarkRange: snapshot.benchmarkRange,
    catalog: snapshot.overviewCatalogId,
    branch: snapshot.branchSelection.branch,
    run: snapshot.branchSelection.candidateId,
    reference: snapshot.branchSelection.referenceId,
    manual: snapshot.branchSelection.manual ? '1' : null,
    target: snapshot.branchSelection.target,
    mode: snapshot.branchSelection.mode,
    detail: snapshot.branchSelection.detail ? '1' : null,
    compareCandidate: snapshot.comparisonCandidateId,
    compareBaseline: snapshot.comparisonBaselineId,
  };
  for (const [key, value] of Object.entries(fields)) {
    if (value == null) params.delete(key);
    else params.set(key, value);
  }
  for (const key of filterKeys) {
    for (const [name, scope] of [[key, snapshot.preferences], [comparisonUrlKeys[key], snapshot.comparisonPreferences]]) {
      params.delete(name);
      const values = scope?.[key];
      if (values != null) {
        if (!values.length) params.set(name, '');
        else values.forEach((value) => params.append(name, value));
      }
    }
  }
  return url.href;
}

function readFilters() {
  const preferences = { targets: null, suites: null, modes: null };
  try {
    const saved = JSON.parse(globalThis.window?.localStorage?.getItem(FILTER_STORAGE_KEY) ?? 'null');
    for (const key of Object.keys(preferences)) {
      if (Array.isArray(saved?.[key]) && saved[key].every((item) => typeof item === 'string' && item.length > 0 && (key !== 'modes' || THREAD_POLICIES.includes(item))) && new Set(saved[key]).size === saved[key].length) {
        preferences[key] = saved[key];
      }
    }
  } catch { /* Storage is optional, including when its getter throws. */ }
  return preferences;
}

function readBenchmarkSelection() {
  try {
    const saved = JSON.parse(globalThis.window?.localStorage?.getItem(BENCHMARK_STORAGE_KEY) ?? 'null');
    if (Array.isArray(saved) && saved.length <= MAX_BENCHMARK_CHARTS
      && saved.every((test) => test && ['id', 'name', 'suite'].every((key) => typeof test[key] === 'string' && test[key].trim())
        && (test.problem === undefined || isJsonObject(test.problem) && isJsonValue(test.problem)))
      && new Set(saved.map((test) => test.id)).size === saved.length) return saved;
  } catch { /* Storage is optional; missing/malformed preferences are unchosen. */ }
  return null;
}

function readInitialState() {
  const route = readDashboardRoute(globalThis.window?.location?.href ?? 'http://localhost/');
  const saved = readFilters();
  const preferences = Object.fromEntries(Object.keys(saved).map((key) => [key, route.preferences[key] ?? saved[key]]));
  return {
    ...route,
    preferences,
    comparisonPreferences: route.comparisonPreferences ?? (route.tab === 'compare' ? { ...preferences } : null),
  };
}

// Unchosen scope selects every option except opt-in suites.
const defaultOptions = (data, key) => (key === 'suites' ? data.defaultSuites ?? data.suites : data[key]);

// Copy defaults only once options arrive; never freeze empty bootstrap data.
function snapshotScope(data, preferences) {
  return Object.fromEntries(filterKeys.map((key) => [key,
    preferences[key] ?? (data[key]?.length ? [...defaultOptions(data, key)] : null),
  ]));
}

function selectFilters(data, preferences) {
  const modes = data.modes ?? [];
  return {
    targets: preferences.targets === null ? data.targets : preferences.targets.filter((target) => data.targets.includes(target)),
    suites: preferences.suites === null ? defaultOptions(data, 'suites') : preferences.suites.filter((suite) => data.suites.includes(suite)),
    modes: preferences.modes === null ? modes : preferences.modes.filter((mode) => modes.includes(mode)),
  };
}

function writeHistory(snapshot, method) {
  const browser = globalThis.window;
  if (!browser?.location?.href || !browser.history?.[method]) return;
  const href = buildDashboardUrl(browser.location.href, snapshot);
  if (href !== browser.location.href) browser.history[method](browser.history.state, '', href);
}

const resolveNext = (next, current) => typeof next === 'function' ? next(current) : next;

export function useDashboardState(data) {
  // One route snapshot makes branch/pair/scope transitions atomic. Null filters
  // stay uninitialized through bootstrap; [] always means an intentional empty.
  const [snapshot, setSnapshot] = useState(() => {
    const initial = readInitialState();
    return { ...initial, comparisonPreferences: initial.comparisonPreferences && snapshotScope(data, initial.comparisonPreferences) };
  });
  const snapshotRef = useRef(snapshot);
  const { preferences, comparisonPreferences, branchSelection, historyRange, benchmarkRange, overviewCatalogId, tab, comparisonBaselineId, comparisonCandidateId, routeError } = snapshot;
  // The shell and active page share these filters; only canonical preferences
  // are stored. Comparison scope remains an independent part of the URL snapshot.
  const activePreferences = tab === 'compare' ? comparisonPreferences ?? preferences : preferences;
  const filters = useMemo(() => selectFilters(data, activePreferences), [data, activePreferences]);

  // Resolve updates against the last event, not a stale render. History writes
  // are never inside React's functional state updater (StrictMode replays it).
  const updateRoute = useCallback((change, method = 'pushState') => {
    const next = change(snapshotRef.current);
    snapshotRef.current = next;
    setSnapshot(next);
    writeHistory(next, method);
  }, []);
  const setBranchSelection = useCallback((next) => updateRoute((current) => ({
    ...current,
    branchSelection: { ...current.branchSelection, ...resolveNext(next, current.branchSelection) },
  })), [updateRoute]);

  const openComparison = useCallback(({ candidateId, baselineId, target, mode, suites }) => updateRoute((current) => ({
    ...current,
    tab: 'compare',
    comparisonCandidateId: candidateId,
    comparisonBaselineId: baselineId,
    comparisonPreferences: {
      ...snapshotScope(data, current.comparisonPreferences ?? current.preferences),
      targets: [target],
      modes: [mode],
      ...(suites === undefined ? {} : { suites }),
    },
  })), [data, updateRoute]);

  const clearRouteError = useCallback(() => updateRoute((current) => ({ ...current, routeError: '' }), 'replaceState'), [updateRoute]);
  const setFilter = useCallback((key, next) => updateRoute((current) => {
    const field = current.tab === 'compare' ? 'comparisonPreferences' : 'preferences';
    const scope = current[field] ?? snapshotScope(data, current.preferences);
    return { ...current, [field]: { ...scope, [key]: resolveNext(next, selectFilters(data, scope)[key]) } };
  }, 'replaceState'), [data, updateRoute]);
  const setTargets = useCallback((next) => setFilter('targets', next), [setFilter]);
  const setSuites = useCallback((next) => setFilter('suites', next), [setFilter]);
  const setModes = useCallback((next) => setFilter('modes', next), [setFilter]);
  const setHistoryRange = useCallback((next) => updateRoute((current) => ({ ...current, historyRange: resolveNext(next, current.historyRange) }), 'replaceState'), [updateRoute]);
  const setBenchmarkRange = useCallback((next) => updateRoute((current) => ({ ...current, benchmarkRange: resolveNext(next, current.benchmarkRange) }), 'replaceState'), [updateRoute]);
  const setOverviewCatalogId = useCallback((next) => updateRoute((current) => ({ ...current, overviewCatalogId: resolveNext(next, current.overviewCatalogId) })), [updateRoute]);
  const setTab = useCallback((next) => updateRoute((current) => {
    const tab = resolveNext(next, current.tab);
    return { ...current, tab, comparisonPreferences: current.comparisonPreferences ?? (tab === 'compare' ? snapshotScope(data, current.preferences) : null) };
  }), [data, updateRoute]);
  const setComparisonBaselineId = useCallback((next) => updateRoute((current) => ({ ...current, comparisonBaselineId: resolveNext(next, current.comparisonBaselineId) })), [updateRoute]);
  const setComparisonCandidateId = useCallback((next) => updateRoute((current) => ({ ...current, comparisonCandidateId: resolveNext(next, current.comparisonCandidateId) })), [updateRoute]);
  const setComparisonPair = useCallback((next) => updateRoute((current) => {
    const pair = { candidateId: current.comparisonCandidateId, baselineId: current.comparisonBaselineId };
    const selected = { ...pair, ...resolveNext(next, pair) };
    return { ...current, comparisonCandidateId: selected.candidateId, comparisonBaselineId: selected.baselineId };
  }), [updateRoute]);
  useEffect(() => {
    const browser = globalThis.window;
    const restore = () => {
      const next = readDashboardRoute(browser.location.href);
      if (next.tab === 'compare' && !next.comparisonPreferences) next.comparisonPreferences = { ...next.preferences };
      snapshotRef.current = next;
      setSnapshot(next);
    };
    browser?.addEventListener?.('popstate', restore);
    // Capture initial stored choices in this history entry, so Back never reads
    // preferences saved by a later entry. Do not erase a malformed incoming URL.
    if (!snapshotRef.current.routeError) writeHistory(snapshotRef.current, 'replaceState');
    return () => browser?.removeEventListener?.('popstate', restore);
  }, []);
  useEffect(() => {
    if (routeError || !comparisonPreferences || !filterKeys.some((key) => comparisonPreferences[key] === null && data[key]?.length)) return;
    updateRoute((current) => ({ ...current, comparisonPreferences: snapshotScope(data, current.comparisonPreferences) }), 'replaceState');
  }, [data, comparisonPreferences, routeError, updateRoute]);
  // Run comparison opens with a usable pair: the newest attempt against the latest develop
  // attempt completed before it. Only when neither side is chosen and both exist; replaces history.
  useEffect(() => {
    if (tab !== 'compare' || routeError || comparisonCandidateId || comparisonBaselineId) return;
    const candidate = (data.allRuns ?? []).slice().sort(compareRunExecution).at(-1);
    const baseline = candidate ? selectAutomaticReference(data, candidate).run : null;
    if (candidate && baseline) updateRoute((current) => ({ ...current, comparisonCandidateId: candidate.runId, comparisonBaselineId: baseline.runId }), 'replaceState');
  }, [tab, data, routeError, comparisonCandidateId, comparisonBaselineId, updateRoute]);
  useEffect(() => {
    try { globalThis.window?.localStorage?.setItem(FILTER_STORAGE_KEY, JSON.stringify(preferences)); } catch { /* Storage is optional. */ }
  }, [preferences]);

  const [explorerRunIds, setExplorerRunIds] = useState([]);
  // Null is not yet chosen; [] is an explicitly empty grid. Keep full workload
  // definitions here so page/data unmounts cannot discard unavailable identity.
  const [selectedBenchmarks, setSelectedBenchmarks] = useState(readBenchmarkSelection);
  useEffect(() => {
    // Do not persist derived defaults (or empty bootstrap data) as a user choice.
    if (selectedBenchmarks === null) return;
    try { globalThis.window?.localStorage?.setItem(BENCHMARK_STORAGE_KEY, JSON.stringify(selectedBenchmarks)); } catch { /* In-memory choices still survive data reloads. */ }
  }, [selectedBenchmarks]);

  return {
    filters,
    ...filters,
    historyRange,
    benchmarkRange,
    setBenchmarkRange,
    overviewCatalogId,
    setOverviewCatalogId,
    tab,
    branchSelection,
    routeError,
    clearRouteError,
    comparisonBaselineId,
    comparisonCandidateId,
    explorerRunIds,
    selectedBenchmarks,
    setTargets,
    setSuites,
    setModes,
    setComparisonPair,
    setHistoryRange,
    setTab,
    setBranchSelection,
    openComparison,
    setComparisonBaselineId,
    setComparisonCandidateId,
    setExplorerRunIds,
    setSelectedBenchmarks,
  };
}
