import { fontWeights } from '../../theme/typography';
import { useRef, useState } from 'react';
import ActionButton from '../shared/ActionButton';
import { Box, Paper, Typography } from '@mui/material';
import { selectConfigurationComparison } from '../../data/branchSelectors';
import CategoryTag from '../shared/CategoryTag';
import BranchRunSelector from './BranchRunSelector';
import ConfigurationMatrix from './ConfigurationMatrix';
import BenchmarkDifferences from './BenchmarkDifferences';
import BranchEnvironment from './BranchEnvironment';
import { configurationState, safeExternalUrl } from './branchPresentation';

export default function BranchDetail({ selection, candidate, reference, automatic, candidateOptions, runs, defaultSuites, onCandidate, onReference, onAutomatic, onBack, onConfiguration, onOpenComparison, headingRef }) {
  const differencesRef = useRef(null);
  const [selectedSuites, setSelectedSuites] = useState(null);
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState({ key: 'seconds', direction: 'desc' });
  const suiteOptions = [...new Set([...(candidate?.tests ?? []), ...(reference?.tests ?? [])].map((test) => test.suite).concat(selectedSuites ?? []))].sort();
  // As in the shared filters, plugin-only suites such as Race Detector start
  // unselected, so the initial comparison measures the plain emulator.
  const initialSuites = defaultSuites ? suiteOptions.filter((suite) => defaultSuites.includes(suite)) : suiteOptions;
  const suites = selectedSuites ?? initialSuites;
  const comparison = selectConfigurationComparison(candidate, reference, { target: selection.target, mode: selection.mode, suites, query });
  const summary = configurationState(candidate, reference, comparison, selection.target, selection.mode);
  return <Paper variant="outlined" component="section" id="branch-detail" className="branch-detail" aria-labelledby="branch-detail-heading" sx={{ minWidth: 0, p: '20px', overflowWrap: 'anywhere' }}>
    <ActionButton onClick={onBack} className="branch-back" sx={{ display: 'none', '@media (max-width:767px)': { display: 'inline-flex' }, minHeight: 44, mb: 1 }}>← Back to branches</ActionButton>
    <Box sx={{ pb: 2, mb: '20px', borderBottom: 1, borderColor: 'divider' }}>
      <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center' }}>
        <Typography id="branch-detail-heading" ref={headingRef} component="h2" variant="h6" tabIndex={-1} sx={{ fontWeight: fontWeights.emphasized, '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 4 } }}>{selection.branch}</Typography>
        {safeExternalUrl(candidate?.pullRequest?.url) ? <ActionButton component="a" href={candidate.pullRequest.url} target="_blank" rel="noopener noreferrer" sx={{ minHeight: 44 }}>PR #{candidate.pullRequest.number} ↗</ActionButton> : <Typography variant="caption" color="text.secondary">{candidate?.pullRequest ? `PR #${candidate.pullRequest.number} · link not provided` : 'No PR'}</Typography>}
      </Box>
      {candidate?.provenance?.commitMessage && <Typography variant="body2" color="text.secondary" sx={{ mt: '6px' }}>{candidate.provenance.commitMessage}</Typography>}
    </Box>
    <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', sm: 'repeat(2, minmax(0, 1fr))' }, gap: '14px', mt: '10px' }}>
      <BranchRunSelector label="Candidate" options={candidateOptions} value={candidate} selectedId={selection.candidateId} onChange={onCandidate} />
      <BranchRunSelector label="Reference" options={runs} value={reference} selectedId={selection.referenceId} onChange={onReference} />
    </Box>
    {!candidate && <Typography variant="body2" sx={{ mb: 2 }}>Selected candidate is not in the current published data. Its exact identity is retained; choose another published attempt above.</Typography>}
    {(selection.manual || !reference || reference.runId !== automatic.run?.runId) && <Typography variant="body2" color="text.secondary" data-testid="branch-reference-reason" sx={{ mt: '12px' }}>
      {selection.referenceId && !reference ? 'Saved reference attempt is unavailable. Its exact identity is retained; choose a published reference above.' : selection.manual ? 'Manual reference · any published attempt; only matching target, thread policy and completed workloads are compared.' : reference && reference.runId !== automatic.run?.runId ? 'Saved automatic reference attempt retained. Only matching completed workloads are compared.' : automatic.description}
    </Typography>}
    {selection.manual && <ActionButton onClick={onAutomatic} sx={{ minHeight: 44 }}>Restore automatic base</ActionButton>}
    <ConfigurationMatrix runs={runs} candidate={candidate} reference={reference} selection={selection} suites={suites} query={query} onSelect={(target, mode) => {
      onConfiguration(target, mode);
      differencesRef.current?.focus({ preventScroll: true });
    }} />
    <Box ref={differencesRef} id="branch-benchmark-differences" role="region" tabIndex={-1} aria-labelledby="branch-differences-heading" sx={{ mt: '20px', pt: 2, borderTop: 1, borderColor: 'divider', '&:focus-visible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: 4 } }}>
      <Box sx={{ display: 'flex', gap: 1, justifyContent: 'space-between', flexWrap: 'wrap', alignItems: 'center' }}>
        <Typography id="branch-differences-heading" component="h3" variant="h2">Benchmark differences</Typography>
        <Box data-testid="branch-selected-configuration" sx={{ display: 'flex', gap: '4px' }}><CategoryTag kind="target" label={selection.target} /><CategoryTag kind="mode" label={selection.mode} /></Box>
      </Box>
      <BenchmarkDifferences comparison={comparison} summary={summary} candidate={candidate} reference={reference} selection={selection} suites={suites} suiteOptions={suiteOptions} initialSuites={initialSuites} query={query} sort={sort}
        onSuites={setSelectedSuites} onQuery={setQuery} onSort={setSort} onClear={() => { setSelectedSuites(null); setQuery(''); }} onOpenComparison={onOpenComparison}>
        <BranchEnvironment candidate={candidate} reference={reference} selection={selection} />
      </BenchmarkDifferences>
    </Box>
  </Paper>;
}
