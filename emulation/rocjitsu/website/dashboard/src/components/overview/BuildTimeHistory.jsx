import { useMemo, useState } from 'react';
import { MenuItem, TextField, Typography, useTheme } from '@mui/material';
import { escapeHtml, formatFullDate, shortSha } from '../../utils/formatters';
import { isValidTimestamp } from '../../utils/timestamp';
import Chart from '../shared/Chart';
import SectionCard from '../shared/SectionCard';

export default function BuildTimeHistory({ runs }) {
  const theme = useTheme();
  const [selectedKey, setSelectedKey] = useState(null);
  const { groups, latestKey } = useMemo(() => {
    const groups = new Map();
    let latestKey = null;
    for (const run of runs) {
      if (!run.buildTime || !run.machineId || !isValidTimestamp(run.timestamp)) continue;
      const { recipe, clangVersion, cmakeVersion, ninjaVersion, parallelJobs, seconds } = run.buildTime;
      const setup = [recipe, run.machineId, clangVersion, cmakeVersion, `Ninja ${ninjaVersion}`, `${parallelJobs} jobs`];
      latestKey = JSON.stringify(setup);
      if (!groups.has(latestKey)) groups.set(latestKey, { label: setup.join(' · '), points: [] });
      groups.get(latestKey).points.push([Date.parse(run.timestamp), seconds, shortSha(run)]);
    }
    return { groups, latestKey };
  }, [runs]);
  if (!latestKey) return null;

  const key = groups.has(selectedKey) ? selectedKey : latestKey;
  const { label, points } = groups.get(key);
  const [, latestSeconds, latestSha] = points.at(-1);
  const option = {
    animation: false,
    grid: { top: 14, right: 16, bottom: 28, left: 54 },
    xAxis: { type: 'time' },
    yAxis: { type: 'value', scale: true, axisLabel: { formatter: '{value} s' } },
    tooltip: {
      trigger: 'item',
      formatter: ({ data: [time, seconds, sha] }) =>
        `${seconds.toFixed(2)} s · ${escapeHtml(sha)}<br>${escapeHtml(formatFullDate(new Date(time).toISOString()))}`,
    },
    series: [{ type: 'line', data: points, encode: { x: 0, y: 1 }, showSymbol: true, itemStyle: { color: theme.palette.primary.main } }],
  };

  return <SectionCard title="Clean host build time" subtitle="Develop history">
    {groups.size > 1 ? <TextField select size="small" label="Build setup" value={key} onChange={(event) => setSelectedKey(event.target.value)} sx={{ maxWidth: '100%' }}>
      {[...groups].map(([id, group]) => <MenuItem key={id} value={id} sx={{ whiteSpace: 'normal' }}>{group.label}</MenuItem>)}
    </TextField> : <Typography variant="body2" color="text.secondary">{label}</Typography>}
    <Typography variant="body2" sx={{ mt: 1 }}>Latest build: {latestSeconds.toFixed(2)} s · {latestSha}</Typography>
    <Chart option={option} height={210} ariaLabel="Clean host build time in seconds by run date" />
  </SectionCard>;
}
