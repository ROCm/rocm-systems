# Rocjitsu Simulation Performance Dashboard

React + Vite dashboard for browsing benchmark history and comparing runs, with MUI and ECharts.

[Live dashboard](https://rocm.github.io/rocm-systems/rocjitsu-dashboard/)

## Quick start

Use a Node.js version matching [package.json](package.json). From the repository root:

```bash
cd emulation/rocjitsu/website/dashboard
npm ci
npm run build -- --mode fixtures
npm run preview -- --mode fixtures
```

Open `http://localhost:4174`. This preview uses fictional test data, not production measurements.

## Documentation

- [Build and test](docs/build-and-test.md): setup, commands, and test execution.
- [Typography](docs/typography.md): shared font types, text sizes, and role selection.
- [Website and publication](docs/architecture-and-publication.md): source map, deployment, data fetching, publishing workflows, and immutability.
- [Benchmark recipes](docs/benchmark-recipes.md): v1/v2/v3 workload coverage and per-target default/single enablement.
- [Corpus run JSON](https://github.com/ROCm/rocjitsu-test-corpus/blob/develop/benchmarks/raw-run-schema.md): authoritative producer-owned format.
- [Test fixtures](tests/fixtures/README.md): fictional datasets and test cases.
- [Publishing setup](../handbook/README.md#verification-and-publishing): GitHub App credentials and Pages configuration.
