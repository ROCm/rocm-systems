import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


class FabricReduceScatterCoverageConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Path(__file__).resolve().parents[1] / 'configs/mi455_fabric_reducescatter_coverage.json'
        cls.processor = TestConfigProcessor(str(config))
        cls.suites = cls.processor.parse_test_suites()

    def test_distinct_kernel_and_rank_lanes(self):
        self.assertEqual(len(self.suites), 7)
        layouts = set()
        for suite in self.suites:
            self.assertTrue(suite['suite_details']['enabled'])
            for test in suite['tests']:
                if test['binary'] == 'rccl-UnitTestsFixtures':
                    continue
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                self.assertEqual(test['num_nodes'], 1)
                self.assertEqual(test['num_gpus'], test['num_ranks'])
                self.assertIn(test['num_ranks'], (2, 4))
                self.assertEqual(test['binary'], 'rccl-UnitTestsMPI')
                self.assertEqual(test['timeout'], 300)
                lane = environment.get('RCCL_DDA_LL128_RS_PEER_MAX_BYTES', 'simple')
                self.assertIn(lane, ('0', '67108864', 'simple'))
                layouts.add((test['test_filter'], test['num_ranks'], lane))
        self.assertEqual(len(layouts), 50)
        for lane, expected in [('0', 20), ('67108864', 20), ('simple', 10)]:
            self.assertEqual(sum(layout[2] == lane for layout in layouts), expected)

    def test_device_fixtures_are_separate_from_mpi_layouts(self):
        fixtures = [test for suite in self.suites for test in suite['tests']
                    if test['binary'] == 'rccl-UnitTestsFixtures']
        self.assertEqual({test['test_filter'] for test in fixtures}, {
            'DdaReduceScatterFabricLL128PeerPar.*', 'DdaLL128PollWire.*',
            'DdaLL128ArchGeometry.*', 'DdaLL128FabricHelpers.*',
        })
        self.assertEqual(len(fixtures), 4)
        for test in fixtures:
            self.assertEqual(test['num_ranks'], 1)
            self.assertEqual(test['num_nodes'], 1)
            self.assertEqual(test['num_gpus'], 2)
            self.assertEqual(test['timeout'], 300)

    def test_strict_prerequisites_and_explicit_thresholds(self):
        for suite in self.suites:
            for test in suite['tests']:
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                for name in ('UT_DDA_FABRIC_REQUIRE_INIT', 'NCCL_MNNVL_ENABLE', 'NCCL_CUMEM_ENABLE'):
                    self.assertEqual(environment[name], '1')
                self.assertNotIn('NCCL_ALGO', environment)
                self.assertNotIn('NCCL_PROTO', environment)
                if environment.get('RCCL_DDA_LL128_RS_PEER_MAX_BYTES') == '67108864':
                    self.assertGreater(int(environment['RCCL_DDA_LL128_RS_PEER_MAX_BYTES']),
                                       int(environment['RCCL_DDA_LL128_THRESHOLD']))
                if test['test_filter'].startswith(('DdaFabric', 'DdaFp8MPI_Vmm')):
                    self.assertEqual(environment['RCCL_DDA_LL128'], '0')
                    self.assertEqual(environment['RCCL_DDA_LL128_THRESHOLD'], '0')
                else:
                    self.assertEqual(environment['RCCL_DDA_LL128'], '1')
                    self.assertEqual(environment['RCCL_DDA_LL128_THRESHOLD'], '16777216')
                if test['test_filter'] == 'DdaFp8MPI_Vmm.ReduceScatter':
                    self.assertEqual(environment['RCCL_DDA_LL'], '0')
                    self.assertEqual(environment['RCCL_DDA_LL_THRESHOLD'], '-1')


if __name__ == '__main__':
    unittest.main()
