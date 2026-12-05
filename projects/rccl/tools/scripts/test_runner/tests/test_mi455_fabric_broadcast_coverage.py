import re
import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


class FabricBroadcastCoverageConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runner = Path(__file__).resolve().parents[1]
        cls.processor = TestConfigProcessor(str(cls.runner / 'configs/mi455_fabric_broadcast_coverage.json'))
        cls.suites = cls.processor.parse_test_suites()

    def test_distinct_suite_and_rank_layouts(self):
        expected = {
            'DdaMPI_BroadcastLL128.*',
            'DdaMPI_BroadcastLL128TwoShot.*',
            'DdaMPI_BroadcastLL128DefaultFanOut.*',
            'DdaMPI_BroadcastTransition.*',
        }
        self.assertEqual(len(self.suites), 2)
        layouts = set()
        for suite in self.suites:
            self.assertTrue(suite['suite_details']['enabled'])
            self.assertEqual(len(suite['tests']), 4)
            self.assertEqual({test['test_filter'] for test in suite['tests']}, expected)
            for test in suite['tests']:
                self.assertEqual(test['num_nodes'], 1)
                self.assertEqual(test['num_gpus'], test['num_ranks'])
                self.assertIn(test['num_ranks'], (2, 4))
                self.assertEqual(test['binary'], 'rccl-UnitTestsMPI')
                self.assertEqual(test['timeout'], 300)
                layouts.add((test['test_filter'], test['num_ranks']))
        self.assertEqual(len(layouts), 8)

    def test_strict_fabric_and_fixture_specific_selectors(self):
        selectors = {
            'DdaMPI_BroadcastLL128.*': ('0', '4194304', '0'),
            'DdaMPI_BroadcastLL128TwoShot.*': ('0', '2097152', '1'),
            'DdaMPI_BroadcastLL128DefaultFanOut.*': ('0', '2097152', '0'),
            'DdaMPI_BroadcastTransition.*': ('262144', '4194304', '0'),
        }
        for suite in self.suites:
            for test in suite['tests']:
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                for name in ('UT_DDA_FABRIC_REQUIRE_INIT', 'NCCL_MNNVL_ENABLE', 'NCCL_CUMEM_ENABLE',
                             'RCCL_DDA_ENABLE', 'RCCL_DDA_BC', 'RCCL_DDA_LL', 'RCCL_DDA_LL128'):
                    self.assertEqual(environment[name], '1')
                self.assertEqual(environment['RCCL_DDA_BC_ALLOW_IPC'], '0')
                self.assertNotIn('NCCL_ALGO', environment)
                self.assertNotIn('NCCL_PROTO', environment)
                actual = tuple(environment[name] for name in ('RCCL_DDA_LL_THRESHOLD',
                               'RCCL_DDA_LL128_THRESHOLD', 'RCCL_DDA_LL128_BC_FANOUT'))
                self.assertEqual(actual, selectors[test['test_filter']])

    def test_filters_select_existing_cases(self):
        source = (self.runner.parents[2] / 'test/DdaBroadcastMPITests.cpp').read_text()
        expected = {'DdaMPI_BroadcastLL128': 5, 'DdaMPI_BroadcastLL128TwoShot': 4,
                    'DdaMPI_BroadcastLL128DefaultFanOut': 4, 'DdaMPI_BroadcastTransition': 3}
        for fixture, count in expected.items():
            cases = re.findall(r'TEST_F\(' + re.escape(fixture) + r',\s*(\w+)\)', source)
            self.assertEqual(len(cases), count, fixture)
            self.assertEqual(len(set(cases)), count, fixture)


if __name__ == '__main__':
    unittest.main()
