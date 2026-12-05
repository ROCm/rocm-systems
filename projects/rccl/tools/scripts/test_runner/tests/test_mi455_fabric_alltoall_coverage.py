import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


class FabricAllToAllCoverageConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Path(__file__).resolve().parents[1] / 'configs/mi455_fabric_alltoall_coverage.json'
        cls.processor = TestConfigProcessor(str(config))
        cls.suites = cls.processor.parse_test_suites()

    def test_layouts_and_unique_cases(self):
        self.assertEqual(len(self.suites), 2)
        layouts = set()
        for suite in self.suites:
            self.assertTrue(suite['suite_details']['enabled'])
            self.assertEqual(len(suite['tests']), 9)
            for test in suite['tests']:
                self.assertEqual(test['num_nodes'], 1)
                self.assertEqual(test['num_gpus'], test['num_ranks'])
                self.assertIn(test['num_ranks'], (2, 4))
                self.assertEqual(test['binary'], 'rccl-UnitTestsMPI')
                self.assertEqual(test['timeout'], 300)
                self.assertNotIn('ColumnsServeSeveralPeers', test['test_filter'])
                layouts.add((test['test_filter'], test['num_ranks']))
        self.assertEqual(len(layouts), 18)

    def test_strict_fabric_and_documented_selectors(self):
        for suite in self.suites:
            for test in suite['tests']:
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                for name in ('UT_DDA_FABRIC_REQUIRE_INIT', 'NCCL_MNNVL_ENABLE', 'NCCL_CUMEM_ENABLE'):
                    self.assertEqual(environment[name], '1')
                self.assertNotIn('RCCL_DDA_A2A_PUSH_PEER', environment)
                self.assertNotIn('NCCL_ALGO', environment)
                self.assertNotIn('NCCL_PROTO', environment)
                if test['test_filter'].endswith('AllToAllPull'):
                    self.assertEqual(environment['RCCL_DDA_A2A_PUSH'], '0')
                if 'Vector' in test['test_filter']:
                    self.assertEqual(environment['RCCL_DDA_A2A_TDM'], '0')

    def test_new_fixture_is_registered(self):
        rccl = Path(__file__).resolve().parents[4]
        categories = (rccl / 'test/test_categories_mpi.yaml').read_text()
        self.assertIn('"DdaFabricAllPeerBlockCap.*"', categories)

    def test_simple_cases_disable_the_explicit_ll128_threshold(self):
        for suite in self.suites:
            for test in suite['tests']:
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                simple = test['test_filter'].startswith(('DdaFabricSimple.', 'DdaFabricAllPeerBlockCap.'))
                self.assertEqual(environment['RCCL_DDA_LL128'], '0' if simple else '1')
                self.assertEqual(environment['RCCL_DDA_LL128_THRESHOLD'], '0' if simple else '4194304')


if __name__ == '__main__':
    unittest.main()
