import unittest
from pathlib import Path

import yaml

from lib.test_config import TestConfigProcessor


class FabricAllToAllCoverageConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = Path(__file__).resolve().parents[1] / 'configs/mi455_fabric_alltoall_coverage.json'
        cls.processor = TestConfigProcessor(str(config))
        cls.suites = cls.processor.parse_test_suites()
        cls.mpi_suites = [suite for suite in cls.suites
                          if suite['tests'][0]['binary'] == 'rccl-UnitTestsMPI']

    def test_layouts_and_unique_cases(self):
        self.assertEqual(len(self.suites), 3)
        self.assertEqual(len(self.mpi_suites), 2)
        layouts = set()
        for suite in self.mpi_suites:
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
        categories = yaml.safe_load((rccl / 'test/test_categories_mpi.yaml').read_text())['test_categories']
        self.assertIn('DdaFabricAllPeerBlockCap.AllToAllTdmPush', categories['standard']['test_patterns'])
        self.assertNotIn('DdaFabricAllPeerBlockCap.*', categories['standard']['test_patterns'])
        vector = categories['standard_env_dda_a2a_push_vector']
        self.assertIn('DdaFabricAllPeerBlockCap.AllToAllVectorPush', vector['test_patterns'])
        self.assertIn('RCCL_DDA_A2A_TDM=0', vector['env_variables'])

    def test_abort_fixture_is_discovered_by_ctest(self):
        rccl = Path(__file__).resolve().parents[4]
        categories = yaml.safe_load((rccl / 'test/test_categories_fixtures.yaml').read_text())['test_categories']
        for tier in ('standard', 'comprehensive', 'full'):
            self.assertEqual(categories[tier]['test_patterns'].count('DdaAllToAllFabricAbort.*'), 1)

    def test_simple_cases_disable_the_explicit_ll128_threshold(self):
        for suite in self.mpi_suites:
            for test in suite['tests']:
                environment = (self.processor.get_env_variables() | suite.get('env_variables', {})
                               | test.get('env_variables', {}))
                simple = test['test_filter'].startswith(('DdaFabricSimple.', 'DdaFabricAllPeerBlockCap.'))
                self.assertEqual(environment['RCCL_DDA_LL128'], '0' if simple else '1')
                self.assertEqual(environment['RCCL_DDA_LL128_THRESHOLD'], '0' if simple else '4194304')

    def test_abort_fixture_is_separate_and_bounded(self):
        fixtures = [test for suite in self.suites for test in suite['tests']
                    if test['binary'] == 'rccl-UnitTestsFixtures']
        self.assertEqual(len(fixtures), 1)
        fixture = fixtures[0]
        self.assertEqual(fixture['test_filter'], 'DdaAllToAllFabricAbort.*')
        self.assertEqual(fixture['num_ranks'], 1)
        self.assertEqual(fixture['num_nodes'], 1)
        self.assertEqual(fixture['num_gpus'], 2)
        self.assertEqual(fixture['timeout'], 300)
        rccl = Path(__file__).resolve().parents[4]
        self.assertIn('device/DdaAllToAllFabricAbortTests.cpp', (rccl / 'test/CMakeLists.txt').read_text())
        source = (rccl / 'test/device/DdaAllToAllFabricAbortTests.cpp').read_text()
        self.assertEqual(source.count('TEST_F(DdaAllToAllFabricAbort,'), 4)


if __name__ == '__main__':
    unittest.main()
