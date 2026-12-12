import unittest
from pathlib import Path

from lib.test_config import TestConfigProcessor


class DdaFp8CoverageConfigTest(unittest.TestCase):
    def test_both_formats_on_one_gpu(self):
        config = Path(__file__).resolve().parents[1] / 'configs/mi455_dda_fp8_coverage.json'
        processor = TestConfigProcessor(str(config))
        suites = processor.parse_test_suites()
        self.assertEqual(len(suites), 1)
        suite = suites[0]
        self.assertTrue(suite['suite_details']['enabled'])
        self.assertEqual({test['test_filter'] for test in suite['tests']}, {
            'DdaVecElementAdd.Fp8E4m3MatchesCoreForAllPairs',
            'DdaVecElementAdd.Fp8E5m2MatchesCoreForAllPairs',
        })
        self.assertEqual(len(suite['tests']), 2)
        for test in suite['tests']:
            self.assertEqual(test['binary'], 'rccl-UnitTestsFixtures')
            self.assertEqual((test['num_nodes'], test['num_ranks'], test['num_gpus']), (1, 1, 1))
            self.assertEqual(test['timeout'], 180)
            environment = (processor.get_env_variables() | suite.get('env_variables', {})
                           | test.get('env_variables', {}))
            self.assertEqual(environment['UT_MIN_GPUS'], '1')
            self.assertEqual(environment['UT_MAX_GPUS'], '1')
            self.assertNotIn('NCCL_MNNVL_ENABLE', environment)


if __name__ == '__main__':
    unittest.main()
