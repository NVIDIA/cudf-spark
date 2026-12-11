# Copyright (c) 2026, NVIDIA CORPORATION.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'build'))

from shimpler_source_selectors import (derive_introductions, inheritance_mismatches,
                                      is_oss_target, parse_selector_line, range_matches,
                                      selector_membership, spark_numeric_version)


class SourceSelectorTest(unittest.TestCase):
    def setUp(self):
        self.graph = {'401': None, '402': '401', '402emr': '402',
                      '420': None, '500': '420'}

    def test_unknown_component_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unknown shim selector fields: iceberg'):
            parse_selector_line('{"spark":["402"],"carryForward":"none",'
                                '"iceberg":{"introduced":"19x"}}', self.graph)

    def test_exact_and_descendant_membership(self):
        descendants = parse_selector_line(
            '{"spark":["401","420"],"carryForward":"all"}', self.graph)
        exact = parse_selector_line(
            '{"spark":["402","402emr"],"carryForward":"none"}', self.graph)
        self.assertEqual(descendants.kind, 'descendants')
        self.assertEqual(descendants.targets, ('401', '420'))
        self.assertEqual(exact.kind, 'exact')
        self.assertEqual(exact.targets, ('402', '402emr'))

    def test_rejects_unknown_or_ambiguous_selectors(self):
        for line in ('{"spark":["999"],"carryForward":"none"}',
                     '{"spark":{"introduced":"401"}}',
                     '{"spark":{"only":"402"}}',
                     '{"spark":[],"carryForward":"all"}',
                     '{"spark":["401","401"],"carryForward":"all"}',
                     '{"spark":["401","420"]}',
                     '{"spark":["401"],"includeDescendantShims":1}',
                     '{"spark":"401","carryForward":"all"}',
                     '{"spark":"401"}'):
            with self.assertRaises(ValueError):
                parse_selector_line(line, self.graph)

    def test_candidate_introductions_match_contiguous_membership(self):
        exact = {'401', '402', '402emr'}
        self.assertEqual(derive_introductions(self.graph, exact), ('401',))
        self.assertEqual(inheritance_mismatches(self.graph, exact), ())

    def test_master_removal_is_not_silently_inherited(self):
        self.assertEqual(derive_introductions(self.graph, {'420'}), ('420',))
        self.assertEqual(inheritance_mismatches(self.graph, {'420'}), ('500',))

    def test_unknown_exact_target(self):
        with self.assertRaisesRegex(ValueError, 'Unknown exact-membership target 999'):
            derive_introductions(self.graph, {'999'})

    def test_unmapped_legacy_target_can_be_preserved_during_public_scan(self):
        selector = parse_selector_line(
            '{"spark":["330db"],"carryForward":"none"}', self.graph,
            {'330db'})
        self.assertEqual(selector.targets, ('330db',))
        with self.assertRaisesRegex(ValueError, 'Unknown Spark selector target 330db'):
            parse_selector_line('{"spark":["330db"],"carryForward":"all"}',
                                self.graph, {'330db'})
        with self.assertRaisesRegex(ValueError, 'Unknown Spark selector target 4O4'):
            parse_selector_line('{"spark":["4O4"],"carryForward":"none"}',
                                self.graph, {'330db'})

    def test_range_selector_parses_bounds_without_requiring_graph_targets(self):
        selector = parse_selector_line('{"minSpark":"330","ossOnly":true}', self.graph)
        self.assertEqual(selector.kind, 'range')
        self.assertEqual(selector.targets, ('330', None, True))
        bounded = parse_selector_line(
            '{"minSpark":"340","maxSpark":"420"}', self.graph)
        self.assertEqual(bounded.targets, ('340', '420', False))
        # Bounds are validated syntactically only: dropping 330 from the graph
        # must not break a minSpark=330 selector.
        without_330 = {'340': '334', '334': None, '420': None}
        dropped = parse_selector_line('{"minSpark":"330","ossOnly":true}',
                                      without_330)
        self.assertEqual(dropped.targets, ('330', None, True))

    def test_range_selector_rejects_invalid_entries(self):
        for line in ('{"minSpark":"330","spark":["340"],"carryForward":"none"}',
                     '{"maxSpark":"420","carryForward":"all"}',
                     '{"minSpark":"330","includeDescendantShims":true}',
                     '{"minSpark":"33"}',
                     '{"minSpark":"33a"}',
                     '{"minSpark":330}',
                     '{"minSpark":"340","maxSpark":"330"}',
                     '{"minSpark":null,"maxSpark":"420"}',
                     '{"minSpark":"330","ossOnly":"yes"}',
                     '{"minSpark":"330","unknown":1}',
                     '{"spark":["401"],"carryForward":"none","minSpark":"330"}'):
            with self.assertRaises(ValueError):
                parse_selector_line(line, self.graph)

    def test_range_selector_membership_and_matching(self):
        graph = {'330': None, '334': '330', '340': '334', '350': None,
                 '420': None, '421': '420', '400db173': None, '410db183': None}
        selector = parse_selector_line('{"minSpark":"330","ossOnly":true}', graph)
        self.assertEqual(selector_membership(graph, selector),
                         {'330', '334', '340', '350', '420', '421'})
        bounded = parse_selector_line(
            '{"minSpark":"340","maxSpark":"420","ossOnly":true}', graph)
        self.assertEqual(selector_membership(graph, bounded), {'340', '350', '420'})
        self.assertTrue(range_matches(selector, '421next'))
        self.assertFalse(range_matches(selector, '400db173'))
        self.assertFalse(range_matches(selector, '410db183'))
        self.assertFalse(range_matches(bounded, '421'))
        self.assertFalse(range_matches(bounded, '334'))

    def test_spark_numeric_version_and_oss_classification(self):
        self.assertEqual(spark_numeric_version('330'), (3, 3, 0))
        self.assertEqual(spark_numeric_version('421next'), (4, 2, 1))
        self.assertEqual(spark_numeric_version('400db173'), (4, 0, 0))
        self.assertTrue(is_oss_target('330'))
        self.assertTrue(is_oss_target('420'))
        self.assertTrue(is_oss_target('500'))
        self.assertTrue(is_oss_target('421next'))
        self.assertFalse(is_oss_target('400db173'))
        self.assertFalse(is_oss_target('410db183'))
        self.assertFalse(is_oss_target('402emr'))
        self.assertFalse(is_oss_target('403cdh'))
        self.assertFalse(is_oss_target('402emr9'))


if __name__ == '__main__':
    unittest.main()
