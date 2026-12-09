"""Independent-review acceptance findings (2026-12-09): hermetic regressions."""
import unittest
from unittest.mock import patch

from canonical_identity import ModelResolution
from test_model_availability import FakeManager, question, row


def entity_question(model, workspace='w'):
    return f'In workspace {workspace}, what data are available for model {model}?'


class ConflictingModelIdsFailClosed(unittest.TestCase):
    """Finding 1: one raw modelName carried by two distinct modelIds."""

    ROWS = [
        row(modelName='M', modelId='101', scenario='s_first'),
        row(modelName='M', modelId='202', scenario='s_second'),
        row(modelName='OTHER', modelId='303', scenario='s_other'),
    ]

    def test_project_route_does_not_combine_two_model_ids(self):
        m = FakeManager(list(self.ROWS))
        answer = m.turn(question('scenarios', model='M'))
        meta = m.last_route_decision['availability']
        self.assertEqual(meta['status'], 'model_id_conflict')
        self.assertEqual(meta['options'], [])
        self.assertIsNone(meta['matched_rows'])
        for scenario in ('s_first', 's_second', 's_other'):
            self.assertNotIn(scenario, answer)
        self.assertIn('could not be established (model_id_conflict)', answer)

    def test_project_entity_route_does_not_combine_two_model_ids(self):
        m = FakeManager(list(self.ROWS))
        answer = m.turn(entity_question('M'))
        meta = m.last_route_decision['availability']
        self.assertEqual(meta['status'], 'model_id_conflict')
        self.assertIsNone(meta['finite_rows'])
        self.assertNotIn('Found', answer)

    def test_unique_model_id_still_resolves(self):
        m = FakeManager(list(self.ROWS))
        m.turn(question('scenarios', model='OTHER'))
        meta = m.last_route_decision['availability']
        self.assertEqual((meta['status'], meta['options']), ('ok', ['s_other']))


class ResolvedButEmptyNeverWidens(unittest.TestCase):
    """Finding 1: an empty resolved record set must not fall back to all rows."""

    def ghost(self, index, workspace, requested, **_):
        return ModelResolution('resolved', requested, workspace, 'GHOST', ('999',), 'exact_source_label')

    def test_project_and_project_entity(self):
        for text in (question('scenarios', model='M'), entity_question('M')):
            with self.subTest(text=text), patch('model_availability.resolve_model', self.ghost):
                m = FakeManager([row(modelName='M', modelId='1'), row(modelName='OTHER', modelId='2', scenario='leak')])
                answer = m.turn(text)
                meta = m.last_route_decision['availability']
                self.assertNotEqual(meta['status'], 'ok')
                self.assertEqual(meta['options'], [])
                self.assertNotIn('leak', answer)


if __name__ == '__main__':
    unittest.main()
