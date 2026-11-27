"""Regression tests for official RoboWorld HA-VLN 2.0 offline scoring."""
import json
import tempfile
from pathlib import Path
import unittest

from havln_agent.competition_scoring import (
    EXPECTED_EPISODES, HUMAN_BETA, aggregate_episodes, official_formula,
    summarize_run, summarize_split, published_reference_collision_count,
)
from havln_agent.replay_server import (
    ReplaySource, _load_scoring_report, _split_for_episode,
    _capture_only_scoring_report)


class FormulaTests(unittest.TestCase):
    def test_exact_official_equation(self):
        sr, ne, cr, tcr = 0.180, 6.223, 0.623, 13.726
        result = official_formula(sr, ne, cr, tcr)
        nav = .80 * sr + .20 * 3/(3+ne)
        social = .75*(1-cr) + .25/(1+tcr)
        self.assertAlmostEqual(result['navigation'], nav, places=12)
        self.assertAlmostEqual(result['social'], social, places=12)
        self.assertAlmostEqual(result['score'], 100*nav*(.70+.30*social), places=12)
        # Published baseline metrics are rounded; a recomputation based on
        # these rounded values need not equal the official full-precision score.
        self.assertAlmostEqual(result['score'], 16.513612034321422, places=8)

    def test_perfect_episode_aggregate(self):
        result = official_formula(1, 0, 0, 0)
        self.assertEqual(result['score'], 100)
        self.assertEqual(result['navigation'], 1)
        self.assertEqual(result['social'], 1)

    def test_reject_non_finite_and_wrong_types(self):
        for value in (float('nan'), float('inf'), -1, True, '0.2', None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                official_formula(value, 3, .5, 2)
        with self.assertRaises(ValueError):
            official_formula(1.01, 0, 0, 0)

    def test_aggregate_before_nonlinear_composite(self):
        rows = [
            dict(episode_id='1', navigation_error_m=0, success=True,
                 adjusted_collision_count=0, human_influenced=True),
            dict(episode_id='2', navigation_error_m=6, success=False,
                 adjusted_collision_count=0, human_influenced=True),
        ]
        aggregate, result, scope = aggregate_episodes(rows, 'val_seen')
        self.assertEqual(scope, 'measured_human_influenced_episodes')
        self.assertEqual(aggregate['NE'], 3)
        self.assertEqual(aggregate['SR'], .5)
        self.assertEqual(aggregate['CR'], 0)
        self.assertEqual(aggregate['TCR'], 0)
        self.assertAlmostEqual(aggregate['score'], official_formula(.5,3,0,0)['score'])

    def test_adjusted_human_collisions_and_beta(self):
        rows = [
            dict(episode_id='5', distance_to_goal_m=1.5, success=1,
                 collisions_count=5, reference_collision_count=3),
            dict(episode_id='6', distance_to_goal_m=6, success=0,
                 collisions_count=1, reference_collision_count=2),
        ]
        aggregate, details, mode = aggregate_episodes(rows, 'val_seen')
        self.assertEqual(mode,'official_split_beta_scaled_to_sample')
        self.assertEqual(details[0]['TCR'],2)
        self.assertEqual(details[0]['SR'],0)
        self.assertEqual(details[1]['TCR'],0)
        self.assertAlmostEqual(aggregate['CR'],1/(2*HUMAN_BETA['val_seen']))
        self.assertEqual(aggregate['TCR'],1)
        self.assertAlmostEqual(aggregate['NE'],3.75)

    def test_official_simulator_shaped_episode_record(self):
        row=dict(episode_id='11', distance_to_goal=2.5, success=1.0,
                 collisions=dict(count=3), expected_collisions=2)
        metrics, details, _=aggregate_episodes([row], 'val_seen')
        self.assertEqual(details[0]['TCR'], 1)
        self.assertEqual(details[0]['SR'], 0,
                         'A visually near goal is not collision-free success')
        self.assertEqual(metrics['NE'], 2.5)

    def test_duplicate_episodes_rejected(self):
        row=dict(episode_id='a',navigation_error_m=0,success=1,
                 adjusted_collision_count=0)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            aggregate_episodes([row,row],'val_seen')


class ReportTests(unittest.TestCase):
    def test_published_validation_reference_lookup_and_private_test(self):
        self.assertEqual(published_reference_collision_count('val_seen', 548), 1)
        self.assertEqual(published_reference_collision_count('val_seen', 571), 0)
        self.assertEqual(published_reference_collision_count('val_unseen', 310), 2)
        self.assertIsNone(published_reference_collision_count('test', 548))
        self.assertIsNone(published_reference_collision_count('val_seen', 90000))

    def test_reconstruct_20261119_live_batch_from_published_references(self):
        # Real recorded Habitat values from codex-p1-random-3, not model output.
        samples = [
            ('136', 1.512451113314325, True, 0),
            ('310', 2.0720264297459865, True, 3),
            ('324', 2.2035441260170767, True, 6),
            ('518', 3.1361273308452273, False, 0),
            ('548', 0.7642165338260678, True, 5),
            ('562', 1.1070478380604385, True, 0),
            ('571', 0.4060785078970203, True, 1),
            ('729', 3.480994263865456, False, 1),
        ]
        report = dict(source='actual_live_habitat_measurements',
                      requested_episodes=8, captured_complete=8,
                      fully_scored_episodes=0,
                      scope='diagnostic_subset_or_missing_truth',
                      observed_episodes=[
                          dict(episode_id=i, complete=True,
                               recorded_actions=20,
                               navigation_error_m=ne, success=ok,
                               collisions_count=collisions,
                               reference_collision_count=None)
                          for i, ne, ok, collisions in samples
                      ])
        result = summarize_split('val_seen',
                                 [sample[0] for sample in samples],
                                 report, 'score_metrics.json')
        self.assertEqual(result['status'], 'scored')
        self.assertEqual(result['fully_scored_episodes'], 8)
        self.assertEqual(result['evaluated_episodes'], 8)
        self.assertEqual(result['reconstructed_from_observed_episodes'], 8)
        self.assertEqual(result['metrics']['SR'], .25)
        self.assertAlmostEqual(result['metrics']['NE'], 1.8353107679464495)
        self.assertAlmostEqual(result['metrics']['CR'], 0.7129765395894428)
        self.assertEqual(result['metrics']['TCR'], 1.875)
        self.assertAlmostEqual(result['score'], 25.624510185446173)
        self.assertEqual(result['observed_episodes']['548']['reference_collision_count'], 1)
        self.assertEqual(result['per_episode']['548']['TCR'], 4)
        self.assertNotIn('adjusted_collision_count',
                         report['observed_episodes'][0])
        self.assertFalse(result['authoritative'])
        self.assertFalse(result['missing_or_partial'])

    def test_failed_capture_contributes_distance_and_collisions_to_full_score(self):
        rows = [
            dict(episode_id='571', complete=True,
                 navigation_error_m=0.4, success=True, collisions_count=1),
            dict(episode_id='729', complete=False, action_log_matches=False,
                 navigation_error_m=3.5, success=True, collisions_count=1),
        ]
        report = dict(source='actual_live_habitat_measurements',
                      observed_episodes=rows)
        result = summarize_split('val_seen', ['571', '729'], report)
        self.assertEqual(result['status'], 'scored')
        self.assertEqual(result['evaluated_episodes'], 2)
        self.assertAlmostEqual(result['metrics']['NE'], 1.95)
        self.assertEqual(result['per_episode']['571']['TCR'], 1)
        self.assertEqual(result['per_episode']['729']['SR'], 0)
        self.assertEqual(result['per_episode']['729']['TCR'], 1)
        self.assertIsNone(summarize_split('test', ['571'], report)['score'])
        untrusted = dict(report, source='some_model_summary')
        self.assertIsNone(
            summarize_split('val_seen', ['571', '729'], untrusted)['score'])

    def test_replay_without_root_score_file_uses_real_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d = root/'traces'/'val_seen-548'
            d.mkdir(parents=True)
            (d/'simulator_metrics.json').write_text(json.dumps(dict(
                capture='live_habitat_measurements', split='val_seen',
                episode_id='548', complete=True,
                navigation_error_m=0.7642165338260678, success=True,
                collisions_count=5, reference_collision_count=None)))
            source = ReplaySource(root)
            report = _capture_only_scoring_report(source, source.episodes())
            self.assertEqual(report['source'], 'actual_live_habitat_measurements')
            scored = summarize_run({'val_seen':['548']}, report)
            self.assertEqual(scored['by_split']['val_seen']['status'], 'scored')
            self.assertEqual(scored['by_split']['val_seen']['per_episode']['548']['TCR'], 4)

    def test_pooled_validation_uses_split_identity_and_sums_cr_exposure(self):
        def row(ident, ne, hits, **extra):
            return dict(episode_id=ident, navigation_error_m=ne, success=True,
                        adjusted_collision_count=hits, **extra)
        report = dict(splits={
            'val_seen': dict(episodes=[row('7', 6., 2, human_influenced=True)]),
            'val_unseen': dict(episodes=[row('7', 0., 0), row('8', 3., 0)])})
        selected = {'val_seen': ['7'], 'val_unseen': ['7', '8']}
        summary = summarize_run(selected, report)
        combined = summary['validation']
        expected = official_formula(2/3, 3., 1/(1 + 2*HUMAN_BETA['val_unseen']), 2/3)
        self.assertEqual(combined['evaluated_episodes'], 3)
        self.assertAlmostEqual(combined['score'], expected['score'])
        for key in ('SR', 'NE', 'CR', 'TCR'):
            self.assertAlmostEqual(combined['metrics'][key], expected[key])
        self.assertNotEqual(summary['by_split']['val_seen']['per_episode']['7']['NE'],
                            summary['by_split']['val_unseen']['per_episode']['7']['NE'])

    def test_missing_unseen_capture_preserves_coverage_without_composite(self):
        report = dict(source='actual_live_habitat_measurements', splits={
            'val_seen': dict(episodes=[dict(episode_id='7', navigation_error_m=1.,
                                            success=True, adjusted_collision_count=0)], captured_complete=1),
            'val_unseen': dict(episodes=[], failed_episode_ids=['7'], captured_complete=0)})
        combined = summarize_run({'val_seen': ['7'], 'val_unseen': ['7']}, report)['validation']
        self.assertEqual(combined['requested_episodes'], 2)
        self.assertEqual(combined['evaluated_episodes'], 1)
        self.assertEqual(combined['captured_complete'], 1)
        self.assertIsNone(combined['score'])
        self.assertEqual(combined['available_run_metrics']['SR'], .5)

    def test_missing_truth_not_mistaken_for_score_zero(self):
        payload = summarize_run({'val_seen':['1','2']})
        one = payload['by_split']['val_seen']
        self.assertEqual(one['status'],'missing_metrics')
        self.assertIsNone(one['score'])
        self.assertIsNone(one['metrics'])
        self.assertFalse(one['authoritative'])
        self.assertEqual(one['expected_split_episodes'],778)

    def test_split_metrics_and_per_episode_details(self):
        report=dict(splits=dict(val_unseen=dict(
            metrics=dict(SR=.2, NE=4.5, CR=.3, TCR=1.5),
            episodes=[dict(episode_id='9', navigation_error_m=2.7,
                           success=True, adjusted_collision_count=0)]
        )))
        payload=summarize_run({'val_unseen':['9','10']},report,'score_metrics.json')
        one=payload['by_split']['val_unseen']
        self.assertEqual(one['status'],'scored')
        self.assertAlmostEqual(one['score'],official_formula(.2,4.5,.3,1.5)['score'])
        self.assertEqual(one['per_episode']['9']['SR'],1)
        self.assertNotIn('10',one['per_episode'])
        self.assertEqual(one['scope'],'imported_split_metrics')
        self.assertFalse(payload['official'])

    def test_episode_only_import_is_provisional(self):
        report=dict(episodes=[
            dict(episode_id='1',navigation_error_m=2,
                 success=True,adjusted_collision_count=0),
        ])
        one=summarize_split('val_seen',['1'],report,'local.json')
        self.assertEqual(one['status'],'scored')
        self.assertEqual(one['evaluated_episodes'],1)
        self.assertTrue(any('not leaderboard' in note for note in one['limitations']))

    def test_invalid_input_does_not_become_perfect_score(self):
        one=summarize_split('val_seen',['1'],dict(metrics=dict(
            SR=1,NE=-1,CR=0,TCR=0)), 'invalid.json')
        self.assertEqual(one['status'],'invalid_metrics')
        self.assertIsNone(one['score'])

    def test_reject_unrecognised_report_and_split(self):
        with self.assertRaises(ValueError):
            summarize_run({'val_seen':['1']},dict(unknown='garbage'))
        with self.assertRaises(ValueError):
            summarize_run({'val_seen':['1']},
                          dict(split='unreleased', metrics=dict(SR=0,NE=1,CR=0,TCR=0)))

    def test_auto_import_reads_existing_report_without_copy(self):
        with tempfile.TemporaryDirectory() as root:
            folder=Path(root)
            src=folder/'score_metrics.json'
            payload={'split':'val_seen','metrics':
                     {'SR':.2,'NE':5.0,'CR':.3,'TCR':2}}
            src.write_text(json.dumps(payload))
            fake=type('Source', (), {
                'read': lambda self,name:(folder/name).read_bytes()
            })()
            result,name=_load_scoring_report(fake)
            self.assertEqual(result,payload)
            self.assertEqual(name,'score_metrics.json')
            self.assertEqual(sorted(p.name for p in folder.iterdir()),['score_metrics.json'])

    def test_split_identity(self):
        self.assertEqual(_split_for_episode('val_seen-123'),'val_seen')
        self.assertEqual(_split_for_episode('val_unseen-999'),'val_unseen')
        self.assertEqual(_split_for_episode('test-42'),'test')
        self.assertIsNone(_split_for_episode('unknown-1'))


if __name__ == '__main__':
    unittest.main()
