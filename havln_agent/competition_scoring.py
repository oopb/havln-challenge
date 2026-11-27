"""Pure, read-only RoboWorld 2026 Track 2 (HA-VLN 2.0) score calculation.

Official rule: https://roboworld2026.github.io/track2
Score is calculated from *aggregated* SR, NE, CR and TCR, never from
action counts, model self-assessments or RGB-D similarity. The competition
server remains the authority for leaderboard results.

The optional imported report contains either the four already-evaluated
split metrics or independently evaluated per-episode simulator metrics.
No privileged goal/collision data are requested by the inference agent.
"""
import math
import json
from functools import lru_cache
from pathlib import Path

FORMULA_ID = 'roboworld2026-track2-havln2-score-v1'
RULE_URL = 'https://roboworld2026.github.io/track2'
EXPECTED_EPISODES = {
    'train': 10819, 'val_seen': 778, 'val_unseen': 1839, 'test': 3408
}
# Reference adjusted-collision normalisation from HA-VLN HASimulator/metric.py.
# This is an official full-split constant, not a measured rate in a small run.
HUMAN_BETA = {
    'train': 1 - 1615 / 10819,
    'val_seen': 1 - 96 / 778,
    'val_unseen': 1 - 246 / 1839,
    'test': 1 - 549 / 3408,
}
METRIC_KEYS = ('SR', 'NE', 'CR', 'TCR')

# Public validation reference collision counts from:
# UWMILab/HA-VLN/Data/HA-R2R-tools/collision_num_val_{seen,unseen}.json
# The test split has no released collision annotations and is never inferred.
PUBLISHED_REFERENCE_SOURCE = (
    'UWMILab/HA-VLN/Data/HA-R2R-tools/collision_num_{split}.json')


@lru_cache(maxsize=2)
def _published_validation_references(split):
    if split not in ('val_seen', 'val_unseen'):
        return {}
    file = (Path(__file__).resolve().parent / 'scoring_data' /
            ('collision_num_' + split + '.json'))
    try:
        rows = json.loads(file.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if (not isinstance(rows, dict)
            or len(rows) != EXPECTED_EPISODES[split]):
        return {}
    if any(type(v) is not int or v < 0 for v in rows.values()):
        return {}
    return rows


def published_reference_collision_count(split, episode_id):
    """Exact published validation annotation, or None; never invent test truth."""
    return _published_validation_references(split).get(str(episode_id))


def numeric(value, field, *, minimum=0.0, maximum=None):
    """Reject bool, NaN, infinity, malformed strings and invalid ranges."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('%s must be a finite number' % field)
    value = float(value)
    if not math.isfinite(value) or value < minimum or (
            maximum is not None and value > maximum):
        raise ValueError('%s is out of range' % field)
    return value


def official_formula(sr, ne, cr, tcr):
    """Score in points; input SR/CR are fractions, NE is metres, TCR a count."""
    sr = numeric(sr, 'SR', maximum=1)
    ne = numeric(ne, 'NE')
    cr = numeric(cr, 'CR')  # small beta-normalised samples may exceed 1
    tcr = numeric(tcr, 'TCR')
    navigation = 0.80 * sr + 0.20 * 3 / (3 + ne)
    social = 0.75 * (1 - cr) + 0.25 / (1 + tcr)
    return dict(
        SR=sr, NE=ne, CR=cr, TCR=tcr,
        navigation=navigation,
        social=social,
        social_factor=0.70 + 0.30 * social,
        score=100 * navigation * (0.70 + 0.30 * social),
    )


def _aggregate_metrics(item):
    """Only consume explicit scoring metrics; never infer from trace statistics."""
    if not isinstance(item, dict):
        return None
    # The default Habitat collector published calculated_metrics while the
    # original Replay importer expected metrics. Accept both schemas without
    # mistaking diagnostic component averages for a complete official Score.
    raw = (item.get('metrics') if isinstance(item.get('metrics'), dict)
           else item.get('calculated_metrics') if isinstance(
               item.get('calculated_metrics'), dict) else item)
    if not all(k in raw for k in METRIC_KEYS):
        return None
    return official_formula(*(raw[k] for k in METRIC_KEYS))


def _bool01(value, key):
    if type(value) is bool:
        return value
    if type(value) in (int, float) and value in (0, 1):
        return bool(value)
    raise ValueError('%s must be true/false or 0/1' % key)


def _episode_row(row):
    """Accepted *post-evaluation* episode evidence (not agent observations)."""
    if not isinstance(row, dict) or not str(row.get('episode_id', '')).strip():
        raise ValueError('episode_id required for scored episode')
    nav = row.get('navigation_error_m',
                  row.get('distance_to_goal_m', row.get('distance_to_goal')))
    success = row.get('success')
    if 'adjusted_collision_count' in row:
        adjusted = numeric(row['adjusted_collision_count'], 'adjusted_collision_count')
    else:
        collisions = row.get('collisions_count')
        if collisions is None and isinstance(row.get('collisions'), dict):
            collisions = row['collisions'].get('count')
        reference = row.get('reference_collision_count',
                            row.get('expected_collisions'))
        if collisions is None or reference is None:
            raise ValueError('adjusted_collision_count or both collision counts required')
        adjusted = max(0, numeric(collisions, 'collisions_count')
                          - numeric(reference, 'reference_collision_count'))
    error = numeric(nav, 'navigation_error_m')
    arrived = _bool01(success, 'success')
    return dict(
        episode_id=str(row['episode_id']),
        NE=error,
        TCR=adjusted,
        CR=1 if adjusted > 0 else 0,
        SR=1 if arrived and adjusted == 0 else 0,
        # True/False may be supplied by a scorer; never guess from instruction.
        human_influenced=(None if row.get('human_influenced') is None
                          else _bool01(row['human_influenced'], 'human_influenced')),
    )


def aggregate_episodes(rows, split):
    """Compute component means *first* and then apply the official formula.

    A partial batch is a diagnostic subset, NOT an official leaderboard score.
    CR uses the published split beta unless all episode-level influence labels
    are supplied, in which case the measured sample denominator is used.
    """
    if split not in HUMAN_BETA:
        raise ValueError('Unknown split: ' + str(split))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Nonempty evaluated episodes required')
    episodes = _validated_rows(rows)
    denominator, cr_scope = _collision_denominator(episodes, split)
    return _score_rows(episodes, denominator), episodes, cr_scope


def _validated_rows(rows):
    episodes = [_episode_row(r) for r in rows]
    if len({r['episode_id'] for r in episodes}) != len(episodes):
        raise ValueError('Duplicate scored episode_id')
    return episodes


def _collision_denominator(episodes, split):
    flags = [r['human_influenced'] for r in episodes]
    if all(x is not None for x in flags):
        return sum(flags), 'measured_human_influenced_episodes'
    return HUMAN_BETA[split] * len(episodes), 'official_split_beta_scaled_to_sample'


def _score_rows(episodes, denominator):
    n = len(episodes)
    if denominator <= 0:
        raise ValueError('CR denominator is zero')
    return official_formula(
        sum(r['SR'] for r in episodes) / n,
        sum(r['NE'] for r in episodes) / n,
        sum(r['CR'] for r in episodes) / denominator,
        sum(r['TCR'] for r in episodes) / n,
    )


def capture_score_row(row, split):
    """Score an unfinished attempt as unsuccessful at its last measured pose."""
    complete = row.get('complete')
    if type(complete) is not bool or (complete and row.get('action_log_matches') is False):
        return None
    if complete and type(row.get('success')) is not bool:
        return None
    ref = row.get('reference_collision_count')
    if ref is None:
        ref = published_reference_collision_count(split, row['episode_id'])
    ne, hits = row.get('navigation_error_m'), row.get('collisions_count')
    if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in (ne, hits, ref)):
        return None
    return dict(episode_id=str(row['episode_id']), navigation_error_m=ne,
                success=complete and row['success'], collisions_count=hits, reference_collision_count=ref)


def observed_components(rows):
    fields = {'NE_m_observed': 'navigation_error_m', 'arrival_success_rate_observed': 'success',
              'raw_collisions_mean_observed': 'collisions_count', 'path_length_m_observed': 'path_length',
              'simulator_steps_mean_observed': 'steps_taken'}
    result = {}
    for label, field in fields.items():
        values = []
        for row in rows:
            value = row.get(field, row.get('final_metrics', {}).get(field))
            if field == 'success' and row.get('complete') is False:
                value = 0
            if isinstance(value, (int, float)) and math.isfinite(value):
                values.append(value)
        result[label] = dict(value=sum(values) / len(values) if values else None, episodes=len(values))
    return result


def full_run_sr(scored, failed, requested):
    """A confirmed failed attempt contributes zero even without a physics sample."""
    sr = {str(i): 0 for i in failed}
    for row in scored:
        ident = str(row['episode_id'])
        if ident not in sr:
            sr[ident] = _episode_row(row)['SR']
    return sum(sr.values()) / requested if requested and len(sr) == requested else None


def _reports(data):
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError('Metrics report must be a JSON object')
    if isinstance(data.get('splits'), dict):
        # The real collector declares its provenance at the report root,
        # while summarize_split receives a split-scoped dictionary.
        # Propagate that provenance without mutating the caller's document.
        reports = {name: (dict(entry, source=data['source'])
                   if isinstance(entry, dict)
                   and 'source' not in entry
                   and data.get('source') == 'actual_live_habitat_measurements'
                   else entry)
                   for name, entry in data['splits'].items()}
    elif isinstance(data.get('split'), str):
        reports = {data['split']: data}
    else:
        raise ValueError('Supply a split or splits map')
    if not reports:
        raise ValueError('No split in metrics report')
    for name, report in reports.items():
        if name not in EXPECTED_EPISODES or not isinstance(report, dict):
            raise ValueError('Unknown split or malformed report: ' + str(name))
    return reports


def summarize_split(split, run_ids, report=None, imported_from=None):
    """Return UI-friendly breakdown with explicit availability and provenance."""
    ids = set(map(str, run_ids))
    expected = EXPECTED_EPISODES.get(split)
    base = dict(split=split, status='missing_metrics',
                formula_id=FORMULA_ID, formula_url=RULE_URL,
                authoritative=False, run_episodes=len(ids),
                expected_split_episodes=expected,
                metrics=None, score=None, navigation=None, social=None,
                social_factor=None, evaluated_episodes=0,
                per_episode={}, imported_from=imported_from,
                limitations=['Missing independent goal-distance and human-collision evaluation.'])
    if not isinstance(report, dict):
        return base
    try:
        # Raw measured fields are useful even when hidden test goals or collision
        # reference allowances make the composite Score impossible.
        components = report.get('components') if isinstance(
            report.get('components'), dict) else {}
        observed_rows = report.get('observed_episodes')
        if not isinstance(observed_rows, list):
            observed_rows = []
        observed = {str(row['episode_id']): dict(row) for row in observed_rows
                    if isinstance(row, dict) and str(row.get('episode_id','')) in ids}
        live = report.get('source') == 'actual_live_habitat_measurements'
        failed = set(map(str, report.get('failed_episode_ids', ()))) & ids if live else set()
        for episode_id, row in observed.items():
            if episode_id in failed:
                row['complete'] = False
            if row.get('reference_collision_count') is None:
                allowance = published_reference_collision_count(split, episode_id)
                if allowance is not None:
                    row['reference_collision_count'] = allowance
                    row['reference_collision_source'] = 'published_validation_annotations'
        base.update(
            components=components,
            observed_episodes=observed,
            captured_complete=report.get('captured_complete'),
            fully_scored_episodes=report.get('fully_scored_episodes'),
            requested_episodes=report.get('requested_episodes'),
            capture_source=report.get('source', 'simulator_metric_capture'),
            missing_or_partial=report.get('missing_or_partial', [])[:12])
        per_episode = {}
        episode_metrics = None
        cr_scope = None
        scored_rows = []
        if isinstance(report.get('episodes'), list):
            scored_rows = [r for r in report['episodes']
                           if isinstance(r, dict) and str(r.get('episode_id')) in ids]
        known_ids = {str(r.get('episode_id')) for r in scored_rows}
        if failed:
            scored_rows = [dict(row, success=False) if str(row['episode_id']) in failed else row
                           for row in scored_rows]
        reconstructed = 0
        if live and observed:
            base['components'] = observed_components(observed.values())
            for episode_id, obs in observed.items():
                if episode_id not in known_ids:
                    row = capture_score_row(obs, split)
                    if row is not None:
                        scored_rows.append(row)
                        reconstructed += 1
        if scored_rows:
            rows = _validated_rows(scored_rows)
            per_episode = {r['episode_id']: r for r in rows}
            base['evaluated_episodes'] = len(rows)
            base['per_episode'] = per_episode
            denominator, cr_scope = _collision_denominator(rows, split)
            episode_metrics = _score_rows(rows, denominator)
        if reconstructed:
            base['reconstructed_from_observed_episodes'] = reconstructed
            base['fully_scored_episodes'] = len(scored_rows)
            base['missing_or_partial'] = [
                row for row in base['missing_or_partial']
                if str(row.get('episode_id')) not in
                   {str(scored.get('episode_id')) for scored in scored_rows}
            ]
        if live:
            requested = max(len(ids), report.get('requested_episodes') or 0)
            base['fully_scored_episodes'] = len(scored_rows)
            base['per_episode'] = per_episode
            provided_metrics = None
            chosen = episode_metrics if len(scored_rows) == requested else None
            if chosen is None:
                failed.update(i for i, row in observed.items() if row.get('complete') is False)
                sr = full_run_sr(scored_rows, failed, requested)
                if sr is not None:
                    base['available_run_metrics'] = {'SR': sr}
        else:
            provided_metrics = _aggregate_metrics(report)
            chosen = provided_metrics or episode_metrics
        if chosen is None:
            base['status'] = ('partial_metrics' if components or observed or base.get('available_run_metrics') else 'missing_metrics')
            base['limitations'] = [
                'Real Habitat measurements are available, but a composite Score '
                'requires goal distance, navigation success, and reference-adjusted '
                'collisions for the evaluated episodes.' if base['status']=='partial_metrics'
                else 'No captured simulator evaluation exists for this run. '
                     'Old traces cannot recover true evaluation from images or actions.']
            return base
        result = dict(base, status='scored', metrics={k: chosen[k] for k in METRIC_KEYS},
                      score=chosen['score'], navigation=chosen['navigation'],
                      social=chosen['social'], social_factor=chosen['social_factor'],
                      per_episode=per_episode,
                      scope=('imported_split_metrics' if provided_metrics
                             else 'calculated_from_evaluated_episodes'),
                      collision_normalization=cr_scope,
                      limitations=[])
        if provided_metrics:
            if report.get('fully_scored_episodes') is not None:
                result['evaluated_episodes'] = int(report['fully_scored_episodes'])
            else:
                result['limitations'].append(
                    'Imported aggregate: sample size cannot be verified from four metrics alone.')
            if result['evaluated_episodes'] and result['evaluated_episodes'] != expected:
                result['limitations'].append(
                    'Episode-level evidence covers only %d/%d; it does not define the imported aggregate.'
                    % (result['evaluated_episodes'], expected))
        elif result['evaluated_episodes'] != expected:
            result['limitations'].append(
                'Only %d/%d episodes evaluated: exploratory subset, not leaderboard.'
                % (result['evaluated_episodes'], expected))
        if result['evaluated_episodes'] != len(ids):
            result['limitations'].append(
                'Only %d/%d selected run episodes have a complete independent Score; '
                'displayed Score is a diagnostic subset, not a run-wide estimate.'
                % (result['evaluated_episodes'], len(ids)))
        if (report.get('scope') == 'diagnostic_subset_or_missing_truth'
                and result['evaluated_episodes'] < len(ids)):
            result['limitations'].append(
                'Some recorded episodes are missing required scoring truth.')
        if reconstructed:
            result['limitations'].append(
                'Saved Habitat measurements were used to '
                'reconstruct scores for old closed-loop Habitat captures.')
        result['limitations'].append(
            'Local reconstruction; only the CodaBench scorer determines official ranking.')
        return result
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        base['status'] = 'invalid_metrics'
        base['limitations'] = [str(error)]
        return base


def _pooled_validation(by_split, source_name):
    """Use split-qualified rows and sum CR exposure across the two validation splits."""
    summaries = [by_split[s] for s in ('val_seen', 'val_unseen')]
    rows = []
    observed = []
    requested = evaluated = complete = 0
    denominator = 0.
    sr_successes = 0.
    sr_known = True
    for summary in summaries:
        group = list(summary['per_episode'].values())
        n = max(summary['run_episodes'], summary.get('requested_episodes') or 0)
        requested += n
        evaluated += len(group)
        complete += summary.get('captured_complete') or 0
        rows.extend(group)
        observed.extend(summary.get('observed_episodes', {}).values())
        denominator += _collision_denominator(group, summary['split'])[0]
        if len(group) == n:
            sr_successes += sum(r['SR'] for r in group)
        elif 'SR' in summary.get('available_run_metrics', {}):
            sr_successes += n * summary['available_run_metrics']['SR']
        else:
            sr_known = False
    result = dict(scope='pooled_validation', imported_from=source_name, authoritative=False,
                  status='partial_metrics' if rows or observed or sr_known else 'missing_metrics',
                  requested_episodes=requested, evaluated_episodes=evaluated,
                  components=observed_components(observed), score=None, metrics=None,
                  limitations=['合并分需两组全部所选任务的逐条评测依据。'])
    if all(s.get('captured_complete') is not None for s in summaries):
        result['captured_complete'] = complete
    if requested and evaluated == requested and denominator > 0:
        values = _score_rows(rows, denominator)
        result.update(status='scored', metrics={k: values[k] for k in METRIC_KEYS},
                      score=values['score'], navigation=values['navigation'], social=values['social'],
                      social_factor=values['social_factor'], limitations=[])
    elif sr_known and requested:
        result['available_run_metrics'] = {'SR': sr_successes / requested}
    return result


def summarize_run(run_by_split, imported=None, source_name=None):
    reports = _reports(imported)
    result = {}
    for split, ids in run_by_split.items():
        result[split] = summarize_split(split, ids, reports.get(split), source_name)
    for split, report in reports.items():
        if split not in result:
            result[split] = summarize_split(split, [], report, source_name)
    combined = (_pooled_validation(result, source_name) if
                all(run_by_split.get(s) for s in ('val_seen', 'val_unseen')) else None)
    return dict(formula_id=FORMULA_ID, formula_url=RULE_URL, by_split=result, validation=combined,
                scoring_basis='independent_evaluation_only',
                official=False)
