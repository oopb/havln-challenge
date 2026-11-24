"""Independent scan workers and episode resume, reusing official export checks."""
import argparse
from datetime import datetime, timezone
from contextlib import contextmanager
import fcntl
from contextlib import nullcontext, redirect_stdout, ExitStack
from dataclasses import asdict
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
import zipfile

import yaml

from .api_client import APIClient, canonical, PROMPT_VERSION, model_endpoints
from .episode_runner import run_episode
from .simulator_evaluation import publish_run_metrics
from scripts.pack_agent_diagnostics import pack
from .habitat_adapter import camera_from_config, environment_config, runtime_imports
from .progress_monitor import ProgressMonitor
from .submission_contract import SPLITS, atomic_json, check_rows, sha256

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / 'scripts/run_api_agent.py'
DEFAULT_MANIFEST = Path('/opt/havln-challenge/codabench/phase1/reference/public_reference_manifest.json')
PHASE_SPLITS = {'phase1': SPLITS, 'phase2': ('test',)}
PHASE2_EPISODES = 3408


@contextmanager
def exclusive_run_directory(output_dir):
    """Single writer for both evaluation and assembly; released by the OS.

    fcntl locks are non-blocking and process-scoped. Worker subprocesses do not
    inherit the parent file descriptor (Popen closes unrelated descriptors).
    A stale lock FILE is harmless after process exit/crash.
    """
    output=Path(output_dir).resolve()
    output.mkdir(parents=True,exist_ok=True)
    path=output/'.agent-export.lock'
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(
                'Another export/assemble process owns this output directory: '
                +str(output)+'. Do not run overlapping batches in one directory. '
                'Use a new --output-dir or finish the existing run.') from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


def load_config(path, model_mode=None):
    """Resolve only the endpoints used by the selected execution mode.

    --model-mode overrides hybrid.enabled for this run without rewriting YAML.
    Pure cloud mode never needs local vLLM env values or a running local API.
    """
    if model_mode not in (None, 'cloud', 'hybrid'):
        raise ValueError('model_mode must be cloud or hybrid')
    template = yaml.safe_load(Path(path).read_text())
    if not isinstance(template, dict):
        raise ValueError('Expected a YAML configuration mapping')
    hybrid = template.get('hybrid', {'enabled': False})
    if not isinstance(hybrid, dict):
        raise ValueError('hybrid must be a mapping')
    if model_mode is not None:
        hybrid = dict(hybrid, enabled=(model_mode == 'hybrid'))
        template['hybrid'] = hybrid
    if hybrid.get('enabled') is False:
        # Skip unused local model settings before checking env placeholders.
        template.pop('local_control', None)

    pattern = re.compile(r'\$\{([A-Za-z_][A-Za-z0-9_]*)\}')
    missing = set()

    def resolve(value):
        if isinstance(value, dict):
            return {key: resolve(item) for key, item in value.items()}
        if isinstance(value, list):
            return [resolve(item) for item in value]
        if isinstance(value, str):
            def replace(match):
                name = match.group(1)
                resolved = os.environ.get(name)
                if not resolved:
                    missing.add(name)
                    return match.group(0)
                return resolved
            return pattern.sub(replace, value)
        return value

    config = resolve(template)
    if missing:
        raise ValueError('Missing configuration variables: ' +
                         ', '.join(sorted(missing)) +
                         '; use configs/agent.env.example and docker exec --env-file.')
    roles = ('navigation_agent', 'visual_perception')
    base = set(roles) | {'runtime'}
    allowed = base | {'hybrid', 'local_control', 'spatial_map'}
    if not isinstance(config, dict) or not base <= set(config) or not set(config) <= allowed:
        raise ValueError('Expected navigation_agent, visual_perception and runtime sections')
    for role in roles:
        model_endpoints(config[role])
    hybrid = config.get('hybrid', {'enabled': False})
    if not isinstance(hybrid, dict) or type(hybrid.get('enabled', False)) is not bool:
        raise ValueError('hybrid.enabled must be a boolean')
    hybrid_keys = {'enabled', 'keyframes_max', 'image_max_edge',
                   'max_turns_without_forward', 'local_budget'}
    if set(hybrid) - hybrid_keys:
        raise ValueError('Unexpected hybrid configuration keys')
    for field, low, high in [('keyframes_max', 2, 10),
                              ('image_max_edge', 224, 768),
                              ('max_turns_without_forward', 1, 20),
                              ('local_budget', 1, 10000)]:
        if field in hybrid and (type(hybrid[field]) is not int or
                                not low <= hybrid[field] <= high):
            raise ValueError('Invalid hybrid.%s' % field)
    if hybrid.get('enabled'):
        if 'local_control' not in config:
            raise ValueError('hybrid.enabled requires local_control model settings')
        model_endpoints(config['local_control'])
    elif 'local_control' in config:
        model_endpoints(config['local_control'])
    limits = config['runtime']
    required = {'max_steps', 'api_budget', 'waypoint_distance', 'safety_margin',
                'tool_max_actions', 'max_scene_age_seconds', 'max_depth_age_seconds',
                'max_static_landmark_age_seconds', 'max_human_age_seconds'}
    # Liveness guards were added to scheduler.py after the original strict
    # config whitelist. Keep these settings OPTIONAL for older agent.yaml
    # files, while continuing to reject misspelled or unknown runtime keys.
    optional_integers = {'max_unchanged_evidence_decisions', 'max_model_decisions'}
    if not isinstance(limits, dict):
        raise ValueError('Expected a runtime mapping')
    missing = sorted(required - set(limits))
    unexpected = sorted(set(limits) - required - optional_integers)
    if missing or unexpected:
        raise ValueError('Unexpected runtime fields: missing=%s, unknown=%s' %
                         (missing, unexpected))
    integer_fields = {'max_steps', 'api_budget', 'tool_max_actions'} | (
        optional_integers & set(limits))
    for name in sorted(integer_fields):
        if type(limits[name]) is not int or limits[name] < 1:
            raise ValueError('Invalid runtime.%s=%r: expected a positive integer' % (name,limits[name]))
    if 'max_unchanged_evidence_decisions' in limits and limits['max_unchanged_evidence_decisions'] < 2:
        raise ValueError('Invalid runtime.max_unchanged_evidence_decisions: expected >= 2')
    for name in required - {'max_steps', 'api_budget', 'tool_max_actions'}:
        if type(limits[name]) not in (int, float) or not math.isfinite(limits[name]):
            raise ValueError('Invalid runtime.%s=%r: expected a finite number' % (name,limits[name]))
    checks = (
        ('max_steps', limits['max_steps'] <= 500, 'an integer in [1, 500]'),
        ('tool_max_actions', limits['tool_max_actions'] <= 3, 'an integer in [1, 3]'),
        ('waypoint_distance', 0 < limits['waypoint_distance'] <= 1.5, '0 < value <= 1.5'),
        ('safety_margin', 0 <= limits['safety_margin'] <= 1, '0 <= value <= 1'),
        ('max_depth_age_seconds', 0 < limits['max_depth_age_seconds'] <= 1, '0 < value <= 1'),
        ('max_scene_age_seconds', limits['max_scene_age_seconds'] > 0, 'value > 0'),
        ('max_static_landmark_age_seconds', limits['max_static_landmark_age_seconds'] > 0, 'value > 0'),
        ('max_human_age_seconds', limits['max_human_age_seconds'] > 0, 'value > 0'),
    )
    for name, valid, expected in checks:
        if not valid:
            raise ValueError('Invalid runtime.%s=%r: expected %s' % (name,limits[name],expected))
    return config


def build_jobs(data, splits, manifest, limit, phase='phase1', episode_start=1):
    if phase != 'phase2' and episode_start != 1:
        raise ValueError('--episode-start is only supported for Phase 2')
    if phase == 'phase2' and not 1 <= episode_start <= PHASE2_EPISODES:
        raise ValueError('Phase 2 --episode-start must be between 1 and 3408')
    if phase == 'phase2':
        # The official Phase 2 file contains all IDs 1..3408; no Phase 1
        # manifest or inaccessible scoring-side test manifest is required.
        specs = {'test': {str(i) for i in range(1, PHASE2_EPISODES + 1)}}
    else:
        from havln_scoring.submission_contract import load_manifest
        specs = {s.split: set(s.episode_ids) for s in load_manifest(manifest).splits}
    expected, jobs, datasets = {}, [], {}
    for split in splits:
        path = data / f'HA-R2R/{split}/{split}.json.gz'
        datasets[split] = sha256(path)
        with gzip.open(path, 'rt') as handle:
            episodes = json.load(handle)['episodes']
        ids = [str(e['episode_id']) for e in episodes]
        if len(ids) != len(set(ids)) or set(ids) != specs[split]:
            raise ValueError('Input dataset episode IDs do not match the official ' + phase + ' split')
        episodes.sort(key=lambda e: int(e['episode_id']))
        if phase == 'phase2':
            # IDs are verified to be exactly 1..3408 above, so this 1-based
            # offset selects the corresponding original Episode IDs.
            episodes = episodes[episode_start - 1:]
        if limit is not None:
            episodes = episodes[:limit]
        expected[split] = [str(e['episode_id']) for e in episodes]
        scans = {}
        for episode in episodes:
            episode_id = str(episode['episode_id'])
            if not re.fullmatch(r'[A-Za-z0-9_-]+', episode_id):
                raise ValueError('Unsafe episode ID for trace storage')
            scan = Path(episode['scene_id']).parent.name
            if not (data / 'scene_datasets/mp3d' / scan / (scan + '.glb')).is_file():
                raise ValueError('Missing licensed scene: ' + scan)
            scans.setdefault(scan, []).append(episode_id)
        jobs.extend(dict(key=split + '-' + scan, split=split, ids=ids)
                    for scan, ids in sorted(scans.items()))
    for relative in ('HAPS2_0', 'Multi-Human-Annotations/human_motion.json'):
        if not (data / relative).exists():
            raise ValueError('Missing simulator data: ' + relative)
    if phase == 'phase2':
        with (data / 'Multi-Human-Annotations/human_motion.json').open() as handle:
            human_scenes = json.load(handle)
        missing = sorted(job['key'][len('test-'):] for job in jobs
                         if job['key'][len('test-'):] not in human_scenes)
        if missing:
            raise ValueError('Phase 2 human_motion.json lacks test scenes: '
                             + ', '.join(missing))
    return jobs, expected, datasets


def distribute_jobs(jobs, worker_count):
    """Split oversized scene groups and balance distinct episodes across workers.

    Each shard has one owner; a worker owns its own Habitat environment,
    HTTP client, cache, trace files and progress marker. This is process-level
    concurrency, never parallel actions within a single episode.
    """
    if worker_count < 1:
        raise ValueError('worker_count must be positive')
    total = sum(len(job['ids']) for job in jobs)
    if not total:
        return [[] for _ in range(worker_count)]
    target = max(1, math.ceil(total / worker_count))
    pieces = []
    for job in jobs:
        ids = job['ids']
        chunks = [ids[i:i+target] for i in range(0,len(ids),target)]
        for index, chunk in enumerate(chunks):
            key = (job['key'] if len(chunks) == 1 else
                   f"{job['key']}-part{index:04d}")
            pieces.append(dict(key=key,split=job['split'],ids=chunk))
    assigned = [[] for _ in range(worker_count)]
    load = [0] * worker_count
    # Largest-first bin packing prevents a large scene from monopolizing GPU 0.
    for piece in sorted(pieces,key=lambda x:(-len(x['ids']),x['key'])):
        index = min(range(worker_count),key=lambda i:(load[i],i))
        assigned[index].append(piece)
        load[index] += len(piece['ids'])
    return assigned


def worker_slots(jobs, gpu_ids, batch):
    """Return unique worker IDs, GPU binding and non-overlapping scene jobs."""
    if batch == 1:
        return [dict(worker_id=str(gpu),gpu=gpu,
                     jobs=jobs[i::len(gpu_ids)])
                for i,gpu in enumerate(gpu_ids)]
    gpu_slots = [(gpu,index) for gpu in gpu_ids for index in range(batch)]
    partitions = distribute_jobs(jobs,len(gpu_slots))
    return [dict(worker_id=f'{gpu}-b{local}',gpu=gpu,jobs=partitions[i])
            for i,(gpu,local) in enumerate(gpu_slots) if partitions[i]]


def verify_existing_run_provenance(output, fingerprint):
    """Stop before starting paid API work if saved results came from other code.

    A previous batch may have left a valid metadata receipt but mixed completed
    shards from different runs. Their numeric episode IDs alone are NOT enough
    to combine them into a scientific evaluation.
    """
    for pattern in ('shards/*.json','traces/*/result.json'):
        for path in sorted(output.glob(pattern)):
            payload = json.loads(path.read_text())
            existing = payload.get('fingerprint')
            if existing != fingerprint:
                raise ValueError(
                    'Mixed evaluation provenance: %s has fingerprint %s, '
                    'current run is %s. Preserve this directory and use a '
                    'NEW --output-dir. Do not use --retry-incomplete to mix '
                    'different code/config versions.' % (
                        path, str(existing)[:16], fingerprint[:16]))


def record_worker_failure(task_path, error):
    """Persist the failure instead of leaving a stale 'finished' marker."""
    task = json.loads(Path(task_path).read_text())
    output = Path(task['output'])
    worker = task.get('worker_id', str(task['gpu']))
    progress = output / ('worker-' + worker + '.progress.json')
    state = json.loads(progress.read_text()) if progress.exists() else {}
    state.update(phase='failed',worker_id=worker,
        error_type=type(error).__name__,error=str(error)[:400],
        failed_at_epoch=time.time())
    atomic_json(progress,state)


def worker_failure_details(output, slots, codes):
    """Concise stderr diagnosis even when --terminal-log off."""
    failed=[]
    for slot, code in zip(slots,codes):
        if code == 0:
            continue
        worker=slot['worker_id']
        progress=output / ('worker-' + worker + '.progress.json')
        state=json.loads(progress.read_text()) if progress.exists() else {}
        items=['worker='+worker,'gpu='+str(slot['gpu']),'exit='+str(code),
               'episode='+str(state.get('episode_id','unknown')),
               'phase='+str(state.get('phase','unknown'))]
        if state.get('error'):
            items.append('error='+str(state['error'])[:200])
        items.append('log='+str(output / ('worker-' + worker + '.log')))
        failed.append(' '.join(items))
    return '; '.join(failed)


def completed_episode(directory, fingerprint, episode_id):
    result_path = directory / 'result.json'
    if not result_path.exists():
        return None
    result = json.loads(result_path.read_text())
    if result['fingerprint'] != fingerprint:
        raise ValueError('Completed episode provenance differs')
    row = result['row']
    check_rows([row], [episode_id])
    executed = [json.loads(line)['action'] for line in (directory / 'steps.jsonl').read_text().splitlines()]
    if executed != row['actions']:
        raise ValueError('Completed episode differs from its executed-action log')
    return row


def run_worker(task_path):
    task = json.loads(Path(task_path).read_text())
    import numpy as np
    from havln_scoring.runtime import quiet_runtime
    get_config, env_class = runtime_imports(Path(task['source']) if task.get('source') else None)
    random.seed(task['seed'])
    np.random.seed(task['seed'])
    data, output = Path(task['data']), Path(task['output'])
    worker_id = task.get('worker_id',str(task['gpu']))
    # Same-GPU workers must NEVER share cache and progress directories.
    client = APIClient(task['config'], output / 'cache' / worker_id)
    progress_file = output / ('worker-' + worker_id + '.progress.json')
    atomic_json(progress_file,dict(phase='starting',worker_id=worker_id,
        split='pending',episode_id='pending',started_at_epoch=time.time()))
    for job in task['jobs']:
        shard = output / 'shards' / (job['key'] + '.json')
        rows, pending = [], []
        for episode_id in job['ids']:
            directory = output / 'traces' / (job['split'] + '-' + episode_id)
            row = completed_episode(directory, task['fingerprint'], episode_id)
            if row is None:
                api_log = directory / 'api.jsonl'
                if api_log.exists() and api_log.stat().st_size and not task['retry_incomplete']:
                    raise ValueError('Incomplete episode ' + episode_id +
                                     ' has API work; inspect it and pass --retry-incomplete to rerun')
                pending.append(episode_id)
            else:
                rows.append(row)
        if pending:
            atomic_json(progress_file, dict(phase='initializing',
                split=job['split'], episode_id=pending[0],
                max_steps=task['config']['runtime']['max_steps'],
                started_at_epoch=time.time()))
            with (nullcontext() if task['verbose'] else quiet_runtime()):
                config = environment_config(get_config, task['runtime_config'], data,
                                            job['split'], pending, task['gpu'], task['seed'])
                camera = camera_from_config(config)
                atomic_json(output / ('camera-' + job['key'] + '.json'), asdict(camera))
                with env_class(config=config) as env:
                    episodes = sorted(env.episodes, key=lambda e: int(e.episode_id))
                    if set(str(e.episode_id) for e in episodes) != set(pending):
                        raise ValueError('Runtime dataset episode coverage differs')
                    env.habitat_env.episode_iterator = iter(episodes)
                    for episode in episodes:
                        episode_id = str(episode.episode_id)
                        directory = output / 'traces' / (job['split'] + '-' + episode_id)
                        if directory.exists():
                            # Preserve failed attempts, including paid model outputs.
                            suffix = 1
                            while directory.with_name(directory.name + '.attempt-' + str(suffix)).exists():
                                suffix += 1
                            directory.rename(directory.with_name(directory.name + '.attempt-' + str(suffix)))
                        atomic_json(progress_file, dict(phase='running',
                            split=job['split'], episode_id=episode_id,
                            max_steps=task['config']['runtime']['max_steps'],
                            started_at_epoch=time.time()))
                        runtime_settings = dict(task['config']['runtime'])
                        runtime_settings['hybrid'] = task['config'].get(
                            'hybrid', {'enabled': False})
                        row = run_episode(env, episode_id, camera, client,
                                          runtime_settings, directory,
                                          instruction=episode.instruction.instruction_text,
                                          split=job['split'], data_root=data)
                        atomic_json(directory / 'result.json', dict(fingerprint=task['fingerprint'], row=row))
                        rows.append(row)
                        atomic_json(progress_file, dict(phase='completed',
                            split=job['split'], episode_id=episode_id,
                            max_steps=task['config']['runtime']['max_steps'],
                            finished_at_epoch=time.time(), actions=len(row['actions'])))
                        print('Completed ' + job['split'] + '/' + episode_id, flush=True)
        check_rows(rows, job['ids'])
        atomic_json(shard, dict(fingerprint=task['fingerprint'], rows=rows))
    atomic_json(progress_file, dict(phase='finished',split='all',episode_id='all',
        finished_at_epoch=time.time()))


def assemble(output, jobs, expected, fingerprint, diagnostic, phase='phase1'):
    filenames = []
    for split, ids in expected.items():
        rows = []
        for job in jobs:
            if job['split'] != split:
                continue
            shard_file = output / 'shards' / (job['key'] + '.json')
            if not shard_file.is_file():
                raise ValueError('Missing completed shard %s; check worker-*.log and '
                                 'worker-*.progress.json before assembling' % shard_file)
            payload = json.loads(shard_file.read_text())
            if payload['fingerprint'] != fingerprint:
                raise ValueError('Shard provenance differs')
            check_rows(payload['rows'], job['ids'])
            rows.extend(payload['rows'])
        check_rows(rows, ids)
        rows.sort(key=lambda row: int(row['episode_id']))
        filename = split + ('.diagnostic.json' if diagnostic else '.json')
        atomic_json(output / filename, dict(format_version=1, split=split, episodes=rows))
        filenames.append(filename)
    # Publish the independent metrics when available, even for diagnostic shards.
    # Missing data are recorded as unavailable, never inferred from agent logs.
    report = publish_run_metrics(output, expected)
    for split, value in report['splits'].items():
        print('[HA-VLN] Habitat metrics ' + split + ': ' +
              str(value['fully_scored_episodes']) + '/' +
              str(value['requested_episodes']) + ' fully scored; ' +
              str(value.get('calculated_score', 'score unavailable')))
    if diagnostic:
        print('Diagnostic only: no submission ZIP is produced.')
        return
    if set(expected) != set(PHASE_SPLITS[phase]):
        raise ValueError('Formal ' + phase + ' export requires splits: '
                         + ', '.join(PHASE_SPLITS[phase]))
    partial = output / 'submission.zip.partial'
    with zipfile.ZipFile(partial, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for filename in filenames:
            archive.write(output / filename, arcname=filename)
    if phase == 'phase1':
        subprocess.run(['havln-validate', str(partial)], check=True)
    else:
        # The container's bundled havln-validate may still only accept Phase 1.
        # Validate Phase 2 exact coverage and archive contents independently.
        with zipfile.ZipFile(partial) as archive:
            if archive.namelist() != ['test.json']:
                raise ValueError('Phase 2 ZIP must contain only root-level test.json')
            payload = json.loads(archive.read('test.json'))
        if payload.get('format_version') != 1 or payload.get('split') != 'test':
            raise ValueError('Invalid Phase 2 submission header')
        check_rows(payload['episodes'],
                   [str(i) for i in range(1, PHASE2_EPISODES + 1)])
    os.replace(partial, output / 'submission.zip')


def assemble_saved_workers(output):
    """Finish a completed batch using its ORIGINAL run's provenance and shards.

    This recovery path never imports Habitat or calls a model. The previous
    run's code fingerprint is intentionally preserved: updating the packaging
    code must not require rerunning expensive finished episodes.
    """
    output = Path(output).resolve()
    receipt = output / 'export_metadata.json'
    if not receipt.is_file():
        raise ValueError('No original export_metadata.json in %s' % output)
    metadata = json.loads(receipt.read_text())
    identity = metadata.get('identity') or {}
    execution = metadata.get('execution') or {}
    workers = execution.get('workers') or []
    fingerprint = metadata.get('fingerprint')
    splits = identity.get('splits') or []
    if not fingerprint or not splits or not workers:
        raise ValueError('Missing original run identity or worker manifest; cannot recover safely')
    jobs = []
    expected = {split: [] for split in splits}
    worker_ids = set()
    for worker in workers:
        worker_id = str(worker['worker_id'])
        if worker_id in worker_ids:
            raise ValueError('Duplicate worker in original run manifest: '+worker_id)
        worker_ids.add(worker_id)
        task_file = output / ('worker-' + worker_id + '.json')
        if not task_file.is_file():
            raise ValueError('Missing original worker task: %s' % task_file)
        task = json.loads(task_file.read_text())
        if task.get('fingerprint') != fingerprint:
            raise ValueError('Saved worker fingerprint differs: %s' % worker_id)
        if str(Path(task['output']).resolve()) != str(output):
            raise ValueError('Saved worker output directory differs: %s' % worker_id)
        assigned = task.get('jobs') or []
        if sum(len(j['ids']) for j in assigned) != worker['episode_count']:
            raise ValueError('Original worker manifest episode count differs: %s' % worker_id)
        for job in assigned:
            if job['split'] not in expected:
                raise ValueError('Unknown split in saved shard: '+job['split'])
            jobs.append(job)
            expected[job['split']].extend(job['ids'])
    if len({j['key'] for j in jobs}) != len(jobs):
        raise ValueError('Duplicate shard key in saved workers')
    for split, ids in expected.items():
        if len(set(ids)) != len(ids):
            raise ValueError('Duplicate episode assignment in saved split: '+split)
        if identity.get('episode_limit') is not None and len(ids) != identity['episode_limit']:
            raise ValueError('Saved episode coverage differs from original requested limit: '+split)
    # This checks every individual shard, provenance, complete coverage and
    # each exported action sequence before marking the run complete.
    assemble(output,jobs,expected,fingerprint,metadata['diagnostic'],
             identity.get('phase','phase1'))
    metadata.update(complete=True,episodes={s:len(ids) for s,ids in expected.items()})
    atomic_json(receipt,metadata)
    print('Recovered Agent export from saved shards: '+str(output))
    return metadata


def export(args, config):
    data, output = args.data_root.resolve(), args.output_dir.resolve()
    if (output / 'export_metadata.json').exists():
        previous = json.loads((output / 'export_metadata.json').read_text())
        if previous.get('identity', {}).get('agent') != PROMPT_VERSION:
            raise ValueError('Output belongs to another pipeline; choose a fresh Agent directory')
    # HA-VLN human-aware environment extensions are distinct from the CMA
    # checkpoint. The legacy source checkout is optional, never pinned to a
    # CMA installer marker, and only supplements missing image runtime code.
    source = args.source_root.resolve() if args.source_root is not None else None
    if source is None:
        legacy = Path('/workspace/cma-deps/HA-VLN')
        if (legacy / 'agent/VLN-CE/vlnce_baselines').is_dir():
            source = legacy
    get_config, env_class = runtime_imports(source)
    jobs, expected, datasets = build_jobs(data, args.splits, args.manifest,
                                          args.episode_limit, args.phase,
                                          args.episode_start)
    import habitat
    import habitat_sim
    import numpy as np
    import PIL
    import jsonschema
    code = list((ROOT / 'havln_agent').rglob('*.py')) + [ENTRYPOINT, 
           ROOT / 'scripts/pack_agent_diagnostics.py']
    try:
        revision = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'],
                                  capture_output=True, text=True)
    except FileNotFoundError:
        revision = None
    identity = dict(agent=PROMPT_VERSION, config=config, datasets=datasets,
                    git_revision=revision.stdout.strip() if revision is not None and revision.returncode == 0 else 'unavailable',
                    code={str(p.relative_to(ROOT)): sha256(p) for p in code}, seed=args.seed,
                    runtime_config=sha256(args.runtime_config),
                    manifest=(sha256(args.manifest) if args.phase == 'phase1' else
                              'official-phase2-test-ids-1-3408'), phase=args.phase,
                    resolved_runtime_config=hashlib.sha256(str(get_config(str(args.runtime_config))).encode()).hexdigest(),
                    simulator=sha256(Path(habitat.__file__).parent / 'sims/habitat_simulator/habitat_simulator.py'),
                    environment=sha256(sys.modules[env_class.__module__].__file__),
                    runtime=dict(habitat=habitat.__version__, habitat_sim=habitat_sim.__version__,
                                 numpy=np.__version__, pillow=PIL.__version__,
                                 jsonschema=getattr(jsonschema, '__version__', 'unknown')),
                    human_annotations=sha256(data / 'Multi-Human-Annotations/human_motion.json'),
                    data_root=str(data), splits=args.splits,
                    episode_start=args.episode_start,
                    episode_limit=args.episode_limit)
    fingerprint = hashlib.sha256(canonical(identity).encode()).hexdigest()
    receipt = output / 'export_metadata.json'
    if receipt.exists() and json.loads(receipt.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Output configuration/code/runtime differs; use a fresh output directory')
    output.mkdir(parents=True, exist_ok=True)
    # Check all existing saved rows/shards before opening clients or workers.
    # A mixed old/new run can have a valid receipt for the newest launch.
    verify_existing_run_provenance(output,fingerprint)
    # Validate credentials/config once, before launching any simulator worker.
    APIClient(config, output / 'cache/preflight')
    diagnostic = (args.episode_limit is not None or args.episode_start != 1 or
                  set(args.splits) != set(PHASE_SPLITS[args.phase]) or
                  config['runtime']['max_steps'] != 500)
    metadata = dict(fingerprint=fingerprint, identity=identity, complete=False, diagnostic=diagnostic)
    atomic_json(receipt, metadata)
    slots = worker_slots(jobs,args.gpu_ids,args.batch)
    metadata['execution'] = dict(batch_per_gpu=args.batch,
        active_workers=len(slots),
        gpu_ids=list(args.gpu_ids),
        workers=[dict(worker_id=s['worker_id'],gpu=s['gpu'],
                      episode_count=sum(len(j['ids']) for j in s['jobs']))
                 for s in slots])
    atomic_json(receipt, metadata)
    processes, logs = [], []
    try:
        for slot in slots:
            gpu, worker_id = slot['gpu'], slot['worker_id']
            task = dict(config=config, data=str(data), output=str(output), gpu=gpu,
                        worker_id=worker_id,source=str(source) if source else None,
                        runtime_config=str(args.runtime_config.resolve()), fingerprint=fingerprint,
                        seed=args.seed, retry_incomplete=args.retry_incomplete,
                        verbose=args.verbose, jobs=slot['jobs'])
            task_path = output / ('worker-' + worker_id + '.json')
            atomic_json(task_path, task)
            log = (output / ('worker-' + worker_id + '.log')).open('a')
            logs.append(log)
            processes.append(subprocess.Popen([sys.executable, str(ENTRYPOINT), '--worker-task', str(task_path)],
                                              stdout=log, stderr=subprocess.STDOUT))
        interval = getattr(args, 'progress_interval', 3.0)
        if interval > 0 and args.terminal_log == 'on' and slots:
            monitor = ProgressMonitor(output,[s['worker_id'] for s in slots])
            print('[HA-VLN] Live terminal progress enabled; worker logs remain in worker-<ID>.log',
                  flush=True)
            monitor.report()
            while any(process.poll() is None for process in processes):
                time.sleep(interval)
                monitor.report()
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError('Agent worker failed: ' +
                worker_failure_details(output,slots,codes))
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
        for log in logs:
            log.close()
    # Workers save the DISTRIBUTED shard keys (including -partNNNN).
    # Do not assemble against the original pre-distribution scene names.
    assigned_jobs = [job for slot in slots for job in slot['jobs']]
    if len({job['key'] for job in assigned_jobs}) != len(assigned_jobs):
        raise ValueError('Duplicate shard key in batch assignment')
    for split, ids in expected.items():
        assigned = [episode_id for job in assigned_jobs if job['split']==split
                    for episode_id in job['ids']]
        if len(assigned) != len(set(assigned)) or set(assigned) != set(ids):
            raise ValueError('Batch split has missing or duplicate episode assignments: '+split)
    assemble(output, assigned_jobs, expected, fingerprint, diagnostic, args.phase)
    metadata.update(complete=True, episodes={split: len(ids) for split, ids in expected.items()})
    atomic_json(receipt, metadata)
    print('Completed Agent export: ' + str(output))


def auto_archive(output_dir, archive_dir=None, frames='critical', interval=25):
    """Archive traces automatically after success or failure, on the mounted host volume.

    The archive lives NEXT TO the output runs, never in the run itself. Worker
    subprocesses never invoke this function. Each archive is immutable and
    preserves the original run directory; crashes can still be diagnosed.
    """
    output = Path(output_dir).resolve()
    traces = output / 'traces'
    has_episodes = traces.is_dir() and any(p.is_dir() for p in traces.iterdir())
    has_startup_logs = any(output.glob('worker-*.log')) or (output/'export_metadata.json').is_file()
    # Standalone Codex sessions may fail before Habitat creates traces/.
    # Reuse the same sibling diagnostic-archives location for their audit.
    has_startup_logs = has_startup_logs or (output/'run_status.json').is_file()
    if not has_episodes and not has_startup_logs:
        return None
    archive_root = (Path(archive_dir).resolve() if archive_dir is not None else
                    output.parent / 'diagnostic-archives')
    archive_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    prefix = output.name + '-' + timestamp
    destination = archive_root / (prefix + '-diagnostic.zip')
    number = 1
    while destination.exists() or destination.with_suffix('.zip.partial').exists():
        destination = archive_root / (prefix + '-' + str(number) + '-diagnostic.zip')
        number += 1
    temporary = destination.with_suffix('.zip.partial')
    try:
        manifest = pack(output, temporary, frames=frames, interval=interval,
                        allow_empty=not has_episodes)
        import os
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    print('[HA-VLN] Diagnostics archived: ' + str(destination), flush=True)
    for episode, values in manifest['episodes'].items():
        print('[HA-VLN] %s: %s/%s RGB-D frames' % (
            episode, values['included_frames'], values['total_frames']), flush=True)
    return destination


def preflight(args):
    # Report missing dependencies without importing or modifying the simulator.
    report = {'dependencies': {name: importlib.util.find_spec(name) is not None
                              for name in ('habitat', 'habitat_sim', 'havln_scoring')},
              'runtime_config_exists': args.runtime_config.is_file(),
              'manifest_exists': args.phase == 'phase2' or args.manifest.is_file()}
    try:
        config = load_config(args.config, model_mode=getattr(args, 'model_mode', None))
        report['configuration'] = 'loaded'
        report['credentials_present'] = {role: all(bool(os.environ.get(endpoint['api_key_env']))
                    for endpoint in model_endpoints(config[role]))
                    for role in (('navigation_agent', 'visual_perception',
                                  'local_control') if config.get('hybrid',{}).get('enabled')
                                 else ('navigation_agent','visual_perception'))}
    except ValueError as error:
        report['configuration'] = str(error)
        report['credentials_present'] = {}
    print(json.dumps(report, indent=2))
    return (all(report['dependencies'].values()) and report['runtime_config_exists'] and
            report['manifest_exists'] and report['configuration'] == 'loaded' and
            bool(report['credentials_present']) and all(report['credentials_present'].values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/agent.yaml')
    parser.add_argument('--model-mode', choices=('cloud', 'hybrid'),
                        help='Override hybrid.enabled for this run: cloud uses only API; '
                             'hybrid delegates simple motion to the local model')
    parser.add_argument('--data-root', type=Path, default=Path('/data/havln2'))
    parser.add_argument('--source-root', type=Path, default=None,
                        help='Optional HA-VLN simulator environment source checkout '
                             '(not CMA weights; installed image packages are preferred)')
    parser.add_argument('--runtime-config', type=Path, default=Path('/app/config/challenge_submission.yaml'))
    parser.add_argument('--manifest', type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--phase', choices=tuple(PHASE_SPLITS), default='phase1',
                        help='Competition phase; phase2 runs the 3,408 test episodes')
    parser.add_argument('--splits', nargs='+', choices=(*SPLITS, 'test'),
                        help='Optional split subset for diagnostics (defaults to phase splits)')
    parser.add_argument('--gpu-ids', nargs='+', type=int, default=[0])
    parser.add_argument('--batch', type=int, default=1,
                        help='Concurrent independent Habitat worker processes PER GPU (1-32; default 1). '
                             'Only distinct episodes run concurrently; actual safe limit depends on VRAM, '
                             'CPU RAM/cores and API provider rate limits.')
    parser.add_argument('--terminal-log', choices=['on','off'], default='on',
                        help='Show live progress and parent informational messages in the terminal (default on). '
                             'Worker logs, JSON traces, errors and archives are preserved with off.')
    parser.add_argument('--episode-start', type=int, default=1,
                        help='Phase 2 only: first original test Episode ID (1-3408, inclusive)')
    parser.add_argument('--episode-limit', type=int,
                        help='Maximum number of episodes from --episode-start '
                             '(the final batch is truncated at Episode 3408)')
    parser.add_argument('--max-steps', type=int, help='Diagnostic action budget, including executed STOP')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--preflight', action='store_true', help='Read-only checks; no API requests')
    parser.add_argument('--retry-incomplete', action='store_true', help='Authorize rerunning partial API work')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--progress-interval', type=float, default=3.0,
                        help='Terminal worker progress polling in seconds (default 3; 0 disables)')
    parser.add_argument('--worker-task', type=Path, help=argparse.SUPPRESS)
    parser.add_argument('--assemble-only', action='store_true',
                        help='Recover final split JSON from the original worker shards, '
                             'without running Habitat or calling APIs. Compatible with '
                             'an earlier code fingerprint after a packager-only update.')
    parser.add_argument('--archive-dir', type=Path,
                        help='Host-mounted diagnostic archive folder (default: sibling diagnostic-archives)')
    parser.add_argument('--archive-frames', choices=['auto','critical','all','none'], default='auto',
                        help='auto: all frames for single-episode smoke, critical for larger runs')
    parser.add_argument('--no-auto-archive', action='store_true',
                        help='Disable automatic diagnostic archive on completion/failure')
    args = parser.parse_args()
    if args.splits is None:
        args.splits = list(PHASE_SPLITS[args.phase])
    elif any(split not in PHASE_SPLITS[args.phase] for split in args.splits):
        parser.error('--splits must belong to the selected --phase')
    if args.phase == 'phase1' and args.episode_start != 1:
        parser.error('--episode-start is only supported for --phase phase2')
    if args.phase == 'phase2' and not 1 <= args.episode_start <= PHASE2_EPISODES:
        parser.error('--episode-start must be between 1 and 3408 for Phase 2')
    if args.worker_task:
        try:
            run_worker(args.worker_task)
        except BaseException as error:
            try:
                record_worker_failure(args.worker_task,error)
            except Exception:
                # Do not conceal the original exception when disk is full.
                pass
            raise
        return
    if args.preflight:
        sys.exit(0 if preflight(args) else 1)
    if args.output_dir is None:
        parser.error('--output-dir is required')
    if args.assemble_only:
        # Do this BEFORE load_config / runtime imports / fingerprint checks.
        # It is explicitly for an already paid-for run from a previous commit.
        with ExitStack() as stack:
            if args.terminal_log == 'off':
                stack.enter_context(redirect_stdout(stack.enter_context(open(os.devnull,'w'))))
            failure = None
            try:
                with exclusive_run_directory(args.output_dir):
                    assemble_saved_workers(args.output_dir)
            except BaseException as error:
                failure = error
                raise
            finally:
                if not args.no_auto_archive:
                    try:
                        auto_archive(args.output_dir,args.archive_dir,
                                     frames='critical' if args.archive_frames=='auto'
                                     else args.archive_frames)
                    except Exception as error:
                        if failure is None:
                            raise
                        print('[HA-VLN] Recovery archive failed: '+str(error),
                              file=sys.stderr,flush=True)
        return
    if not math.isfinite(args.progress_interval) or not 0 <= args.progress_interval <= 60:
        parser.error('--progress-interval must be a finite number between 0 and 60 seconds')
    if args.episode_limit is not None and args.episode_limit < 1:
        parser.error('--episode-limit must be positive')
    if not 1 <= args.batch <= 32:
        parser.error('--batch must be between 1 and 32 processes per GPU')
    if len(set(args.splits)) != len(args.splits):
        parser.error('splits must be distinct')
    if len(set(args.gpu_ids)) != len(args.gpu_ids) or any(g < 0 for g in args.gpu_ids):
        parser.error('GPU IDs must be distinct and nonnegative')
    config = load_config(args.config, model_mode=getattr(args, 'model_mode', None))
    if args.max_steps is not None:
        if not 1 <= args.max_steps <= 500:
            parser.error('--max-steps must be between 1 and 500')
        config['runtime']['max_steps'] = args.max_steps
    # Suppress ONLY normal parent stdout. Child worker stdout/stderr still
    # goes to worker-<ID>.log; errors remain visible on parent stderr.
    with ExitStack() as stack:
        if args.terminal_log == 'off':
            null_output = stack.enter_context(open(os.devnull, 'w'))
            stack.enter_context(redirect_stdout(null_output))
        failure = None
        try:
            with exclusive_run_directory(args.output_dir):
                export(args, config)
        except BaseException as error:
            failure = error
            raise
        finally:
            if not args.no_auto_archive:
                frames = ('all' if args.episode_limit == 1 else 'critical') if args.archive_frames == 'auto' else args.archive_frames
                try:
                    auto_archive(args.output_dir, args.archive_dir, frames=frames)
                except Exception as archive_error:
                    if failure is None:
                        raise
                    print('[HA-VLN] Diagnostic archive FAILED while handling run error: '
                          + str(archive_error), file=sys.stderr, flush=True)
