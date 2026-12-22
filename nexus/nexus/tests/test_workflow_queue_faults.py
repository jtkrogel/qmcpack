"""Real command-backed rejection/cancellation and fresh-controller outcomes."""
from collections import Counter
import json
from pathlib import Path

import pytest

from .test_workflow_recovery import (require_precondition, start_driver, starts,
                                     stop_owned_processes, wait_for)
from .test_workflow_slurm import emulated_queue


def test_cancelled_application_blocks_consumer_and_failure_survives_restart(tmp_path, emulated_queue):
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'expect_complete': False,
        'nodes': [
            {'label': 'A', 'seed': 5, 'gate': str(tmp_path/'release')},
            {'label': 'B', 'seed': 3, 'dependencies': [
                {'producer': 'A', 'results': ['value', 'artifact']}]},
            {'label': 'independent', 'seed': 7},
        ]}))
    drivers = []
    try:
        first = start_driver(tmp_path, manifest, 'first')
        drivers.append(first)
        wait_for(lambda: any(e['label'] == 'A' for e in starts(tmp_path)), timeout=30)
        records = emulated_queue('inspect')['jobs']
        identifier = next(row['id'] for row in records.values() if Path(row['cwd']).name == 'A')
        emulated_queue('scancel', identifier)
        assert first.wait(timeout=60) == 0, (tmp_path/'first.log').read_text()
        for phase in ('first', 'fresh'):
            if phase == 'fresh':
                resumed = start_driver(tmp_path, manifest, phase)
                drivers.append(resumed)
                assert resumed.wait(timeout=60) == 0, (tmp_path/(phase+'.log')).read_text()
            report = json.loads((tmp_path/'driver_result.json').read_text())
            assert report['A']['failed'] and not report['A']['completed']
            assert not report['B']['submitted']
            assert report['independent']['completed'] and not report['independent']['failed']
            assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1, independent=1)
            records = emulated_queue('inspect')['jobs']
            assert len(records) == 2
            assert records[str(identifier)]['state'] == 'CA'
            assert all(row['state'] not in ('PD', 'R') for row in records.values())
    finally:
        stop_owned_processes(tmp_path, drivers)


def test_rejected_submission_can_retry_after_queue_recovers(tmp_path, emulated_queue):
    manifest = tmp_path/'manifest.json'
    specification = {'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 5}]}
    manifest.write_text(json.dumps(specification))
    emulated_queue('configure', {'reject_submit': True})
    drivers = []
    try:
        rejected = start_driver(tmp_path, manifest, 'rejected')
        drivers.append(rejected)
        require_precondition(rejected.wait(timeout=30) != 0, 'submission rejection should be observable')
        require_precondition(not emulated_queue('inspect')['jobs'], 'rejected queue accepted a job')
        require_precondition(starts(tmp_path) == [], 'rejected job executed')
        emulated_queue('configure', {'reject_submit': False})
        specification.update(monitor=False, expect_complete=False)
        manifest.write_text(json.dumps(specification))
        retried = start_driver(tmp_path, manifest, 'retry-one-poll')
        drivers.append(retried)
        assert retried.wait(timeout=30) == 0
        records = emulated_queue('inspect')['jobs']
        assert len(records) == 1, 'Recovered queue did not receive the required retry'
        specification.pop('monitor')
        specification.pop('expect_complete')
        manifest.write_text(json.dumps(specification))
        final = start_driver(tmp_path, manifest, 'monitor-retry')
        drivers.append(final)
        assert final.wait(timeout=60) == 0
        assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
    finally:
        stop_owned_processes(tmp_path, drivers)
