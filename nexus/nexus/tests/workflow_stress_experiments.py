"""Opt-in deep/wide script experiment; excluded from normal pytest collection.

Run with --root NEW_DIRECTORY --evidence REPORT_JSON. Uses only controlled
Python applications and a private generic queue, never a host Slurm command.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import pickle
import signal
import time

import pytest

from .workflow_support import read_simulation_state

from .test_workflow_dags import combined_graph
from .test_workflow_recovery import (require_precondition, start_driver, starts,
                                     stop_owned_processes, wait_for)
from .test_workflow_slurm import emulated_queue


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    graph = combined_graph()
    assert len(graph) == 76
    nodes = []
    expected = {}
    for index, (label, parents) in enumerate(graph.items(), 1):
        dependencies = []
        expected[label] = index
        for parent_index, parent in enumerate(parents):
            results = ['value', 'artifact'] if parent_index == 0 else ['artifact']
            dependencies.append({'producer': parent, 'results': results})
            expected[label] += len(results) * expected[parent]
        if label in ('A7_0', 'C7_0'):
            dependencies.append({'producer': label[0]+'1_0', 'results': ['other']})
        nodes.append({'label': label, 'seed': index, 'dependencies': dependencies})
    extra = [
        {'label': 'new_root', 'seed': 1001},
        {'label': 'new_join', 'seed': 1003, 'dependencies': [
            {'producer': 'A7_0', 'results': ['value', 'artifact']},
            {'producer': 'new_root', 'results': ['artifact']}]},
    ]
    expected['new_root'] = 1001
    expected['new_join'] = 1003 + 2*expected['A7_0'] + 1001
    patch = pytest.MonkeyPatch()
    fixture = emulated_queue.__wrapped__(root, patch)
    queue = next(fixture)
    drivers = []
    report = {'root': str(root), 'base_nodes': 76, 'final_nodes': 78,
              'base_depth': 7, 'base_roots': 4, 'base_components': 3,
              'backend': 'private_generic_slurm', 'status': 'running'}
    began = time.monotonic()
    try:
        def manifest(case, entries):
            case.mkdir(exist_ok=True)
            path = case/'manifest.json'
            path.write_text(json.dumps({'backend': 'generic_slurm',
                                        'driver_timeout': 600, 'nodes': entries}))
            return path
        def validate(case):
            layout = json.loads((case/'layout.json').read_text())
            actual = {label: json.loads(Path(row['result']).read_text())['value']
                      for label, row in layout.items()}
            assert actual == expected
            assert Counter(e['label'] for e in starts(case)) == Counter({label: 1 for label in expected})
            records = [row for row in queue('inspect')['jobs'].values()
                       if Path(row['cwd']).is_relative_to(case)]
            assert len(records) == 78 and all(r['state'] == 'CD' and r['starts'] == 1 for r in records)
            return {'values': actual, 'jobs': len(records),
                    'application_counts': dict(Counter(e['label'] for e in starts(case)))}

        reference = root/'reference'
        final_nodes = list(reversed(extra + nodes))
        reference_manifest = manifest(reference, final_nodes)
        uninterrupted = start_driver(reference, reference_manifest, 'uninterrupted')
        drivers.append(uninterrupted)
        require_precondition(uninterrupted.wait(timeout=600) == 0,
                             (reference/'uninterrupted.log').read_text()[-4000:])
        report['reference'] = validate(reference)

        case = root/'interrupted'
        partial = json.loads(json.dumps(nodes))
        for entry in partial:
            if entry['label'] == 'A3_0':
                entry['gate'] = str(case/'release')
        script = manifest(case, partial)
        first = start_driver(case, script, 'first')
        drivers.append(first)
        layout = wait_for(lambda: json.loads((case/'layout.json').read_text()), timeout=60)
        def independent_components_finished():
            require_precondition(first.poll() is None, (case/'first.log').read_text()[-4000:])
            labels = {e['label'] for e in starts(case)}
            return ('A3_0' in labels and
                    all(Path(layout[label]['result']).is_file() for label in ('B7_0', 'C7_0')))
        wait_for(independent_components_finished, timeout=180)
        saved = read_simulation_state(layout['A3_0']['image'])
        require_precondition(saved.submitted and saved.process_id is not None,
                             'gated internal node has no durable scheduler identity')
        observed = queue('inspect')['jobs'][str(saved.process_id)]
        require_precondition(observed['state'] == 'R', 'internal node must still run at controller kill')
        report['kill'] = {'controller_pid': first.pid, 'node': 'A3_0',
                          'scheduler_id': saved.process_id,
                          'completed_other_components': ['B', 'C'],
                          'application_starts_before_kill': len(starts(case))}
        first.kill()
        require_precondition(first.wait(timeout=15) == -signal.SIGKILL, 'controller-only SIGKILL')
        # Extend the unfinished component while retaining independent finished ones.
        for entry in final_nodes:
            if entry['label'] == 'A3_0':
                entry['gate'] = str(case/'release')
        manifest(case, final_nodes)
        resumed = start_driver(case, script, 'resumed-and-extended')
        drivers.append(resumed)
        wait_for(lambda: (case/'driver_reconstructed').read_text() == str(resumed.pid), timeout=60)
        wait_for(lambda: (case/'runs/new_root/new_root.result.json').is_file(), timeout=60)
        assert queue('inspect')['jobs'][str(saved.process_id)]['starts'] == 1
        (case/'release').touch()
        assert resumed.wait(timeout=600) == 0, (case/'resumed-and-extended.log').read_text()[-4000:]
        report['resumed'] = validate(case)
        unchanged = start_driver(case, script, 'unchanged')
        drivers.append(unchanged)
        assert unchanged.wait(timeout=120) == 0
        assert validate(case) == report['resumed']
        report['status'] = 'passed'
    except BaseException as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        for case in (root/'reference', root/'interrupted'):
            if case.exists():
                stop_owned_processes(case, drivers)
        try:
            next(fixture)
        except StopIteration:
            pass
        patch.undo()
        report['elapsed_seconds'] = time.monotonic() - began
        (root/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        args.evidence.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps({'status': report['status'], 'root': str(root),
                          'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
