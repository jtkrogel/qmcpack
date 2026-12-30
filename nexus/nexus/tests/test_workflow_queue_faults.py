"""Real command-backed rejection/cancellation and fresh-controller outcomes."""
from collections import Counter
import json

import pytest
from .workflow_support import run_script, starts

from .test_workflow_slurm import emulated_queue


def test_rejected_submission_can_retry_after_queue_recovers(tmp_path, emulated_queue):
    # A rejected request has no running job to wait for. The next
    # controller must be able to submit it.
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'backend': 'generic_slurm', 'nodes': [{'label': 'A', 'seed': 5}]}))
    emulated_queue('configure', {'reject_submit': True})
    with pytest.raises((RuntimeError, SystemExit)):
        run_script(tmp_path, manifest, 'rejected')
    assert len(emulated_queue('inspect')['jobs'])==0 and len(starts(tmp_path))==0
    emulated_queue('configure', {'reject_submit': False})
    run_script(tmp_path, manifest, 'queue-recovered')
    assert Counter(e['label'] for e in starts(tmp_path)) == Counter(A=1)
    assert len(emulated_queue('inspect')['jobs']) == 1
