"""Genuine old Riker/QE state migrated locally without launching QE."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil

import h5py
import numpy as np

from nexus.machines import job
from nexus.nexus_base import nexus_config
from nexus.pwscf import Pwscf
from nexus.pwscf_input import PwscfInput
from . import create_pseudo_files, isolate_nexus_core


@isolate_nexus_core
def test_native_old_scf_analysis_and_new_density_consumer(tmp_path):
    # A new density consumer must be able to use an old SCF run even
    # when QE is unavailable locally.
    original=Path(__file__).with_name('historical_workflow_files')/'native_pwscf_finished'
    provenance=json.loads((original/'provenance.json').read_text())
    assert provenance['scientific_executable_invoked'] is True
    assert provenance['state_files_rewritten'] is False
    for name,digest in provenance['files'].items():
        assert hashlib.sha256((original/name).read_bytes()).hexdigest()==digest
    case=tmp_path/'case'
    shutil.copytree(original,case)
    pseudo=Path(__file__).parents[1]/'examples/qmcpack/pseudopotentials/C.BFD.upf'
    create_pseudo_files(tmp_path,['C.BFD.upf'],[pseudo.read_text()])
    shutil.copyfile(pseudo,case/'runs/diamond/scf/C.BFD.upf')
    nexus_config.local_directory  ='.'
    nexus_config.remote_directory ='.'
    nexus_config.runs             ='runs'
    nexus_config.results          ='results'
    nexus_config.quiet            =True
    previous=os.getcwd()
    try:
        os.chdir(case)
        input=PwscfInput('runs/diamond/scf/scf.in')
        system=input.return_system(C=4)
        producer=Pwscf(
                       identifier = 'scf',
                       path       = 'diamond/scf',
                       input      = input,
                       system     = system,
                       job        = job(machine='ws1',cores=1,serial=True)
                       )
        machine=producer.job.get_machine()
        before=(set(machine.waiting),set(machine.running),set(machine.processes))
        producer.reconstruct_cascade()
        assert producer.finished and producer.got_output and not producer.analyzed
        assert not producer.failed and producer.process_id==provenance['scheduler_id']
        producer.analyze()
        assert producer.analyzed
        assert abs(producer.load_analyzer_image().energy('Ry')-provenance['energy_Ry'])<1e-6
        received_input=PwscfInput('runs/diamond/scf/scf.in')
        received_input.control.calculation='nscf'
        consumer=Pwscf(
                       identifier = 'consumer',
                       path       = 'diamond/consumer',
                       input      = received_input,
                       system     = deepcopy(system),
                       job        = job(machine='ws1',cores=1,serial=True)
                       )
        consumer.sync_from_scf=False
        consumer.depends(producer,'charge_density')
        assert producer.check_result('charge_density',consumer)
        consumer.create_directories()
        consumer.get_dependencies()
        consumer.write_inputs()
        source=Path(producer.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
        destination=Path(consumer.locdir)/'pwscf_output/pwscf.save/charge-density.hdf5'
        assert destination.is_symlink() and destination.resolve()==source.resolve()
        with h5py.File(source,'r') as expected,h5py.File(destination,'r') as actual:
            for name in ('MillerIndices','rhotot_g'):
                np.testing.assert_array_equal(actual[name][...],expected[name][...])
        written=PwscfInput(Path(consumer.locdir)/consumer.infile)
        assert written.control.calculation=='nscf' and written.system.nat==2
        assert (set(machine.waiting),set(machine.running),set(machine.processes))==before
    finally:
        os.chdir(previous)
