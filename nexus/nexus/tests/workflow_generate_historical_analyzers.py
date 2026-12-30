"""Make unchanged old Pwscf analyzer caches from recorded output, without running QE."""
from pathlib import Path
import hashlib
import importlib
import importlib.metadata
import json
import os
import shutil
import sys

layout = os.environ['NEXUS_WORKFLOW_OLD_LAYOUT']
prefix = '' if layout == 'legacy' else 'nexus.'
base = importlib.import_module(prefix + 'nexus_base')
pwscf = importlib.import_module(prefix + 'pwscf')
inputs = importlib.import_module(prefix + 'pwscf_input')
machines = importlib.import_module(prefix + 'machines')
analyzers = importlib.import_module(prefix + 'pwscf_analyzer')
source = Path(os.environ['NEXUS_WORKFLOW_EXPECTED_SOURCE']).resolve()
for module in (base, pwscf, inputs, machines, analyzers):
    assert Path(module.__file__).resolve().is_relative_to(source)
config = base.nexus_core
config.local_directory  = '.'
config.remote_directory = '.'
config.runs             = ''
config.results          = 'results'
recorded = Path(os.environ['NEXUS_WORKFLOW_RECORDED_RELAX'])
directory = Path('relax')
directory.mkdir()
for name in ('relax.in', 'relax.out', 'relax.err'):
    shutil.copyfile(recorded / name, directory / name)
input = inputs.PwscfInput(str(directory / 'relax.in'))
producer = pwscf.Pwscf(
                      identifier = 'relax',
                      path       = 'relax',
                      input      = input,
                      system     = input.return_system(C=4),
                      job        = machines.job(machine='ws1', cores=1, serial=True)
                      )
analyzer = analyzers.PwscfAnalyzer(producer, analyze=True)
assert len(analyzer.structures) > 1
Path(producer.imresdir).mkdir(parents=True)
producer.save_analyzer_image(analyzer)
result = producer.get_result('structure', None).structure
result.change_units('B')
report = {
    'source_revision': os.environ['NEXUS_WORKFLOW_OLD_REVISION'],
    'layout': layout,
    'python': sys.version,
    'packages': {name: importlib.metadata.version(name) for name in
                 ('numpy', 'scipy', 'h5py', 'matplotlib', 'pytest', 'pytest-order')},
    'generator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'source_origins': {module.__name__: module.__file__
                       for module in (base, pwscf, inputs, machines, analyzers)},
    'scientific_executable_invoked': False,
    'state_files_rewritten': False,
    'fixture_kind': 'genuine_old_analyzer_of_existing_recorded_relaxation',
    'analyzer_image': str(Path(producer.imresdir) / producer.analyzer_image),
    'expected': {'elem': list(result.elem), 'pos_bohr': result.pos.tolist(),
                 'axes_bohr': result.axes.tolist(),
                 'energy_Ry': float(analyzer.E),
                 'relaxation_steps': len(analyzer.structures)},
    'recorded_input_sha256': hashlib.sha256((recorded/'relax.in').read_bytes()).hexdigest(),
    'recorded_output_sha256': hashlib.sha256((recorded/'relax.out').read_bytes()).hexdigest(),
}
report['files'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in Path('.').rglob('*') if path.is_file()}
Path('provenance.json').write_text(json.dumps(report, indent=2)+'\n')
print(json.dumps(report), flush=True)
