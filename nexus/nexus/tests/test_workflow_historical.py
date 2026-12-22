"""Current recovery/extension from unmodified images made by real old engines."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from .test_workflow_recovery import SOURCE_ROOT, starts

FIXTURES=Path(__file__).with_name('historical_workflow_files')
CASES=[prefix+'_'+boundary for prefix in ('pre_package','pre_timestamps')
       for boundary in ('setup','finished','completed')]


@pytest.mark.parametrize('case',CASES)
def test_historical_resume_and_extend(tmp_path,case):
    original=FIXTURES/case
    provenance=json.loads((original/'provenance.json').read_text())
    assert provenance['state_files_rewritten'] is False
    for filename,digest in provenance['files'].items():
        assert hashlib.sha256((original/filename).read_bytes()).hexdigest()==digest
    shutil.copytree(original,tmp_path,dirs_exist_ok=True)
    manifest=tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'nodes':[
        {'label':'D','seed':11,'dependencies':[
            {'producer':'B','results':['value','artifact']},
            {'producer':'C','results':['artifact']}]},
        {'label':'A','seed':5},
        {'label':'C','seed':7},
        {'label':'B','seed':3,'dependencies':[
            {'producer':'A','results':['value','artifact']}]},
    ]}))
    environment=os.environ.copy()
    environment['PYTHONPATH']=os.pathsep.join([str(SOURCE_ROOT),str(Path(__file__).parent)])
    environment.pop('NEXUS_WORKFLOW_OLD_LAYOUT',None)
    environment['MPLCONFIGDIR']=str(tmp_path/'matplotlib')
    command=[sys.executable,'-B','-m','nexus.tests.workflow_driver',
             '--root',str(tmp_path),'--manifest',str(manifest)]
    for phase in ('resumed','unchanged'):
        with (tmp_path/(phase+'.log')).open('w') as log:
            result=subprocess.run(command,cwd=tmp_path,env=environment,
                                  stdout=log,stderr=subprocess.STDOUT,timeout=120)
        assert result.returncode==0,(tmp_path/(phase+'.log')).read_text()
        imported=json.loads((tmp_path/'driver_environment.json').read_text())
        assert Path(imported['nexus']).is_relative_to(SOURCE_ROOT)
        assert Counter(event['label'] for event in starts(tmp_path))==Counter(A=1,B=1,C=1,D=1)
        layout=json.loads((tmp_path/'layout.json').read_text())
        for label,value in {'A':5,'B':13,'C':7,'D':44}.items():
            assert json.loads(Path(layout[label]['result']).read_text())['value']==value
        join=json.loads(Path(layout['D']['input']).read_text())
        assert join['scalar_inputs']=={'B':13}
        assert join['artifact_inputs']=={'B':layout['B']['result'],'C':layout['C']['result']}
