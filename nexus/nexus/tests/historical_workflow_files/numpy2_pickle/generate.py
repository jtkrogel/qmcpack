"""Generate genuine NumPy 2 array/scalar pickles without rewriting old fixtures."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--destination', type=Path, required=True)
args = parser.parse_args()
assert np.__version__.startswith('2.')
args.destination.mkdir(parents=True, exist_ok=True)
payload = dict(matrix=np.array([[1.25, -2.5], [3.75, 0]], dtype=np.float64),
               integers=np.array([-2, 0, 2147483647], dtype=np.int32),
               labels=np.array(['Ge', 'C'], dtype='U2'),
               fortran=np.asfortranarray([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
               empty=np.empty((0, 3), dtype=np.int16),
               zero_dim=np.array(7, dtype=np.int16),
               scalars=(np.float64(2.75), np.int16(-7), np.complex128(1+2j), np.bool_(True)))
files = {}
for protocol in [4, 5]:
    path = args.destination/f'protocol{protocol}.p'
    assert not path.exists()
    path.write_bytes(pickle.dumps(payload, protocol=protocol))
    files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
record = dict(python=sys.version, numpy=np.__version__, files=files,
              generator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              scientific_executable_invoked=False, pickle_bytes_rewritten=False)
(args.destination/'provenance.json').write_text(json.dumps(record, indent=2)+'\n')
