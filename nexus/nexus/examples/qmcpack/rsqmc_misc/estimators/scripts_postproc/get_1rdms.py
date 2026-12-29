#!/usr/bin/env python

import numpy as np
from nexus.estimator_hdf import read_density_matrices
from argparse import ArgumentParser
import sys

class OneReducedDensityMatrix:
    def __init__(self):
        self.hname     = 'none'   # path/to/qmcpack.stat.h5
        self.is_valid  = False
        self.rdm_u     = 0        # up   channel
        self.rdm_u_err = 0
        self.rdm_d     = 0        # down channel
        self.rdm_d_err = 0
    # End function

    # Read a qmcpack.stat.h5 file and read the average 1rdms into numpy arrays
    def read_qmcpack_stath5(self, hname, name=None):
        # Open the file, extract the arrays
        self.hname = hname
        records = read_density_matrices(hname, name=name, legacy_types={'OneBodyDensityMatrices': 'OneBodyDensityMatrices'})
        if len(records) != 1:
            raise ValueError(f'Expected one 1RDM estimator in {hname}: {list(records)}')
        record = next(iter(records.values()))
        channels = {}
        for name, channel in record['channels'].items():
            species = channel.get('species_name', name)
            label = {'up': 'u', 'down': 'd'}.get(species, species)
            if label in ('u', 'd'):
                if channel['layout'] != 'dense':
                    raise ValueError('This plotting example requires dense 1RDM channels')
                blocks = channel['blocks'][0]['values']
                if len(blocks) < 2:
                    raise ValueError('At least two 1RDM blocks are required')
                if np.iscomplexobj(blocks):
                    raise ValueError('This plotting example requires real 1RDM channels')
                # Hermitian projection must precede estimation of the errors.
                blocks = 0.5 * (blocks + blocks.swapaxes(-1, -2))
                channels[label] = (blocks.mean(axis=0), blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks)))
        if set(channels) != {'u', 'd'}:
            raise ValueError('This plotting example requires up and down species')
        self.rdm_u, self.rdm_u_err = channels['u']
        self.rdm_d, self.rdm_d_err = channels['d']
        print(f"Read {hname}")
        print(f"Traces: up {np.trace(self.rdm_u):.8f}, down {np.trace(self.rdm_d):.8f}")

        self.is_valid = True
    # End function


    # Print the array
    def pprint(self, channel):
        if channel == "up":
            for i in range(self.rdm_u.shape[0]):
                txt = ""
                for j in range(self.rdm_u.shape[1]):
                    txt += f"{self.rdm_u[i,j]:12.8e} "
                print(txt)
        elif channel == "down":
            for i in range(self.rdm_d.shape[0]):
                txt = ""
                for j in range(self.rdm_d.shape[1]):
                    txt += f"{self.rdm_d[i,j]:12.8e} "
                print(txt)
    # End function


    # Write the array and errors
    def write(self, channel):
        with (
            open("1rdm_"+channel+".dat", mode="w")     as fa,
            open("1rdm_"+channel+"_err.dat", mode="w") as fe,
            ):
            if channel == "up":
                arr = np.copy(self.rdm_u)
                err = np.copy(self.rdm_u_err)
            else:
                arr = np.copy(self.rdm_d)
                err = np.copy(self.rdm_d_err)

            print("Writing file: ", fa)
            print("Writing file: ", fe)
            for i in range(self.rdm_u.shape[0]):
                txta = ""
                txte = ""
                for j in range(self.rdm_u.shape[1]):
                    txta += f"{arr[i,j]:12.8e} "
                    txte += f"{err[i,j]:12.8e} "
                fa.write(txta + "\n")
                fe.write(txte + "\n")
    # End function
# End class



if __name__ == "__main__":

    parser = ArgumentParser(description="Export real, dense up/down 1RDM channels")
    parser.add_argument("path", help="QMCPACK stat.h5 file")
    parser.add_argument("--name", help="Estimator instance name")
    args = parser.parse_args()
    rdms = OneReducedDensityMatrix()
    rdms.read_qmcpack_stath5(args.path, args.name)
    if rdms.is_valid:
        rdms.write("up")
        rdms.write("down")
    else:
        print("It failed!")
        sys.exit()

    print("Done.")
