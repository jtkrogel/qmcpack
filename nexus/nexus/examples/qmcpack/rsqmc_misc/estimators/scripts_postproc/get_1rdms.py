#!/usr/bin/env python3
"""Export the real, dense 1RDMs from iron_ldaU_dmc.py for plot_1rdm.py."""

from argparse import ArgumentParser

import h5py
import numpy as np


def matrix_stats(blocks):
    # Each QMC block contains a square matrix in the shared B-spline basis.
    if blocks.ndim != 3 or blocks.shape[1] != blocks.shape[2] or np.iscomplexobj(blocks):
        raise ValueError("Expected real, dense 1RDMs with shape (blocks, orbitals, orbitals)")
    if len(blocks) < 2:
        raise ValueError("At least two QMC blocks are needed to estimate errors")

    # Symmetrize each block first to retain the covariance of M_ij and M_ji.
    blocks = 0.5 * (blocks + blocks.swapaxes(1, 2))
    # The standard error assumes statistically independent QMC blocks.
    return blocks.mean(axis=0), blocks.std(axis=0, ddof=1) / np.sqrt(len(blocks))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("path", help="QMCPACK stat.h5 file")
    parser.add_argument("--name", default="DensityMatrices", help="1RDM estimator name")
    args = parser.parse_args()

    # The iron input lists spin-up electrons first and spin-down electrons second.
    with h5py.File(args.path, "r") as stat:
        rdm = stat[args.name]
        up = matrix_stats(rdm["species/0/value"][()])
        down = matrix_stats(rdm["species/1/value"][()])

    for spin, (mean, error) in (("up", up), ("down", down)):
        print(f"{spin} 1RDM trace = {np.trace(mean):.8f}")
        np.savetxt(f"1rdm_{spin}.dat", mean, fmt="%.8e")
        np.savetxt(f"1rdm_{spin}_err.dat", error, fmt="%.8e")
