# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

import numpy as np

from .observables import get_n, get_p
from .defects  import defectsF, defectsJ
# remember that efn and efp are zero at equilibrium

def getFandJ_eq(sys, v):
    Nx, Ny = sys.xpts.shape[0], sys.ypts.shape[0]
    Num = Nx * Ny
    # triplet (COO) blocks for the sparse Jacobian, concatenated at the end.
    # Entry order matches the old list-based code exactly (site-major, columns
    # in original order), so the assembled matrix is bit identical -- gated by
    # tests/test_assembly_equality.py.
    rows_blocks = []
    cols_blocks = []
    data_blocks = []

    def add_block(row_off, col_arrays, data_arrays):
        k = len(col_arrays)
        rows_blocks.append(np.repeat(row_off, k))
        cols_blocks.append(np.stack(col_arrays, axis=1).ravel())
        data_blocks.append(np.stack(data_arrays, axis=1).ravel())

    # right hand side vector
    vec = np.zeros((Nx*Ny,))

    ###########################################################################
    #                     organization of the Jacobian matrix                 #
    ###########################################################################
    # A site with coordinates (i,j) corresponds to a site number s as follows:
    # j = s//Nx
    # i = s - j*Nx
    #
    # Row for v_s
    # ----------------------------
    # fv_row = s
    #
    # Columns for v_s
    # -------------------------------
    # v_s_col = s
    # v_sp1_col = s+1
    # v_sm1_col = s-1
    # v_spN_col = s + Nx
    # v_smN_col = s - Nx

    def laplacian(vsmN, vsm1, vs, vsp1, vspN, dxm1, dx, dym1, dy, dxbar, dybar):
        res = ((vs - vsm1) / dxm1 - (vsp1 - vs) / dx) / dxbar\
            + ((vs - vsmN) / dym1 - (vspN - vs) / dy) / dybar
        return res

    ###########################################################################
    #                     For all sites in the system                         #
    ###########################################################################
    # carrier densities
    n = sys.Nc * np.exp(+sys.bl + v)
    p = sys.Nv * np.exp(-sys.Eg - sys.bl - v)

    # bulk charges
    rho = sys.rho - n + p
    drho_dv = -n - p

    # charge defects
    if len(sys.defects_list) != 0:
        defectsF(sys, sys.defects_list, n, p, rho)
        defectsJ(sys, sys.defects_list, n, p, drho_dv)

    # cached inner-site geometry (A.1): flattened site grid + lattice distances
    # with the abrupt-BC dybar patch, precomputed once per system in Builder.
    geom = sys._inner_geometry()
    _sites = geom['_sites']

    ###########################################################################
    #       inside the system: 0 < i < Nx-1 and 0 <= j <= Ny-1                  #
    ###########################################################################

    # list of the sites inside the system, and their lattice distances
    sites = geom['sites']
    dx, dxm1 = geom['dx'], geom['dxm1']
    dy, dym1 = geom['dy'], geom['dym1']
    dxbar, dybar = geom['dxbar'], geom['dybar']

    #------------------------------ fv ----------------------------------------
    eps_m1x = .5 * (sys.epsilon[sites-1] + sys.epsilon[sites])
    eps_p1x = .5 * (sys.epsilon[sites+1] + sys.epsilon[sites])
    eps_m1y = .5 * (sys.epsilon[(sites-Nx) % Num] + sys.epsilon[sites])
    eps_p1y = .5 * (sys.epsilon[(sites+Nx) % Num] + sys.epsilon[sites])

    fvx = (eps_m1x*(v[sites] - v[sites-1]) / dxm1 - eps_p1x*(v[sites+1] - v[sites])/dx) / dxbar
    fvy = (eps_m1y*(v[sites] - v[(sites-Nx) % Num])/dym1 - eps_p1y*(v[(sites+Nx) % Num] - v[sites])/dy) / dybar
    fv = fvx + fvy - rho[sites]
    # update the vector rows for the inner part of the system
    vec[sites] = fv

    #-------------------------- fv derivatives --------------------------------
    dvmN = -eps_m1y*1./(dym1 * dybar)
    dvm1 = -eps_m1x*1./(dxm1 * dxbar)
    dv = eps_m1x/(dxm1*dxbar) + eps_p1x/(dx*dxbar) + eps_m1y/(dym1*dybar) + eps_p1y/(dy*dybar) - drho_dv[sites]
    dvp1 = -eps_p1x*1./(dx * dxbar)
    dvpN = -eps_p1y*1./(dy * dybar)

    # update the sparse matrix row and columns for the inner part of the system
    add_block(sites,
              [(sites-Nx) % Num, sites-1, sites, sites+1, (sites+Nx) % Num],
              [dvmN, dvm1, dv, dvp1, dvpN])


    ###########################################################################
    #                   left contact: i = 0 and 0 <= j <= Ny-1                #
    ###########################################################################
    # list of the sites on the left side
    sites = _sites[:, 0].flatten()

    if sys.contacts_bcs[0] == "Neutral":
        # update vector with no surface charges
        vec[sites] = v[sites+1]-v[sites]
        # update Jacobian
        dv = -np.ones(len(sites),)
        dvp1 = np.ones(len(sites),)
        add_block(sites, [sites, sites+1], [dv, dvp1])

    if sys.contacts_bcs[0] == "Ohmic" or sys.contacts_bcs[0] == "Schottky":
        # update vector with zeros
        vec[sites] = 0
        # update Jacobian
        add_block(sites, [sites], [np.ones((len(sites,)))])


    ###########################################################################
    #                 right contact: i = Nx-1 and 0 <= j <= Ny-1              #
    ###########################################################################
    # list of the sites on the right side
    sites = _sites[:, Nx-1].flatten()

    if sys.contacts_bcs[1] == "Neutral":
        # update vector with no surface charges
        vec[sites] = v[sites-1]-v[sites-2]
        # update Jacobian
        dv = np.ones(len(sites),)
        dvm1 = -np.ones(len(sites),)
        add_block(sites, [sites-1, sites], [dvm1, dv])

    if sys.contacts_bcs[1] == "Ohmic" or sys.contacts_bcs[1] == "Schottky":
        # update vector with zeros
        vec[sites] = 0
        # update Jacobian
        add_block(sites, [sites], [np.ones((len(sites,)))])

    rows = np.concatenate(rows_blocks)
    columns = np.concatenate(cols_blocks)
    data = np.concatenate(data_blocks)

    return vec, rows, columns, data
