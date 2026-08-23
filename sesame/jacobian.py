import numpy as np

from .observables import *
from .defects  import defectsJ


def getJ(sys, v, efn, efp):
    ###########################################################################
    #                     organization of the Jacobian matrix                 #
    ###########################################################################
    # A site with coordinates (i,j) corresponds to a site number s as follows:
    # j = s//Nx
    # i = s - j*Nx
    #
    # Rows for (efn_s, efp_s, v_s)
    # ----------------------------
    # fn_row = 3*s
    # fp_row = 3*s+1
    # fv_row = 3*s+2
    #
    # Columns for (efn_s, efp_s, v_s)
    # -------------------------------
    # efn_smN_col = 3*(s-Nx)
    # efn_sm1_col = 3*(s-1)
    # efn_s_col = 3*s
    # efn_sp1_col = 3*(s+1)
    # efn_spN_col = 3*(s+Nx)
    #
    # efp_smN_col = 3*(s-Nx)+1
    # efp_sm1_col = 3*(s-1)+1
    # efp_s_col = 3*s+1
    # efp_sp1_col = 3*(s+1)+1
    # efp_spN_col = 3*(s+Nx)+1
    #
    # v_smN_col = 3*(s-Nx)+2
    # v_sm1_col = 3*(s-1)+2
    # v_s_col = 3*s+2
    # v_sp1_col = 3*(s+1)+2
    # v_spN_col = 3*(s+Nx)+2

    Nx, Ny = sys.xpts.shape[0], sys.ypts.shape[0]
    Num = Nx * Ny

    ###########################################################################
    #                     For all sites in the system                         #
    ###########################################################################
    # carrier densities
    n = sys.Nc * np.exp(+sys.bl + efn + v)
    p = sys.Nv * exp(-sys.Eg - sys.bl - efp - v)

    # bulk charges
    drho_defn_s = - n
    drho_defp_s = - p
    drho_dv_s = - n - p

    # derivatives of the bulk recombination rates
    dr_defn_s, dr_defp_s, dr_dv_s = get_bulk_rr_derivs(sys, n, p)

    # charge defects
    if len(sys.defects_list) != 0:
        defectsJ(sys, sys.defects_list, n, p, drho_dv_s, drho_defn_s, drho_defp_s, dr_defn_s, dr_defp_s, dr_dv_s)

    # cached inner-site geometry: the flattened site grid and the lattice
    # distances (with the abrupt-BC dybar patch) are precomputed once per
    # system in Builder._inner_geometry (A.1) instead of on every call.
    geom = sys._inner_geometry()
    _sites = geom['_sites']

    ###########################################################################
    #             NumPy-native triplet (COO) assembly (A.2)                   #
    ###########################################################################
    # Each stencil block contributes, for m sites, k entries per site. We build
    # the row/column/value arrays for the block as ndarrays and stack them; a
    # single concatenate at the end yields the COO triplets. The entry order
    # within a block is site-major with the columns in the exact order the old
    # list-based code used, so the assembled matrix (including scipy's summing
    # of duplicate (row,col) pairs from the periodic %-indexing) is bit
    # identical -- this is gated by tests/test_assembly_equality.py.
    rows_blocks = []
    cols_blocks = []
    data_blocks = []

    def add_block(row_off, col_arrays, data_arrays):
        k = len(col_arrays)
        rows_blocks.append(np.repeat(row_off, k))
        cols_blocks.append(np.stack(col_arrays, axis=1).ravel())
        data_blocks.append(np.stack(data_arrays, axis=1).ravel())

    def f_derivatives(carriers, djx_s, djx_sm1, djy_s, djy_smN, dxbar, dybar, sites):
        # The function is written with p indices but is valid for both n and p

        # currents derivatives
        djx_s_def_s, djx_s_def_sp1, djx_s_dv_s, djx_s_dv_sp1 = djx_s
        djx_sm1_def_sm1, djx_sm1_def_s, djx_sm1_dv_sm1, djx_sm1_dv_s = djx_sm1
        djy_s_def_s, djy_s_def_spN, djy_s_dv_s, djy_s_dv_spN = djy_s
        djy_smN_def_smN, djy_smN_def_s, djy_smN_dv_smN, djy_smN_dv_s = djy_smN

        # compute the derivatives of fp
        def_smN = - djy_smN_def_smN / dybar
        dv_smN = - djy_smN_dv_smN / dybar

        def_sm1 = - djx_sm1_def_sm1 / dxbar
        dv_sm1 = - djx_sm1_dv_sm1 / dxbar

        dv_s = (djx_s_dv_s - djx_sm1_dv_s) / dxbar + \
               (djy_s_dv_s - djy_smN_dv_s) / dybar
        if carriers == 'holes':
            defn_s = dr_defn_s[sites]
            defp_s = (djx_s_def_s - djx_sm1_def_s) / dxbar + \
                     (djy_s_def_s - djy_smN_def_s) / dybar + dr_defp_s[sites]
            dv_s = dv_s + dr_dv_s[sites]
        if carriers == 'electrons':
            defn_s = (djx_s_def_s - djx_sm1_def_s) / dxbar + \
                     (djy_s_def_s - djy_smN_def_s) / dybar - dr_defn_s[sites]
            defp_s = - dr_defp_s[sites]
            dv_s = dv_s - dr_dv_s[sites]

        def_sp1 = djx_s_def_sp1 / dxbar
        dv_sp1 = djx_s_dv_sp1 / dxbar

        def_spN = djy_s_def_spN / dybar
        dv_spN = djy_s_dv_spN / dybar

        return def_smN, dv_smN, def_sm1, dv_sm1, defn_s, defp_s, dv_s, \
               def_sp1, dv_sp1, def_spN, dv_spN

    def fv_derivatives(dx, dy, dxm1, dym1, dxbar, dybar, epsilon, sites):
        # dxbar/dybar are the cached, already inf-patched averages (A.1).

        eps_m1x = .5 * (epsilon[sites - 1] + epsilon[sites])
        eps_p1x = .5 * (epsilon[sites + 1] + epsilon[sites])
        eps_m1y = .5 * (epsilon[(sites - Nx) % (Nx*Ny)] + epsilon[sites])
        eps_p1y = .5 * (epsilon[(sites + Nx) % (Nx*Ny)] + epsilon[sites])


        dvmN = -eps_m1y * 1. / (dym1 * dybar)
        dvm1 = -eps_m1x * 1. / (dxm1 * dxbar)
        dv = eps_m1x / (dxm1 * dxbar) + eps_p1x / (dx * dxbar) + eps_m1y / (dym1 * dybar) + eps_p1y / (dy * dybar) - \
             drho_dv_s[sites]
        dvp1 = -eps_p1x * 1. / (dx * dxbar)
        dvpN = -eps_p1y * 1. / (dy * dybar)
        defn = - drho_defn_s[sites]
        defp = - drho_defp_s[sites]

        return dvmN, dvm1, dv, defn, defp, dvp1, dvpN


    ###########################################################################
    #       inside the system: 0 < i < Nx-1 and 0 <= j <= Ny-1                #
    ###########################################################################
    # We compute fn, fp, fv derivatives. Those functions are only defined on the
    # inner part of the system. All the edges containing boundary conditions.

    # list of the sites inside the system, and their lattice distances
    sites = geom['sites']
    dx, dxm1 = geom['dx'], geom['dxm1']
    dy, dym1 = geom['dy'], geom['dym1']
    dxbar, dybar = geom['dxbar'], geom['dybar']

    # ------------------------ fn derivatives ----------------------------------
    # get the derivatives of jx_s, jx_sm1, jy_s, jy_smN
    djx_s = get_jn_derivs(sys, efn, v, sites, sites + 1, dx)
    djx_sm1 = get_jn_derivs(sys, efn, v, sites - 1, sites, dxm1)

    djy_s = get_jn_derivs(sys, efn, v, sites, (sites + Nx) % Num , dy)
    djy_smN = get_jn_derivs(sys, efn, v, (sites - Nx) % Num, sites, dym1)

    defn_smN, dv_smN, defn_sm1, dv_sm1, defn_s, defp_s, dv_s, defn_sp1, dv_sp1, \
    defn_spN, dv_spN = \
        f_derivatives('electrons', djx_s, djx_sm1, djy_s, djy_smN, dxbar, dybar, sites)

    add_block(3 * sites,
              [3 * ((sites - Nx)%Num), 3 * ((sites - Nx)%Num) + 2, 3 * (sites - 1), 3 * (sites - 1) + 2,
               3 * sites, 3 * sites + 1, 3 * sites + 2, 3 * (sites + 1), 3 * (sites + 1) + 2,
               3 * ((sites + Nx)%Num), 3 * ((sites + Nx)%Num) + 2],
              [defn_smN, dv_smN, defn_sm1, dv_sm1, defn_s, defp_s, dv_s,
               defn_sp1, dv_sp1, defn_spN, dv_spN])

    # ------------------------ fp derivatives ----------------------------------
    # get the derivatives of jx_s, jx_sm1, jy_s, jy_smN
    djx_s = get_jp_derivs(sys, efp, v, sites, sites + 1, dx)
    djx_sm1 = get_jp_derivs(sys, efp, v, sites - 1, sites, dxm1)

    djy_s = get_jp_derivs(sys, efp, v, sites, (sites + Nx) % Num, dy)
    djy_smN = get_jp_derivs(sys, efp, v, (sites - Nx) % Num, sites, dym1)

    defp_smN, dv_smN, defp_sm1, dv_sm1, defn_s, defp_s, dv_s, defp_sp1, dv_sp1, \
    defp_spN, dv_spN = \
        f_derivatives('holes', djx_s, djx_sm1, djy_s, djy_smN, dxbar, dybar, sites)

    add_block(3 * sites + 1,
              [3 * ((sites - Nx)%Num) + 1, 3 * ((sites - Nx)%Num) + 2, 3 * (sites - 1) + 1, 3 * (sites - 1) + 2,
               3 * sites, 3 * sites + 1, 3 * sites + 2, 3 * (sites + 1) + 1, 3 * (sites + 1) + 2,
               3 * ((sites + Nx)%Num) + 1, 3 * ((sites + Nx)%Num) + 2],
              [defp_smN, dv_smN, defp_sm1, dv_sm1, defn_s, defp_s, dv_s,
               defp_sp1, dv_sp1, defp_spN, dv_spN])

    # ---------------- fv derivatives inside the system ------------------------
    dvmN, dvm1, dv, defn, defp, dvp1, dvpN = \
        fv_derivatives(dx, dy, dxm1, dym1, dxbar, dybar, sys.epsilon, sites)

    add_block(3 * sites + 2,
              [3 * ((sites - Nx)%Num) + 2, 3 * (sites - 1) + 2, 3 * sites, 3 * sites + 1, 3 * sites + 2,
               3 * (sites + 1) + 2, 3 * ((sites + Nx)%Num) + 2],
              [dvmN, dvm1, defn, defp, dv, dvp1, dvpN])

    ###########################################################################
    #                 left boundary: i = 0 and 0 <= j <= Ny-1                 #
    ###########################################################################
    # We compute an, ap, av derivatives. Those functions are only defined on the
    # left boundary of the system.

    # list of the sites on the left side
    sites = _sites[:, 0].flatten()

    # -------------------------- an derivatives --------------------------------
    defn_s, defn_sp1, dv_s, dv_sp1 = get_jn_derivs(sys, efn, v, sites, sites + 1, sys.dx[0])

    defn_s = defn_s - sys.Scn[0] * n[sites]
    dv_s = dv_s - sys.Scn[0] * n[sites]

    add_block(3 * sites,
              [3 * sites, 3 * sites + 2, 3 * (sites + 1), 3 * (sites + 1) + 2],
              [defn_s, dv_s, defn_sp1, dv_sp1])

    # -------------------------- ap derivatives --------------------------------
    defp_s, defp_sp1, dv_s, dv_sp1 = get_jp_derivs(sys, efp, v, sites, sites + 1, sys.dx[0])
    defp_s = defp_s - sys.Scp[0] * p[sites]
    dv_s = dv_s - sys.Scp[0] * p[sites]

    add_block(3 * sites + 1,
              [3 * sites + 1, 3 * sites + 2, 3 * (sites + 1) + 1, 3 * (sites + 1) + 2],
              [defp_s, dv_s, defp_sp1, dv_sp1])

    # -------------------------- av derivatives --------------------------------
    add_block(3 * sites + 2, [3 * sites + 2], [np.ones(len(sites))])

    ###########################################################################
    #                right boundary: i = Nx-1 and 0 <= j <= Ny-1                #
    ###########################################################################
    # We compute bn, bp, bv derivatives. Those functions are only defined on the
    # right boundary of the system.

    # list of the sites on the right side
    sites = _sites[:, Nx - 1].flatten()

    # -------------------------- bn derivatives --------------------------------
    defn_sm1, defn_s, dv_sm1, dv_s = get_jn_derivs(sys, efn, v, sites - 1, sites, sys.dx[-1])
    defn_s = defn_s + sys.Scn[1] * n[sites]
    dv_s = dv_s + sys.Scn[1] * n[sites]

    add_block(3 * sites,
              [3 * (sites - 1), 3 * (sites - 1) + 2, 3 * sites, 3 * sites + 2],
              [defn_sm1, dv_sm1, defn_s, dv_s])

    # -------------------------- bp derivatives --------------------------------
    defp_sm1, defp_s, dv_sm1, dv_s = get_jp_derivs(sys, efp, v, sites - 1, sites, sys.dx[-1])
    defp_s = defp_s + sys.Scp[1] * p[sites]
    dv_s = dv_s + sys.Scp[1] * p[sites]

    add_block(3 * sites + 1,
              [3 * (sites - 1) + 1, 3 * (sites - 1) + 2, 3 * sites + 1, 3 * sites + 2],
              [defp_sm1, dv_sm1, defp_s, dv_s])

    # -------------------------- bv derivatives --------------------------------
    add_block(3 * sites + 2, [3 * sites + 2], [np.ones(len(sites))])

    rows = np.concatenate(rows_blocks)
    columns = np.concatenate(cols_blocks)
    data = np.concatenate(data_blocks)

    return rows, columns, data
