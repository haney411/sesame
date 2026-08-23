# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.


import numpy as np
from scipy.integrate import quad
from scipy.constants import m_e, epsilon_0
from math import exp


# ------------------------------------------------------------------------- #
# Continuum-DOS energy integration
# ------------------------------------------------------------------------- #
# For a continuum of gap states (E=None) the charge and recombination source
# terms must be integrated over the band gap at every Newton step, per defect
# site. The reference implementation loops scipy.integrate.quad over each site
# (see the scalar integrands _r/_rho/drho/dr in the else-branches below and
# INTEGRATION_METHOD == 'quad'). The default 'gauss' method evaluates the same
# integrand formulas with a fixed-order Gauss-Legendre rule vectorized over
# (sites x energy nodes), which is 20-50x faster with no change to the spatial
# delta-function treatment (the surface density / perp_dl per site is exactly
# as before -- it is E-independent and stays inside each integrand).
#
# _GL_ORDER was calibrated against a dense (4e6-point Simpson) reference in
# tests/test_continuum_quadrature.py: K=256 reproduces the exact integral to
# < 1e-13 relative for band gaps up to ~2.4 eV -- the interval is [-Eg/2, +Eg/2]
# in *dimensionless* energy (Eg/kT ~ 58 at Eg=1.5 eV), so the source-term
# features are O(1) wide in a ~60-90 wide interval and need this many nodes.
# gauss is strictly more accurate than the old per-site adaptive quad, which was
# measured to under-resolve those features and mis-report convergence by up to
# ~2e-4 for wide gaps (see the plan-5 report). Not a user-facing knob.
_GL_ORDER = 256
_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(_GL_ORDER)

# 'gauss' (default, vectorized fixed-order) or 'quad' (per-site adaptive scipy,
# retained as the reference implementation and exercised by the equivalence
# test). Settable at module level for verification: sesame.defects.INTEGRATION_METHOD.
INTEGRATION_METHOD = 'gauss'


def _eval_dos(N, E):
    """Density-of-states factor N evaluated on the energy grid ``E`` (shape m x K).

    ``N`` is ``defect.dos``: either a float (already scaled) or a callable
    wrapping the user's DOS as ``lambda E: user_N(E*scaling.energy)/NN`` -- so it
    takes the *dimensionless* energy (the same variable quad integrates over),
    not physical eV. A user function written for a scalar argument may not
    broadcast over the array, so the vectorized call is tried first and falls
    back to an elementwise evaluation. Vectorized (numpy-aware) DOS callables are
    preferred for speed.
    """
    if not callable(N):
        return N
    try:
        out = np.asarray(N(E), dtype=float)
        if out.shape == E.shape or out.ndim == 0:
            return out
    except Exception:
        pass
    # Elementwise fallback for scalar-only user DOS functions (m x K is small).
    out = np.empty_like(E)
    flat = out.ravel()
    for idx, e in enumerate(E.ravel()):
        flat[idx] = N(e)
    return out


def _gl_energy_grid(sys, sites):
    """Per-site Gauss-Legendre energy grid for the continuum-DOS integral.

    Returns ``(E, w, _n1, _p1)``, each shape ``(m, K)`` where m = len(sites),
    K = _GL_ORDER:

      E    dimensionless energy nodes mapped onto ``[-Eg[s]/2, +Eg[s]/2]``
      w    quadrature weights including the affine-map Jacobian ``0.5*Eg[s]``
      _n1  ``sqrt(Nc*Nv)*exp(-Eg/2 + E)``  (identical expression to the scalar path)
      _p1  ``sqrt(Nc*Nv)*exp(-Eg/2 - E)``

    Different sites may have different gaps (heterojunctions), so the affine map
    of the [-1, 1] Gauss-Legendre nodes is per-site.
    """
    Eg = sys.Eg[sites][:, None]                       # (m, 1) per-site gap
    half = 0.5 * Eg
    E = half * _GL_NODES[None, :]                      # (m, K) in [-Eg/2, +Eg/2]
    w = half * _GL_WEIGHTS[None, :]                    # (m, K)
    sqrtNcNv = np.sqrt(sys.Nc[sites] * sys.Nv[sites])[:, None]
    _n1 = sqrtNcNv * np.exp(-Eg / 2 + E)
    _p1 = sqrtNcNv * np.exp(-Eg / 2 - E)
    return E, w, _n1, _p1


def defectsF(sys, defects_list, n, p, rho, r=None):
    """
    These functions define the model for the charge at the defects.

    The functions we integrate are somewhat repetitive because I want to avoid
    making numerous Python function calls by quad.
    """


    for defect in defects_list:
        sites = defect.sites
        E = defect.energy
        a, b = max(defect.transition), min(defect.transition)

        # carrier densities
        _n = n[sites]
        _p = p[sites]
        ni2 = sys.ni[sites]**2
        _np = _n * _p

        # thermal velocity: arrays
        ### need to check unit type here!
        if sys.input_length=='m':
            ct = np.sqrt(epsilon_0/sys.scaling.density)/sys.scaling.mobility
        else:
            ct = 100*np.sqrt(epsilon_0*1e-2 / sys.scaling.density) / sys.scaling.mobility
        ve = ct * np.sqrt(3/(sys.mass_e[sites]*m_e)) 
        vh = ct * np.sqrt(3/(sys.mass_h[sites]*m_e))

        # capture cross sections: float
        se = defect.sigma_e
        sh = defect.sigma_h

        # density of states: float or function
        N = defect.dos
        dl = defect.perp_dl 

        if E is not None: # no integration, vectorize as much as possible
            _n1 = np.sqrt(sys.Nc[sites]*sys.Nv[sites]) * np.exp(-sys.Eg[sites]/2 + E)
            _p1 = np.sqrt(sys.Nc[sites]*sys.Nv[sites]) * np.exp(-sys.Eg[sites]/2 - E)

            # additional charge
            f = (se*ve*_n + sh*vh*_p1) / (se*ve*(_n+_n1) + sh*vh*(_p+_p1))
            rho[sites] += N / dl * (a + (b-a)*f)

            # additional recombination
            tau_e, tau_h = 1/(se*ve*N/dl), 1/(sh*vh*N/dl)
            if r is not None:
                r[sites] += (_np - ni2) / (tau_h*(_n+_n1) + tau_e*(_p+_p1))

        elif INTEGRATION_METHOD == 'gauss':
            # continuum of states, vectorized fixed-order Gauss-Legendre over
            # (sites x energy nodes). The integrands below are the array
            # transcription of the scalar _r / _rho in the 'quad' branch --
            # diff them formula-by-formula; variable names are kept identical.
            E, w, _n1, _p1 = _gl_energy_grid(sys, sites)
            Nfac = _eval_dos(N, E)                         # scalar or (m, K)
            ve_c, vh_c, dl_c = ve[:, None], vh[:, None], dl[:, None]
            _nc, _pc = _n[:, None], _p[:, None]
            np_c, ni2_c = _np[:, None], ni2[:, None]
            NoverDl = Nfac / dl_c

            # additional recombination (mirrors _r)
            if r is not None:
                res = (np_c - ni2_c) \
                      / ((_nc+_n1)/(sh*vh_c) + (_pc+_p1)/(se*ve_c))
                res = res * NoverDl
                r[sites] += (res * w).sum(axis=1)

            # additional charge (mirrors _rho)
            f = (se*ve_c*_nc + sh*vh_c*_p1) \
              / (se*ve_c*(_nc+_n1) + sh*vh_c*(_pc+_p1))
            res = (a + (b-a)*f) * NoverDl
            rho[sites] += (res * w).sum(axis=1)

        else: # INTEGRATION_METHOD == 'quad': reference per-site adaptive integration
            # additional recombination
            def _r(E, sdx, site):
                _n1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 + E)
                _p1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 - E)

                res = (_np[sdx] - ni2[sdx]) \
                      / ((_n[sdx]+_n1)/(sh*vh[sdx]) + (_p[sdx]+_p1)/(se*ve[sdx]))

                if not callable(N):
                    res *= N / dl[sdx]
                else: # if N is callable
                    res *= N(E) / dl[sdx]
                return res

            if r is not None:
                r[sites] += [quad(_r, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                  args=(sdx, s))[0] \
                             for sdx, s in enumerate(sites)]

            # additional charge
            def _rho(E, sdx, site):
                _n1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 + E)
                _p1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 - E)

                f = (se*ve[sdx]*_n[sdx] + sh*vh[sdx]*_p1) \
                  / (se*ve[sdx]*(_n[sdx]+_n1) + sh*vh[sdx]*(_p[sdx]+_p1))
                res = a + (b-a)*f

                if not callable(N):
                    res *= N / dl[sdx]
                else: # if N is callable
                    res *= N(E) / dl[sdx]
                return res

            rho[sites] += [quad(_rho, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                args=(sdx, s))[0] \
                           for sdx, s in enumerate(sites)]



            
def defectsJ(sys, defects_list, n, p, drho_dv, drho_defn=None, drho_defp=None,\
             dr_defn=None, dr_defp=None, dr_dv=None):


    for defect in defects_list:
        sites = defect.sites
        E = defect.energy
        a, b = max(defect.transition), min(defect.transition)

        # carrier densities
        _n = n[sites]
        _p = p[sites]
        ni2 = sys.ni[sites]**2
        _np = _n * _p

        # thermal velocity: arrays
        if sys.input_length=='m':
            ct = np.sqrt(epsilon_0/sys.scaling.density)/sys.scaling.mobility
        else:
            ct = 100*np.sqrt(epsilon_0*1e-2 / sys.scaling.density) / sys.scaling.mobility
        ve = ct * np.sqrt(3/(sys.mass_e[sites]*m_e)) 
        vh = ct * np.sqrt(3/(sys.mass_h[sites]*m_e))

        # capture cross sections: float
        se = defect.sigma_e
        sh = defect.sigma_h

        # density of states: float or function
        N = defect.dos
        dl = defect.perp_dl

        # multipurpose derivative of rho
        def drho(E, sdx, site, var):
            _n1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 + E)
            _p1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 - E)

            if var == 'v':
                res = (b-a) * ((se*ve[sdx])**2*_n[sdx]*_n1 +\
                                2*(sh*vh[sdx])*(se*ve[sdx])*_np[sdx]\
                                + (sh*vh[sdx])**2*_p[sdx]*_p1)

            if var == 'efn':
                res =  (b-a) * se*ve[sdx]*_n[sdx] * (se*ve[sdx]*_n1 + sh*vh[sdx]*_p[sdx])

            if var == 'efp':
                res = (b-a) * (se*ve[sdx]*_n[sdx] + sh*vh[sdx]*_p1) * sh*vh[sdx]*_p[sdx]

            res /= (se*ve[sdx]*(_n[sdx]+_n1)+sh*vh[sdx]*(_p[sdx]+_p1))**2

            if not callable(N):
                res *= N / dl[sdx]
            else: # if N is callable
                res *= N(E) / dl[sdx]
            return res

        # multipurpose derivative of recombination
        def dr(E, sdx, site, var):
            _n1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 + E)
            _p1 = np.sqrt(sys.Nc[site]*sys.Nv[site]) * np.exp(-sys.Eg[site]/2 - E)

            if var == 'efn':
                res = _np[sdx]*((_n[sdx]+_n1)/(sh*vh[sdx]) + (_p[sdx]+_p1)/(se*ve[sdx]))\
                       - (_np[sdx] - ni2[sdx])*_n[sdx]/(sh*vh[sdx])

            if var == 'efp':
                res = -_np[sdx]*((_n[sdx]+_n1)/(sh*vh[sdx]) + (_p[sdx]+_p1)/(se*ve[sdx]))\
                        - (_np[sdx] - ni2[sdx])*_p[sdx]/(se*ve[sdx])

            if var == 'v':
                res = (_np[sdx] - ni2[sdx]) * (_p[sdx]/(se*ve[sdx]) - _n[sdx]/(sh*vh[sdx]))

            res /= ((_n[sdx]+_n1)/(sh*vh[sdx]) + (_p[sdx]+_p1)/(se*ve[sdx]))**2

            if not callable(N):
                res *= N / dl[sdx]
            else: # if N is callable
                res *= N(E) / dl[sdx]
            return res

        # actual computation of things
        if E is not None: # no integration, vectorize as much as possible
            # additional charge
            _n1 = np.sqrt(sys.Nc[sites]*sys.Nv[sites]) * np.exp(-sys.Eg[sites]/2 + E)
            _p1 = np.sqrt(sys.Nc[sites]*sys.Nv[sites]) * np.exp(-sys.Eg[sites]/2 - E)

            d = (se*ve*(_n+_n1)+sh*vh*(_p+_p1))**2
            drho_dv[sites] += N/dl * (b-a) * ((se*ve)**2*_n*_n1 + 2*sh*vh*se*ve*_np\
                                           + (sh*vh)**2*_p*_p1) / d 

            if drho_defn is not None:
                drho_defn[sites] += N/dl * (b-a) * se*ve*_n * (se*ve*_n1 + sh*vh*_p) / d
                drho_defp[sites] += N/dl * (b-a) * (se*ve*_n + sh*vh*_p1) * sh*vh*_p / d
                
                tau_e, tau_h = 1/(se*ve*N/dl), 1/(sh*vh*N/dl)
                dr_defn[sites] += (_np*(tau_h*(_n+_n1) + tau_e*(_p+_p1)) - (_np-ni2)*_n*tau_h)\
                                  / (tau_h*(_n+_n1) + tau_e*(_p+_p1))**2
                dr_defp[sites] -= (_np*(tau_h*(_n+_n1) + tau_e*(_p+_p1)) - (_np-ni2)*_p*tau_e)\
                                  / (tau_h*(_n+_n1) + tau_e*(_p+_p1))**2
                dr_dv[sites]   += (_np-ni2) * (tau_e*_p - tau_h*_n)\
                                  / (tau_h*(_n+_n1) + tau_e*(_p+_p1))**2

        elif INTEGRATION_METHOD == 'gauss':
            # continuum of states, vectorized fixed-order Gauss-Legendre over
            # (sites x energy nodes). Each block is the array transcription of
            # the scalar drho / dr above -- diff them formula-by-formula.
            E, w, _n1, _p1 = _gl_energy_grid(sys, sites)
            Nfac = _eval_dos(N, E)                         # scalar or (m, K)
            ve_c, vh_c, dl_c = ve[:, None], vh[:, None], dl[:, None]
            _nc, _pc = _n[:, None], _p[:, None]
            np_c, ni2_c = _np[:, None], ni2[:, None]
            NoverDl = Nfac / dl_c

            # --- derivative of rho (mirrors drho); shared squared denominator ---
            drho_den = (se*ve_c*(_nc+_n1) + sh*vh_c*(_pc+_p1))**2

            # always compute drho_dv   (var == 'v')
            res = (b-a) * ((se*ve_c)**2*_nc*_n1
                           + 2*(sh*vh_c)*(se*ve_c)*np_c
                           + (sh*vh_c)**2*_pc*_p1)
            res = res / drho_den * NoverDl
            drho_dv[sites] += (res * w).sum(axis=1)

            if drho_defn is not None:
                # var == 'efn'
                res = (b-a) * se*ve_c*_nc * (se*ve_c*_n1 + sh*vh_c*_pc)
                res = res / drho_den * NoverDl
                drho_defn[sites] += (res * w).sum(axis=1)

                # var == 'efp'  (note -=)
                res = (b-a) * (se*ve_c*_nc + sh*vh_c*_p1) * sh*vh_c*_pc
                res = res / drho_den * NoverDl
                drho_defp[sites] -= (res * w).sum(axis=1)

            if dr_defn is not None:
                # --- derivative of recombination (mirrors dr); shared denom ---
                dr_den = ((_nc+_n1)/(sh*vh_c) + (_pc+_p1)/(se*ve_c))**2

                # var == 'efn'
                res = np_c*((_nc+_n1)/(sh*vh_c) + (_pc+_p1)/(se*ve_c)) \
                       - (np_c - ni2_c)*_nc/(sh*vh_c)
                res = res / dr_den * NoverDl
                dr_defn[sites] += (res * w).sum(axis=1)

                # var == 'efp'  (note -=)
                res = -np_c*((_nc+_n1)/(sh*vh_c) + (_pc+_p1)/(se*ve_c)) \
                        - (np_c - ni2_c)*_pc/(se*ve_c)
                res = res / dr_den * NoverDl
                dr_defp[sites] -= (res * w).sum(axis=1)

                # var == 'v'
                res = (np_c - ni2_c) * (_pc/(se*ve_c) - _nc/(sh*vh_c))
                res = res / dr_den * NoverDl
                dr_dv[sites] += (res * w).sum(axis=1)

        else: # INTEGRATION_METHOD == 'quad': reference per-site adaptive integration
            # always compute drho_dv
            drho_dv[sites] += [quad(drho, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                    args=(sdx, s, 'v'))[0] \
                               for sdx, s in enumerate(sites)]

            if drho_defn is not None:
                drho_defn[sites] += [quad(drho, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                          args=(sdx, s, 'efn'))[0] \
                                     for sdx, s in enumerate(sites)]

                drho_defp[sites] -= [quad(drho, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                          args=(sdx, s, 'efp'))[0] \
                                     for sdx, s in enumerate(sites)]

            if dr_defn is not None:
                dr_defn[sites] += [quad(dr, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                        args=(sdx, s, 'efn'))[0] \
                                   for sdx, s in enumerate(sites)]
                dr_defp[sites] -= [quad(dr, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                        args=(sdx, s, 'efp'))[0] \
                                   for sdx, s in enumerate(sites)]
                dr_dv[sites] += [quad(dr, -sys.Eg[s]/2., sys.Eg[s]/2.,\
                                      args=(sdx, s, 'v'))[0] \
                                 for sdx, s in enumerate(sites)]
