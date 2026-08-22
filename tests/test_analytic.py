# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.
"""Analytic sanity checks.

Small, textbook-checkable properties of a 1D junction that sesame must
reproduce. Unlike the golden/fast tiers (which pin numbers), these assert
against closed-form physics, so they catch a whole class of gross errors
(wrong scaling, sign, or units) that a frozen-number test would happily ratify.

Tolerances were calibrated once against the current numerics and pinned with a
comment giving the measured value; they are loose enough to absorb the finite
mesh but tight enough to fail on a real regression. All cases are fast.
"""
import numpy as np
import pytest

import sesame
from sesame.solvers import Solver

from test_fast_physics import _sweep

# Physical constants (cm units, matching sesame's default input_length='cm').
Q = 1.602176634e-19          # C
EPS0 = 8.8541878128e-14      # F/cm
KB_T_Q_300 = 0.025851991     # kT/q at 300 K [V]

# A silicon-like material.
SI = {'Nc': 2.8e19, 'Nv': 1.04e19, 'Eg': 1.12, 'epsilon': 11.7, 'Et': 0,
      'mu_e': 1400, 'mu_h': 450, 'tau_e': 1e-7, 'tau_h': 1e-7}


def _abrupt_junction(Nd=1e17, Na=1e15, L=4e-4, xj=2e-4, n_left=60, n_right=60,
                     material=None, tau=None, S=(1e7, 1e7, 1e7, 1e7)):
    """A 1D abrupt p-n homojunction, Nd (n-side, x<xj) / Na (p-side).

    ``S`` is (Scn_left, Scp_left, Scn_right, Scp_right) [cm/s].
    """
    mat = dict(material if material is not None else SI)
    if tau is not None:
        mat['tau_e'] = mat['tau_h'] = tau
    x = np.concatenate((np.linspace(0, xj, n_left, endpoint=False),
                        np.linspace(xj, L, n_right)))
    sys = sesame.Builder(x, input_length='cm')
    sys.add_material(mat)
    sys.add_donor(Nd, lambda pos: pos < xj)
    sys.add_acceptor(Na, lambda pos: pos >= xj)
    sys.contact_type('Ohmic', 'Ohmic')
    sys.contact_S(*S)
    return sys


def _equilibrium(sys):
    """Return (v, n, p) at equilibrium (dimensionless), efn=efp=0."""
    sol = Solver().solve(sys, compute='Poisson', verbose=False)
    v = sol['v']
    n = sys.Nc * np.exp(+sys.bl + v)
    p = sys.Nv * np.exp(-sys.Eg - sys.bl - v)
    return v, n, p


# --------------------------------------------------------------------------- #
# 1. Built-in potential and depletion width (equilibrium depletion approx.)
# --------------------------------------------------------------------------- #
def _vbi_and_width(sys):
    Nd, Na = 1e17, 1e15
    v, n, p = _equilibrium(sys)

    # Built-in potential: Ohmic contacts pin v to the neutral bulk value at each
    # end, so the solved band bending is v[left] - v[right] (dimensionless == in
    # units of kT/q).
    vbi_solved = float(v[0] - v[-1])
    ni = float(sys.ni.flat[0])                       # dimensionless intrinsic
    N = sys.scaling.density
    vbi_analytic = np.log((Nd / N) * (Na / N) / ni ** 2)

    # Depletion width: width of the region where the majority carrier is pushed
    # below half the local doping.
    maj = np.where(sys.rho > 0, n, p)
    dop = np.abs(sys.rho)
    depleted = (maj < 0.5 * dop).astype(float)
    W_solved = float(np.trapezoid(depleted, sys.xpts))  # cm

    vbi_phys = vbi_analytic * sys.scaling.energy
    W_analytic = np.sqrt(2 * EPS0 * SI['epsilon'] * vbi_phys / Q
                         * (1.0 / Nd + 1.0 / Na))       # cm
    return vbi_solved, vbi_analytic, W_solved, W_analytic


def test_builtin_potential():
    sys = _abrupt_junction()
    vbi_solved, vbi_analytic, _, _ = _vbi_and_width(sys)
    rel = abs(vbi_solved - vbi_analytic) / vbi_analytic
    # calibrated: solved == analytic to all digits (28.4392 kT/q), rel ~ 0
    assert rel < 0.02, "Vbi %.4f vs analytic %.4f (rel %.3e)" % (
        vbi_solved, vbi_analytic, rel)


def test_depletion_width():
    sys = _abrupt_junction()
    _, _, W_solved, W_analytic = _vbi_and_width(sys)
    rel = abs(W_solved - W_analytic) / W_analytic
    # calibrated: W_solved ~ 9.15e-5 cm vs analytic ~ 9.80e-5 cm (rel ~ 0.066)
    assert rel < 0.15, "depletion width %.3e vs analytic %.3e cm (rel %.3e)" % (
        W_solved, W_analytic, rel)


# --------------------------------------------------------------------------- #
# 2. Global charge neutrality of the equilibrium system
# --------------------------------------------------------------------------- #
def test_charge_neutrality():
    sys = _abrupt_junction()
    v, n, p = _equilibrium(sys)
    rho_net = sys.rho - n + p                     # dimensionless net charge
    net = np.trapezoid(rho_net, sys.xpts)
    doping = np.trapezoid(np.abs(sys.rho), sys.xpts)
    ratio = abs(net) / doping
    # calibrated: ratio ~ 1.9e-7
    assert ratio < 1e-3, "net charge / |doping| = %.3e" % ratio


# --------------------------------------------------------------------------- #
# 3. Dark-diode ideality factor in the SRH regime
# --------------------------------------------------------------------------- #
def test_dark_diode_ideality():
    sys = _abrupt_junction()                      # dark (no generation)
    # Low forward bias, where SRH depletion recombination still contributes, so
    # the ideality sits above the pure-diffusion value of 1.
    biases = [0.1, 0.15, 0.2]
    j = np.abs(_sweep(sys, biases))               # |current| forward bias
    assert np.all(j > 0), j
    # ideality n from the slope of ln|J| vs V: n = (1/Vt) dV / d(ln J).
    lnj = np.log(j)
    slope = np.polyfit(np.asarray(biases), lnj, 1)[0]   # d(ln J)/dV [1/V]
    ideality = 1.0 / (KB_T_Q_300 * slope)
    # calibrated: ideality ~ 1.35 (recombination/diffusion blend), well inside
    # the physical diode range [1, 2].
    assert 1.0 <= ideality <= 2.05, "ideality factor %.3f outside [1, 2.05]" % ideality


# --------------------------------------------------------------------------- #
# 4. Short-circuit-current superposition sanity
# --------------------------------------------------------------------------- #
def test_jsc_superposition():
    # Thin device, huge lifetime and high mobility -> ~100% collection, so the
    # short-circuit current should approach q * g * L (every generated carrier
    # collected).
    L = 1e-4                                       # cm
    g = 1e19                                       # cm^-3 s^-1 (uniform)
    # Selective contacts (electron-collecting left, hole-collecting right) so
    # photogenerated minority carriers are not lost to contact recombination:
    # collection then approaches 100%.
    sys = _abrupt_junction(L=L, xj=L / 2, n_left=40, n_right=40, tau=1.0,
                           S=(1e7, 0.0, 0.0, 1e7))
    sys.generation(lambda x: g)
    jsc = float(_sweep(sys, [0.0])[0]) * sys.scaling.current   # A/cm^2
    jsc_analytic = Q * g * L                       # A/cm^2
    rel = abs(abs(jsc) - jsc_analytic) / jsc_analytic
    # calibrated: |Jsc| ~ 1.58e-4 vs q*g*L ~ 1.60e-4 A/cm^2 (rel ~ 0.013)
    assert rel < 0.05, "|Jsc| %.4e vs q*g*L %.4e (rel %.3e)" % (
        abs(jsc), jsc_analytic, rel)


if __name__ == "__main__":
    # Calibration printout (values to pin tolerances against).
    s = _abrupt_junction()
    vbi_s, vbi_a, W_s, W_a = _vbi_and_width(s)
    print("Vbi  solved=%.5f  analytic=%.5f  rel=%.3e" % (
        vbi_s, vbi_a, abs(vbi_s - vbi_a) / vbi_a))
    print("W    solved=%.4e  analytic=%.4e cm  rel=%.3e" % (
        W_s, W_a, abs(W_s - W_a) / W_a))
    v, n, p = _equilibrium(s)
    net = np.trapezoid(s.rho - n + p, s.xpts)
    dop = np.trapezoid(np.abs(s.rho), s.xpts)
    print("neutrality net/|doping|=%.3e" % (abs(net) / dop))
    bset = [0.1, 0.15, 0.2]
    jj = np.abs(_sweep(_abrupt_junction(), bset))
    slope = np.polyfit(bset, np.log(jj), 1)[0]
    print("ideality=%.4f  (J=%s)" % (1.0 / (KB_T_Q_300 * slope), jj))
    Ls, gg = 1e-4, 1e19
    ss = _abrupt_junction(L=Ls, xj=Ls / 2, n_left=40, n_right=40, tau=1.0,
                          S=(1e7, 0.0, 0.0, 1e7))
    ss.generation(lambda x: gg)
    jsc = float(_sweep(ss, [0.0])[0]) * ss.scaling.current
    print("Jsc |solved|=%.4e  q*g*L=%.4e  rel=%.3e" % (
        abs(jsc), Q * gg * Ls, abs(abs(jsc) - Q * gg * Ls) / (Q * gg * Ls)))
