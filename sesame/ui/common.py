# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

from .. import Builder
from ..builder import MATERIAL_KEYS
from .. utils import isfloat
import ast
from ast import literal_eval as ev
from scipy.interpolate import interp1d
import numpy as np
from .onesun_data import *
import traceback
import types
from functools import wraps
from PyQt5 import QtCore
from PyQt5.QtGui import QDoubleValidator
from PyQt5.QtWidgets import QMessageBox
import os.path

import matplotlib.pyplot as plt


# Names a location / generation expression may reference. This is a UX guardrail
# for early, comprehensible failure -- NOT a security sandbox (a determined user
# can still escape a restricted eval). See plan-7 Phase B.3.
SAFE_EVAL_NAMES = {"np": np, "abs": abs, "min": min, "max": max, "exp": np.exp,
                   "sqrt": np.sqrt, "pi": np.pi}


def restricted_eval(expr, local_names):
    """eval(expr) with builtins stripped and only SAFE_EVAL_NAMES + local_names.

    UX guardrail only (comprehensible failure on typos), not a security boundary.
    """
    env = dict(SAFE_EVAL_NAMES)
    env.update(local_names)
    return eval(expr, {"__builtins__": {}}, env)


def is_valid_expression(text, names=()):
    """True if ``text`` parses as a single Python expression.

    Used to flag a field (red border) the moment a typo makes the expression
    unparseable, instead of waiting for a traceback at run time. An empty string
    is treated as valid (it means 'no restriction' / 'dark').
    """
    text = text.strip()
    if text == "":
        return True
    try:
        ast.parse(text, mode="eval")
        return True
    except SyntaxError:
        return False


_INVALID_STYLE = "QLineEdit { border: 1px solid red; }"


def attach_number_validator(lineedit, allow_empty=True, bottom=None, top=None):
    """Restrict a QLineEdit to real numbers and flag invalid content in red.

    Accepts scientific notation (``1e17``, ``1.5``). Non-numeric keystrokes are
    rejected outright by the validator; a partial/out-of-range/empty-when-required
    value gets a red border and an explanatory tooltip, so a bad entry is caught
    at typing time rather than as a traceback when the simulation runs.
    """
    validator = QDoubleValidator(lineedit)
    validator.setNotation(QDoubleValidator.ScientificNotation)
    if bottom is not None:
        validator.setBottom(bottom)
    if top is not None:
        validator.setTop(top)
    lineedit.setValidator(validator)

    def _mark():
        text = lineedit.text().strip()
        if text == "":
            ok = allow_empty
        else:
            try:
                val = float(text)
                ok = ((bottom is None or val >= bottom)
                      and (top is None or val <= top))
            except ValueError:
                ok = False
        lineedit.setStyleSheet("" if ok else _INVALID_STYLE)
        if ok:
            lineedit.setToolTip("")
        else:
            lineedit.setToolTip("Enter a number (e.g. 1e17 or 1.5).")

    lineedit.textChanged.connect(lambda _=None: _mark())
    _mark()
    return validator


def attach_expression_check(lineedit, names=()):
    """Flag a QLineEdit red when its text is not a parseable Python expression."""
    def _mark():
        ok = is_valid_expression(lineedit.text(), names)
        lineedit.setStyleSheet("" if ok else _INVALID_STYLE)
        lineedit.setToolTip("" if ok else "This is not a valid expression.")
    lineedit.textChanged.connect(lambda _=None: _mark())
    _mark()


def slotError(*args):
    if len(args) == 0 or isinstance(args[0], types.FunctionType):
        args = []
    @QtCore.pyqtSlot(*args)
    def slotdecorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            try:
                func(*args)
            except Exception:
                p = traceback.format_exc()
                # Dialog box
                msg = QMessageBox()
                msg.setWindowTitle("Processing error")
                msg.setIcon(QMessageBox.Critical)
                msg.setText("An error occurred when processing your settings.")
                msg.setDetailedText(p)
                msg.setEscapeButton(QMessageBox.Ok)
                msg.exec_()
        return wrapper

    return slotdecorator


def parseGrid(grid):
    # find the number of regions to concatenate
    regions = 1
    for i in grid:
        if isinstance(i, tuple):
            regions += 1

    # parse a one-dimensional grid (either x or y or z)
    if regions == 1: # only one linspace
        x = np.linspace(grid[0], grid[1], grid[2])
    else: # several regions were defined
        x = np.linspace(grid[0][0], grid[0][1], grid[0][2], endpoint=False)
        for item in grid[1:-1]:
            xx = np.linspace(item[0], item[1], item[2], endpoint=False)
            x = np.concatenate((x, xx))
        xx = np.linspace(grid[-1][0], grid[-1][1], grid[-1][2])
        x = np.concatenate((x, xx))
    return x

def parseLocation(location, dimension):
    # return a lambda function defining a region
    # 0. check if string is empty
    original = location
    if location == "": # a single material
        function = lambda pos: True
    else:
        # 1. replace x, y by pos or pos[0], pos[1] in the string
        if dimension == 1:
            location = location.replace("x", "pos")
        elif dimension == 2:
            location = location.replace("x", "pos[0]")
            location = location.replace("y", "pos[1]")
        # 2. define function. The expression is evaluated in a restricted
        # namespace (no builtins): a UX guardrail for a comprehensible error on
        # a typo, not a security sandbox (see restricted_eval / plan-7 B.3). A
        # bad expression raises a plain ValueError so the GUI surfaces it in the
        # log pane instead of a NameError/SyntaxError traceback.
        def function(pos):
            try:
                return restricted_eval(location, {"pos": pos})
            except Exception as exc:
                raise ValueError(
                    "The location expression {0!r} could not be evaluated "
                    "({1}). Use x and y (positions in cm), e.g. 'x < 1e-4'."
                    .format(original, exc))
    return function


def jv_metrics(V, J, Pin=None):
    """Solar-cell figures of merit from a J-V sweep.

    ``V`` is in volts and ``J`` in current-density units (mA/cm^2 in 1D, mA/cm in
    2D). Returns a dict with ``Jsc`` (J interpolated at V=0), ``Voc`` (the first
    interpolated J=0 crossing at V>0), ``FF`` (fill factor), and ``efficiency``
    (only when ``Pin``, the incident power in the same areal units as V*J, is
    given -- so 2D sweeps, whose J is per-length, should pass Pin=None). Either
    sign of photocurrent is handled. ``None`` is returned for a metric that
    cannot be determined (e.g. no zero crossing in the swept range).
    """
    V = np.asarray(V, dtype=float)
    J = np.asarray(J, dtype=float)
    out = {"Jsc": None, "Voc": None, "FF": None, "efficiency": None}
    if V.size < 2:
        return out
    order = np.argsort(V)
    V, J = V[order], J[order]

    Jsc = float(np.interp(0.0, V, J))
    out["Jsc"] = Jsc
    # Work with a current that is positive at short circuit, so the power
    # quadrant is simply V>0, Jw>0 regardless of the raw sign convention.
    sign = 1.0 if Jsc >= 0 else -1.0
    Jw = sign * J

    Voc = None
    for i in range(V.size - 1):
        if V[i + 1] <= 0:
            continue
        if Jw[i] >= 0 >= Jw[i + 1] and Jw[i] != Jw[i + 1]:
            Voc = V[i] + (0.0 - Jw[i]) * (V[i + 1] - V[i]) / (Jw[i + 1] - Jw[i])
            break
    if Voc is not None:
        out["Voc"] = float(Voc)
        mask = (V >= 0) & (V <= Voc)
        P = V[mask] * Jw[mask]
        Pmax = float(np.max(P)) if P.size else 0.0
        if Voc > 0 and Jsc != 0:
            out["FF"] = Pmax / (Voc * abs(Jsc))
            if Pin:
                out["efficiency"] = Pmax / Pin
    return out


def parseAlphaFile(file):

    _lambda = []
    _alpha = []
    # assumed units of file:  lambda in [nm], absorption in [1/m]
    if os.path.isfile(file) is False:
        msg = QMessageBox()
        msg.setWindowTitle("Processing error")
        msg.setIcon(QMessageBox.Critical)
        msg.setText("Absorption file not found")
        msg.setEscapeButton(QMessageBox.Ok)
        msg.exec_()
        return

    absfile = open(file,"r")
    while True:
        line = absfile.readline()
        # end of file reached - break
        if not line:
            break
        data = line.split()
        if len(data) == 2:
            # if line consists of two floats, read into lambda and alpha matrices
            if isfloat(data[0]) and isfloat(data[1]):
                _lambda.append(float(data[0]))
                _alpha.append(float(data[1]))

    _lambda = np.asarray(_lambda)
    _alpha = np.asarray(_alpha)
    _alpha = _alpha * 1e-2 # convert to 1/cm
    return _lambda, _alpha


def getgeneration(lambda_power, power, lambda_alpha, alpha, xpts):

    gen = []
    if alpha.size == 1:
        lambda_alpha = np.linspace(300,3000,745)
        if type(alpha) is np.ndarray:
            alpha = np.asarray(alpha, dtype='float64')
            alpha = alpha * np.ones(745)
        else:
            alpha = float(alpha) * np.ones(745)

    if power.size==0 or alpha.size==0:
        gen = np.zeros(xpts.size)
        return gen

    #### interpolate absorption spectrum according to power spectrum
    ind1 = np.abs(lambda_power - lambda_alpha[0]).argmin()
    ind2 = np.abs(lambda_power - lambda_alpha[-1]).argmin()

    f = interp1d(lambda_alpha, alpha, kind='cubic')
    alpha = f(lambda_power[ind1:ind2])
    power = power[ind1:ind2]
    llambda = lambda_power[ind1:ind2]

    ####################################################

    hc = 6.62607004e-34 * 299792458  # units: [J m]
    gen = np.zeros(xpts.size)
    nP = power.size
    # integrate over power/absorption spectra to get generation profile
    # assume power is given in W/cm^2
    for c in range(0, nP):
        if alpha[c] < 0:
            continue
        if c == 0:
            dl = .5*(llambda[c+1])
        elif c == nP-1:
            dl = .5*(llambda[-1] - llambda[-2])
        else:
            dl = .5*(llambda[c+1] - llambda[c-1])
        # convert power to flux:  P = h*c/lambda * flux
        flux = power[c] * llambda[c]*1e-9 / (hc)  # 1/(cm^2 * sec)
        gen = gen + alpha[c] * flux * np.exp(-alpha[c]*xpts) * dl

    return gen


def parseSettings(settings):
    # 1. create grid
    grid = settings['grid']
    dimension = len(grid)

    xgrid = ev(grid[0].lstrip())
    xpts = parseGrid(xgrid)
    ypts = np.array([0])
    if dimension == 2:
        ygrid = ev(grid[1].lstrip())
        ypts = parseGrid(ygrid)
    # build a sesame system
    if 'periodicBCs' in settings:
        system = Builder(xpts, ypts, periodic=settings['periodicBCs'])
    else:
        system = Builder(xpts, ypts)
        
    # 2. set materials
    materials = settings['materials']
    for mat in materials:
        location = mat['location']
        # define a function that returns true/false depending on location
        f = parseLocation(location, dimension)
        # The GUI material dict also carries N_D, N_A and location, which
        # Builder.add_material now rejects as unknown keys (plan-2 B6). Pass only
        # the recognised physics parameters; doping and location are applied
        # separately below.
        mat_params = {k: v for k, v in mat.items() if k in MATERIAL_KEYS}
        system.add_material(mat_params, f)
        # set the doping
        N_D = float(mat['N_D'])
        if N_D != 0:
            system.add_donor(N_D, f)
        N_A = float(mat['N_A'])
        if N_A != 0:
            system.add_acceptor(N_A, f)

    # 4. set the defects if present
    defects = settings['defects']
    defects = defects
    for defect in defects:
        loc = ev(defect['location'])
        N = float(defect['Density'])
        E = float(defect['Energy'])
        sh = float(defect['sigma_h'])
        se = float(defect['sigma_e'])
        transition = defect['Transition'].replace("/", ",")
        transition = (ev(transition))

        if isinstance(loc, float):
            system.add_defects(loc, N, se, sigma_h=sh, E=E, \
                                    transition=transition)
        elif len(loc) == 2:
            system.add_defects(loc, N, se, sigma_h=sh, E=E,\
                                    transition=transition)

    ##  ok i would go ahead and construct g for non-manual case here!
    lambda_power = np.array([])
    power = np.array([])
    lambda_alpha = np.array([])
    alpha = np.array([])
    if settings['use_manual_g'] is False:

        ########################################
        # illumination properties
        ########################################
        # use one sun power spectrum
        if settings['ill_onesun'] is True:
            lambda_power = onesundata[:,0]
            power = onesundata[:,1]* 1e-4  # converting to W/cm^2

        # read lambda and power
        if settings['ill_monochromatic'] is True:
            laserlambda = float(settings['ill_wavelength'])
            powertot = float(np.asarray(settings['ill_power']))
            # generate a distribution, Gaussian with fixed spread of 10 nm
            width = 100.
            lambda_power = np.linspace(280,4000,745)
            power = powertot/(2*np.pi*width**2)**.5 * np.exp(-(lambda_power-laserlambda)**2/(2*width**2))

        if not power.any():
            power = np.zeros(10)
            lambda_power = np.linspace(280,4000,745)

        ########################################
        # absorption properties
        ########################################
        if settings['abs_usefile'] is True:
            abs_file = settings['abs_file']
            lambda_alpha, alpha = parseAlphaFile(abs_file)
        if settings['abs_useralpha'] is True:
            alpha = np.asarray(settings['abs_alpha'])
            lambda_alpha = []
        if alpha.size == 0:
            alpha = np.zeros(745)
            lambda_alpha = np.linspace(280,4000,745)


    g = getgeneration(lambda_power, power, lambda_alpha, alpha, xpts)
    g = np.tile(g, system.ny)
    system.generation(g)
        

    
    return system

