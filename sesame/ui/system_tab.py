# Copyright 2017 University of Maryland.
#
# This file is part of Sesame. It is subject to the license terms in the file
# LICENSE.rst found in the top-level directory of this distribution.

import sys
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *

import numpy as np

from ast import literal_eval as ev

from .plotbox import *
from .common import (parseSettings, slotError, parseGrid,
                     attach_number_validator, attach_expression_check)


def grid_axis_stats(text):
    """Node count, minimum spacing and worst adjacent-segment ratio for one axis.

    ``text`` is the legacy tuple-string (in cm), e.g.
    ``"(0,.2e-4,30),(0.2e-4,1.4e-4,50)"``. Returns ``None`` when the text is
    empty or cannot be parsed (the caller shows nothing / the red border handles
    the error). The ratio flags meshes whose cell size jumps sharply between
    adjacent segments, which hurts convergence.
    """
    text = text.strip()
    if text == "":
        return None
    try:
        grid = ev(text)
        pts = parseGrid(grid)
        nodes = int(pts.size)
        if nodes < 2:
            return {"nodes": nodes, "min_spacing": None, "max_ratio": None}
        diffs = np.diff(pts)
        min_spacing = float(np.min(np.abs(diffs)))
        # Per-segment nominal spacing to compare adjacent regions.
        regions = grid if isinstance(grid[0], tuple) else (grid,)
        spacings = [abs(r[1] - r[0]) / max(r[2] - 1, 1) for r in regions]
        max_ratio = 1.0
        for a, b in zip(spacings, spacings[1:]):
            lo, hi = sorted((a, b))
            if lo > 0:
                max_ratio = max(max_ratio, hi / lo)
        return {"nodes": nodes, "min_spacing": min_spacing,
                "max_ratio": max_ratio}
    except Exception:
        return None


def fmt_value(val):
    """Compact, readable string for a numeric table cell (4 significant figures).

    ``str(1e15)`` renders as ``1000000000000000.0`` and overflows the cell; this
    shows ``1e+15`` instead while the exact value is kept in the item's data role.
    """
    return "{0:.4g}".format(float(val))


def make_cell_item(val):
    """Table value cell: compact numeric display, exact value in the tooltip.

    Non-numeric values (e.g. the ``'1/-1'`` defect transition) are shown as-is.
    The exact float is stashed in ``Qt.UserRole`` so an untouched cell round-trips
    without the 4-significant-figure display truncating it (see read_cell_value).
    """
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return QTableWidgetItem(str(val))
    item = QTableWidgetItem(fmt_value(fval))
    item.setData(Qt.UserRole, fval)
    item.setToolTip("Exact value: {0!r}".format(fval))
    return item


def read_cell_value(item):
    """Read a value cell as a float when possible, else the raw text.

    Returns the exact stored value when the displayed text still matches the
    formatted stored value (i.e. the user did not edit the cell), so display
    rounding never degrades saved data; a hand-edited cell is parsed from text.
    """
    text = item.text().strip()
    stored = item.data(Qt.UserRole)
    if stored is not None and text == fmt_value(stored):
        return float(stored)
    try:
        return float(text)
    except ValueError:
        return text


class BuilderBox(QWidget):
    def __init__(self, parent=None):
        super(BuilderBox, self).__init__(parent)

        self.tabLayout = QHBoxLayout()
        self.setLayout(self.tabLayout)

        self.builder1()
        self.builder2()
        self.builder3()


    def builder1(self):
        layout = QVBoxLayout()
        self.tabLayout.addLayout(layout)

        #==============================
        # Grid settings
        #==============================
        gridBox = QGroupBox("Grid")
        gridBox.setMinimumWidth(300)
        gridLayout = QFormLayout()

        tip = QLabel("Each axis of the grid is a concatenation of sets of evenly spaced nodes. Edit the form with (x1, x2, number of nodes), (x2, x3, number of nodes),...")
        gridLayout.addRow(tip)
        tip.setStyleSheet("qproperty-alignment: AlignJustify;")
        tip.setWordWrap(True)

        # Sesame solves in 1D and 2D only; there is no z-axis. (The vestigial
        # z-grid field was never shown -- its layout row was never added to the
        # form -- so it is removed here, along with the dead 3D branch in
        # getSystemSettings. The .ini "Grid" list keeps its third slot for
        # backward compatibility; see saveConfig/setSystem in mainwindow.py.)
        self.g1 = QLineEdit()
        self.g2 = QLineEdit()
        attach_expression_check(self.g1)
        attach_expression_check(self.g2)
        h1 = QHBoxLayout()
        h1.addWidget(self.g1)
        h1.addWidget(QLabel("cm"))
        h2 = QHBoxLayout()
        h2.addWidget(self.g2)
        h2.addWidget(QLabel("cm"))

        gridLayout.addRow("Grid x-axis", h1)
        gridLayout.addRow("Grid y-axis", h2)

        # Live meshing summary: node counts, minimum spacing and a warning when
        # adjacent segments differ in cell size by more than 5x (a convergence
        # hazard). Updated as the user types.
        self.gridSummary = QLabel("")
        self.gridSummary.setWordWrap(True)
        self.gridSummary.setStyleSheet("color: gray;")
        gridLayout.addRow(self.gridSummary)
        self.g1.textChanged.connect(self.update_grid_summary)
        self.g2.textChanged.connect(self.update_grid_summary)

        gridBox.setLayout(gridLayout)
        layout.addWidget(gridBox)

        #=====================================================
        # Illumination
        #=====================================================
        # A single QFormLayout per group box (label + field per row) keeps every
        # control readable; the previous nested HBox/VBox arrangement crushed the
        # rows onto the radio buttons on smaller screens.
        illBox = QGroupBox("Illumination")
        illLayout = QFormLayout()
        illBox.setLayout(illLayout)
        layout.addWidget(illBox)

        illtypeLayout = QHBoxLayout()
        illtype = QButtonGroup(illtypeLayout)
        self.onesun = QRadioButton("1 sun")
        self.monochromatic = QRadioButton("monochromatic")
        illtype.addButton(self.onesun)
        illtype.addButton(self.monochromatic)
        illtypeLayout.addWidget(self.monochromatic)
        illtypeLayout.addWidget(self.onesun)
        illtypeLayout.addStretch()

        self.onesun.toggled.connect(self.onesun_toggled)
        self.monochromatic.toggled.connect(self.monochromatic_toggled)

        illLayout.addRow("Source", illtypeLayout)
        self.wavelength = QLineEdit("", self)
        attach_number_validator(self.wavelength, allow_empty=True, bottom=0.0)
        illLayout.addRow("Wavelength [nm]", self.wavelength)
        self.power = QLineEdit("", self)
        attach_number_validator(self.power, allow_empty=True, bottom=0.0)
        illLayout.addRow("Power [W cm\u207B\u00B2]", self.power)

        #=====================================================
        # Absorption
        #=====================================================
        absBox = QGroupBox("Absorption")
        absLayout = QFormLayout()
        absBox.setLayout(absLayout)
        layout.addWidget(absBox)

        abstypeLayout = QHBoxLayout()
        abstype = QButtonGroup(abstypeLayout)
        self.useralpha = QRadioButton("User defined")
        self.absfile = QRadioButton("from file")
        abstype.addButton(self.useralpha)
        abstype.addButton(self.absfile)
        abstypeLayout.addWidget(self.useralpha)
        abstypeLayout.addWidget(self.absfile)
        abstypeLayout.addStretch()

        self.useralpha.toggled.connect(self.useralpha_toggled)
        self.absfile.toggled.connect(self.absfile_toggled)

        absLayout.addRow("Model", abstypeLayout)
        self.alpha = QLineEdit("", self)
        attach_number_validator(self.alpha, allow_empty=True, bottom=0.0)
        absLayout.addRow("alpha [cm\u207B\u00B9]", self.alpha)

        self.alphafile = QLineEdit("", self)
        self.browseBtn = QPushButton("Browse...")
        self.browseBtn.clicked.connect(self.browse)
        fileRow = QHBoxLayout()
        fileRow.addWidget(self.alphafile)
        fileRow.addWidget(self.browseBtn)
        absLayout.addRow("Absorption file", fileRow)

        #=====================================================
        # Generation
        #=====================================================
        genBox = QGroupBox("Manual generation rate")
        genLayout = QVBoxLayout()
        genBox.setLayout(genLayout)
        layout.addWidget(genBox)

        self.man_gen = QRadioButton("Use manual generation")
        genLayout.addWidget(self.man_gen)
        self.man_gen.toggled.connect(self.man_gen_toggled)

        lbl = QLabel("Provide a number for uniform illumination, or a "
                     "space-dependent function, or simply nothing for dark "
                     "conditions. A single variable parameter is allowed and "
                     "will be looped over during the simulation.")
        lbl.setStyleSheet("qproperty-alignment: AlignJustify;")
        lbl.setWordWrap(True)
        genLayout.addWidget(lbl)

        genForm = QFormLayout()
        self.gen = QLineEdit("", self)
        attach_expression_check(self.gen)
        genForm.addRow("Expression [cm\u207B\u00B3s\u207B\u00B9]", self.gen)
        self.paramName = QLineEdit("", self)
        genForm.addRow("Parameter name", self.paramName)

        self.gen.setEnabled(False)
        self.paramName.setEnabled(False)

        genLayout.addLayout(genForm)

        # Absorb spare vertical space at the bottom so the group boxes keep their
        # natural height (top-aligned) instead of stretching and overlapping.
        layout.addStretch()


    def builder2(self):
        builderLayout = QVBoxLayout()
        self.tabLayout.addLayout(builderLayout)

        matBox = QGroupBox("Materials")
        matBox.setMinimumWidth(360)
        vlayout = QVBoxLayout()
        matBox.setLayout(vlayout)
        builderLayout.addWidget(matBox)


        # Combo box to keep track of materials
        matLayout = QHBoxLayout()
        self.box = QComboBox()
        self.box.currentIndexChanged.connect(self.comboSelect)
        self.matNumber = -1

        # Add, remove and save buttons
        self.newButton = QPushButton("New")
        self.newButton.clicked.connect(self.addMat)
        self.newButton.setEnabled(False) # disable on start
        self.saveButton = QPushButton("Save")
        self.saveButton.clicked.connect(self.saveMat)
        self.removeButton = QPushButton("Remove")
        self.removeButton.setEnabled(False) # disabled on start
        self.removeButton.clicked.connect(self.removeMat)
        matLayout.addWidget(self.box)
        matLayout.addWidget(self.newButton)
        matLayout.addWidget(self.saveButton)
        matLayout.addWidget(self.removeButton)
        vlayout.addLayout(matLayout)

        # Reminder to save
        vlayout.addWidget(QLabel("Save a material before adding a new one."))

        # Location
        locLayout = QHBoxLayout()
        self.loc = QLineEdit("", self)
        attach_expression_check(self.loc)
        self.lbl = QLabel("Location")
        locLayout.addWidget(self.lbl)
        locLayout.addWidget(self.loc)
        vlayout.addLayout(locLayout)

        # Label explaining how to write location
        self.ex = QLabel("Tip: Define the region for y < 1.5 µm or y > 2.5 µm with (y < 1.5e-6) | (y > 2.5e-6). Use the bitwise operators | for `or`, and & for `and`.")
        self.ex.setStyleSheet("qproperty-alignment: AlignJustify;")
        self.ex.setWordWrap(True)
        vlayout.addWidget(self.ex)

        # Doping guidance (B.4): the N_D / N_A rows are the top two table rows.
        doping_hint = QLabel("Doping: set N_D > 0 for an n-type region and "
                             "N_A > 0 for a p-type region. Create one material "
                             "entry per doped region.")
        doping_hint.setWordWrap(True)
        doping_hint.setStyleSheet("color: gray;")
        vlayout.addWidget(doping_hint)


        # Table for material parameters
        self.table = QTableWidget()
        self.table.setRowCount(17)
        self.table.setColumnCount(2)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        header.setStretchLastSection(True)
        vlayout.addWidget(self.table)

        # set table
        self.materials_list = []

        self.rows = ("N_D", "N_A", "Nc", "Nv", "Eg", "epsilon", "mass_e", "mass_h",\
                     "mu_e", "mu_h", "Et", "tau_e", "tau_h", "affinity",\
                     "B", "Cn", "Cp")
        columns = ("Value", "Unit")
        self.table.setVerticalHeaderLabels(self.rows)
        self.table.setHorizontalHeaderLabels(columns)
        # Inline doping tooltips on the N_D / N_A row headers.
        self.table.verticalHeaderItem(0).setToolTip(
            "Donor density: set > 0 for an n-type region.")
        self.table.verticalHeaderItem(1).setToolTip(
            "Acceptor density: set > 0 for a p-type region.")

        self.units = [u"cm\u207B\u00B3", u"cm\u207B\u00B3",\
                 u"cm\u207B\u00B3", u"cm\u207B\u00B3", "eV", "NA", "NA", "NA",
                 u"cm\u00B2/(V s)",\
                 u"cm\u00B2/(V s)", "eV", "s", "s", "eV", u"cm\u00B3/s",\
                 u"cm\u2076/s", u"cm\u2076/s"]

        # Initialize table
        mt = {'Nc': 1e19, 'Nv': 1e19, 'Eg': 1, 'epsilon': 10, 'mass_e': 1, \
              'mass_h': 1, 'mu_e': 100, 'mu_h': 100, 'Et': 0, \
              'tau_e': 1e-6, 'tau_h': 1e-6, 'affinity': 0, \
              'B': 0, 'Cn': 0, 'Cp': 0, 'location': None, 'N_D':0, 'N_A':0}

        values = [mt[i] for i in self.rows]
        for idx, (val, unit) in enumerate(zip(values, self.units)):
            self.table.setItem(idx, 0, make_cell_item(val))
            item = QTableWidgetItem(unit)
            item.setFlags(Qt.ItemIsEnabled)
            self.table.setItem(idx,1, item)


        self.matNumber += 1
        idx = self.matNumber
        self.materials_list.append({})

        loc = self.loc.text()
        self.materials_list[idx]['location'] = loc

        # get params
        for row in range(17):
            item = self.table.item(row, 0)
            key = self.rows[row]
            self.materials_list[idx][key] = read_cell_value(item)

        self.box.addItem("Material " + str(self.matNumber + 1))
        self.box.setCurrentIndex(self.matNumber)


        #=====================================================
        # Defects
        #=====================================================
        defectBox = QGroupBox("Planar Defects")
        dvlayout = QVBoxLayout()
        defectBox.setLayout(dvlayout)
        builderLayout.addWidget(defectBox)

        # Combo box to keep track of defects
        self.hbox = QHBoxLayout()
        self.defectBox = QComboBox()
        self.hbox.addWidget(self.defectBox)
        self.defectBox.currentIndexChanged.connect(self.comboSelect2)
        self.defectNumber = -1

        # Add and save buttons
        self.defectButton = QPushButton("New")
        self.defectButton.clicked.connect(self.addDefects)
        self.saveButton2 = QPushButton("Save")
        self.saveButton2.clicked.connect(self.saveDefect)
        self.saveButton2.setEnabled(False) # disabled on start
        self.removeButton2 = QPushButton("Remove")
        self.removeButton2.setEnabled(False) # disabled on start
        self.removeButton2.clicked.connect(self.removeDefect)
        self.hbox.addWidget(self.defectButton)
        self.hbox.addWidget(self.saveButton2)
        self.hbox.addWidget(self.removeButton2)

        dvlayout.addLayout(self.hbox)


        # Reminder to save
        dvlayout.addWidget(QLabel("Save a defect before adding a new one."))

        self.clocLayout = QHBoxLayout()
        self.cloc = QLineEdit("(x1, y1), (x2, y2)")
        attach_expression_check(self.cloc)
        self.clbl = QLabel("Location")
        self.clocLayout.addWidget(self.clbl)
        self.clocLayout.addWidget(self.cloc)
        self.cloc.hide()
        self.clbl.hide()
        dvlayout.addLayout(self.clocLayout)

        # Table for defect properties
        self.ctable = QTableWidget()
        self.ctable.setRowCount(5)
        self.ctable.setColumnCount(2)
        self.ctable.hide()
        cheader = self.ctable.horizontalHeader()
        cheader.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        cheader.setStretchLastSection(True)
        dvlayout.addWidget(self.ctable)
        dvlayout.addStretch()


        # set table
        self.defects_list = []

        self.rows2 = ("Energy", "Density", "sigma_e", "sigma_h", "Transition")
        self.ctable.setVerticalHeaderLabels(self.rows2)

        columns = ("Value", "Unit")
        self.ctable.setHorizontalHeaderLabels(columns)

        self.defectValues = ["0.1", "1e13", "1e-15", "1e-15", "1/0"]
        self.units2 = ["eV", u"cm\u207B\u00B2", u"cm\u00B2", u"cm\u00B2", "NA"]

        for idx, (val, unit) in enumerate(zip(self.defectValues, self.units2)):
            self.ctable.setItem(idx,0, make_cell_item(val))
            item = QTableWidgetItem(unit)
            item.setFlags(Qt.ItemIsEnabled)
            self.ctable.setItem(idx,1, item)


    # display params of selected material
    def comboSelect(self):
        idx = self.box.currentIndex()
        self.matNumber = idx
        mat = self.materials_list[idx]
        values = [mat[i] for i in self.rows]

        self.loc.setText(mat['location'])

        for idx, (val, unit) in enumerate(zip(values, self.units)):
            self.table.setItem(idx,0, make_cell_item(val))

    # add new material
    def addMat(self):
        mt = {'Nc': 1e19, 'Nv': 1e19, 'Eg': 1, 'epsilon': 10, 'mass_e': 1,\
              'mass_h': 1, 'mu_e': 100, 'mu_h': 100, 'Et': 0,\
              'tau_e': 1e-6, 'tau_h': 1e-6, 'affinity': 0,\
              'B': 0, 'Cn': 0, 'Cp': 0, 'location': None, 'N_D':0, 'N_A':0}

        # 1. reinitialize location
        self.loc.clear()

        # 2. reinitialize doping
        self.table.setItem(0,0, make_cell_item(0.0))
        self.table.setItem(1,0, make_cell_item(0.0))
        self.table.show()

        self.matNumber = len(self.materials_list)
        idx = self.matNumber
        self.materials_list.append({})

        # 2. save standard quantities for the material
        # get location
        loc = self.loc.text()
        self.materials_list[idx]['location'] = loc
        # get params
        for row in range(17):
            item = self.table.item(row, 0)
            key = self.rows[row]
            self.materials_list[idx][key] = read_cell_value(item)

        # 3. Increment material number in combo box
        self.box.addItem("Material " + str(self.matNumber + 1))
        self.box.setCurrentIndex(self.matNumber)

        # 4. Disable remove and new buttons
        self.removeButton.setEnabled(False)
        self.newButton.setEnabled(False)
        self.saveButton.setEnabled(True)

    # store data entered
    def saveMat(self):
        # set ID of material
        idx = self.matNumber

        # get location
        loc = self.loc.text()
        self.materials_list[idx]['location'] = loc

        # get params
        for row in range(17):
            item = self.table.item(row, 0)
            key = self.rows[row]
            self.materials_list[idx][key] = read_cell_value(item)

        # disable save, enable remove and new buttons
        self.newButton.setEnabled(True)
        if len(self.materials_list) > 1:
            self.removeButton.setEnabled(True)

        # plot system
        settings = self.getSystemSettings()
        system = parseSettings(settings)
        self.Fig.plotSystem(system, self.materials_list, self.defects_list)

    # remove a material
    def removeMat(self):
        if len(self.materials_list) > 1:
            # remove from list
            idx = self.box.currentIndex()
            del self.materials_list[idx]
            self.matNumber -= 1
            # remove from combo box
            self.box.removeItem(idx)
            # rename all the others
            for idx in range(self.box.count()):
                self.box.setItemText(idx, "Material " + str(idx + 1))

        # disable remove if nothing to remove, enable new mat
        if len(self.materials_list) == 1:
            self.removeButton.setEnabled(False)
            self.newButton.setEnabled(True)
            self.saveButton.setEnabled(True)

    def builder3(self):
        layout3 = QVBoxLayout()
        self.tabLayout.addLayout(layout3)

        #=====================================================
        # View system
        #=====================================================
        box = QGroupBox("View system")
        box.setMinimumWidth(340)
        vlayout = QVBoxLayout()
        box.setLayout(vlayout)
        layout3.addWidget(box)

        self.Fig = MplWindow()
        vlayout.addWidget(self.Fig)


    # display params of selected defect
    def comboSelect2(self):
        idx = self.defectBox.currentIndex()
        self.defectNumber = idx
        if len(self.defects_list) == 0:
            # nothing to display so, hide the table
            self.cloc.hide()
            self.ctable.hide()
        else:
            # display settings of desired defect
            defect = self.defects_list[idx]
            values = [defect[i] for i in self.rows2]

            self.cloc.setText(defect['location'])

            for idx, (val, unit) in enumerate(zip(values, self.units2)):
                self.ctable.setItem(idx,0, make_cell_item(val))
                item = QTableWidgetItem(unit)

    # add new defect
    def addDefects(self):
        mt = {'Energy': "0", 'Density': "1e13", 'sigma_e':
        "1e-15", 'sigma_h': "1e-15", 'Transition': "1/0", 'location': None}

        # reinitialize location
        self.cloc.clear()
        self.cloc.insert("(x1, y1), (x2, y2)")
        self.cloc.show()
        self.clbl.show()

        # reinitialize table
        values = [mt[i] for i in self.rows2]
        for idx, (val, unit) in enumerate(zip(values, self.units2)):
            self.ctable.setItem(idx,0, make_cell_item(val))
        self.ctable.show()

        self.defectNumber = self.defects_list.__len__()
        idx = self.defectNumber
        self.defects_list.append({})

        # get location
        loc = self.cloc.text()
        self.defects_list[idx]['location'] = loc

        # get params
        for row in range(5):
            item = self.ctable.item(row, 0)
            key = self.rows2[row]
            self.defects_list[idx][key] = read_cell_value(item)

        # add "defect number" to combo box
        self.defectBox.addItem("Defect " + str(self.defectNumber + 1))
        self.defectBox.setCurrentIndex(self.defectNumber)

        # Enable save button
        self.saveButton2.setEnabled(True)


    # store data entered
    def saveDefect(self):
        # set ID of defect
        idx = self.defectNumber

        # get location
        loc = self.cloc.text()
        self.defects_list[idx]['location'] = loc

        # get params
        for row in range(5):
            item = self.ctable.item(row, 0)
            key = self.rows2[row]
            self.defects_list[idx][key] = read_cell_value(item)

        # enable remove and new buttons
        self.defectButton.setEnabled(True)
        self.removeButton2.setEnabled(True)

        # plot system
        settings = self.getSystemSettings()
        system = parseSettings(settings)
        self.Fig.plotSystem(system, self.materials_list, self.defects_list)

    # remove a defect
    def removeDefect(self):
        if len(self.defects_list) > 0:
            # remove from list
            idx = self.defectBox.currentIndex()
            del self.defects_list[idx]
            self.defectNumber -= 1
            # remove from combo box
            self.defectBox.removeItem(idx)
            # rename all the others
            for idx in range(self.defectBox.count()):
                self.defectBox.setItemText(idx, "Defect " + str(idx + 1))

        # disable remove if nothing to remove, enable new defect
        self.defectButton.setEnabled(True)
        if len(self.defects_list) > 0:
            self.removeButton2.setEnabled(False)
        if len(self.defects_list) == 0:
            self.removeButton2.setEnabled(False)
            self.saveButton2.setEnabled(False)
            self.clbl.hide()

    def getSystemSettings(self):
        settings = {}

        g1, g2 = self.g1.text(), self.g2.text()
        if g1 != '' and g2 == '':
            settings['grid'] = self.g1.text(),
        elif g1 != '' and g2 != '':
            settings['grid'] = self.g1.text(), self.g2.text()
        else:
            msg = QMessageBox()
            msg.setWindowTitle("Processing error")
            msg.setIcon(QMessageBox.Critical)
            msg.setText("The grid settings cannot be processed.")
            msg.setEscapeButton(QMessageBox.Ok)
            msg.exec_()
            return

        settings['materials'] = self.materials_list
        settings['defects'] = self.defects_list

        ##########################  UPDATE THIS  #############################
        
        settings['ill_onesun'] = self.onesun.isChecked()
        settings['ill_monochromatic'] = self.monochromatic.isChecked()
        settings['ill_wavelength'] = self.wavelength.text()
        settings['ill_power'] = self.power.text()
        
        settings['abs_usefile'] = self.absfile.isChecked()
        settings['abs_useralpha'] = self.useralpha.isChecked()
        settings['abs_alpha'] = self.alpha.text()
        settings['abs_file'] = self.alphafile.text()
        
        settings['use_manual_g'] = self.man_gen.isChecked()        
        generation = self.gen.text().replace('exp', 'np.exp')
        settings['gen'] = generation, self.paramName.text()
        
        ##########################  UPDATE THIS  #############################        
        
        return settings

    def update_grid_summary(self):
        """Refresh the meshing summary label from the current grid text (B.2)."""
        parts = []
        warn = False
        for axis, edit in (("x", self.g1), ("y", self.g2)):
            stats = grid_axis_stats(edit.text())
            if stats is None:
                continue
            piece = "{0}: {1} nodes".format(axis, stats["nodes"])
            if stats["min_spacing"] is not None:
                piece += ", min spacing {0:.3g} cm".format(stats["min_spacing"])
            if stats["max_ratio"] is not None and stats["max_ratio"] > 5:
                piece += "  ⚠ adjacent-segment spacing ratio {0:.1f}× " \
                         "(>5× can hurt convergence)".format(stats["max_ratio"])
                warn = True
            parts.append(piece)
        self.gridSummary.setText("\n".join(parts))
        self.gridSummary.setStyleSheet("color: #b00000;" if warn else "color: gray;")

    def browse(self):
        dialog = QFileDialog()
        tfile = dialog.getOpenFileName(None, "Select file", "")
        self.alphafile.setText(tfile[0])

    def onesun_toggled(self):
        #  enable Metal work function input
        self.wavelength.setDisabled(True)
        self.power.setDisabled(True)

    def monochromatic_toggled(self):
        #  enable Metal work function input
        self.wavelength.setEnabled(True)
        self.power.setEnabled(True)

    def useralpha_toggled(self):
        self.alphafile.setDisabled(True)
        self.alpha.setEnabled(True)
        self.browseBtn.setDisabled(True)

    def absfile_toggled(self):
        self.alphafile.setEnabled(True)
        self.alpha.setDisabled(True)
        self.browseBtn.setEnabled(True)

    def man_gen_toggled(self):
        if self.man_gen.isChecked() == True:
            value = True
            #self.tabsTable.simulation.other.setChecked(False)
        else:
            value = False

        self.alphafile.setDisabled(value)
        self.alpha.setDisabled(value)
        self.wavelength.setDisabled(value)
        self.power.setDisabled(value)
        self.useralpha.setDisabled(value)
        self.alpha.setDisabled(value)
        self.absfile.setDisabled(value)
        self.onesun.setDisabled(value)
        self.monochromatic.setDisabled(value)
        self.gen.setEnabled(value)
        self.paramName.setEnabled(value)


