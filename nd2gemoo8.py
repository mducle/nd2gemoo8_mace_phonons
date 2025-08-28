import ase
import ase.io.cif
from janus_core.calculations.phonons import Phonons
import matplotlib.pyplot as plt
import numpy as np
import euphonic
from euphonic.cli.utils import _bands_from_force_constants, _get_debye_waller
from euphonic.powder import sample_sphere_structure_factor
from euphonic import ureg
import euphonic.plot as eplt
import os
import pymatgen.io.ase
import pymatgen.transformations.advanced_transformations
import mantid.simpleapi as s_api
import mslice.cli as mc
import mslice.plotting.pyplot as mplt
import re

save_yaml = False  # Set to True to save phonopy yaml files

# Loads the structure and generate a supercell of minimum length 15 Angstrom
print('Loading cif and setting up calculation')
cc = ase.io.read('ICSD_CollCode180588.cif')
ps = pymatgen.io.ase.AseAtomsAdaptor.get_structure(cc)
sc = pymatgen.transformations.advanced_transformations.CubicSupercellTransformation(min_length=15.0).apply_transformation(ps)
# Replace half of the Mo sites with Ge in the supercell
ind_mo = np.where([sp.name == 'Mo' for sp in sc.species])[0]
ind_rep = []
while len(ind_rep) != int(len(ind_mo) / 2):
    ind_rep = ind_mo[np.where(np.random.rand(len(ind_mo)) < 0.5)]
for ii in ind_rep:
    sc.replace(ii, 'Ge')
cc = sc.to_ase_atoms()
fname = cc.get_chemical_formula()

# Prints some information
print(cc)
print(fname)
print(cc.get_chemical_symbols())

# Runs calculations with the medium MACE foundation model (could also use small MACE or ORB)
#archkwds = {'arch':"mace_mp", 'model':"small"}
#archkwds = {'arch':"orb", 'model':"orb-v3-conservative-inf-omat"}
print('Running janus calculation')
archkwds = {'arch':"mace_mp", 'model':"medium-mpa-0"}
phonons_mace = Phonons(
    struct=cc.copy(),
    device="cpu",
    calc_kwargs={"default_dtype": "float64"},
    supercell=[1, 1, 1],
    displacement=0.01,
    temp_step=2.0,
    temp_min=0.0,
    temp_max=2000.0,
    minimize=True,
    minimize_kwargs={"filter_kwargs": {"hydrostatic_strain": False}, "fmax":0.1, 'optimizer':'MDMin'},
    force_consts_to_hdf5=save_yaml,
    plot_to_file=save_yaml,
    symmetrize=False,
    write_full=False,
    write_results=save_yaml,
    **archkwds
)
phonons_mace.calc_force_constants()
print(phonons_mace.struct.cell.cellpar())

# Loads the calculated data into Euphonic to calculate the INS spectrum
if save_yaml:
    phonons_mace.calc_bands(write_bands=True)
    fc = euphonic.ForceConstants.from_phonopy(summary_name=f'janus_results/{fname}-phonopy.yml', fc_name=f'janus_results/{fname}-force_constants.hdf5')
else:
    from phonopy.interface.calculator import get_calculator_physical_units
    from euphonic.crystal import Crystal
    from euphonic.force_constants import ForceConstants
    from euphonic.util import convert_fc_phases
    phonon = phonons_mace.results['phonon']
    cell_vec, atom_r, atom_mass, atom_typ = (getattr(phonon.primitive, attr) for attr in ['cell', 'scaled_positions', 'masses', 'symbols'])
    units = get_calculator_physical_units(phonon.calculator)
    fc_unit = units['force_constants_unit'] if 'force_constants_unit' in units else units['force_constants']
    fc_unit = fc_unit.split('/')[0] + '/(' + '/('.join([d+')' for d in re.findall(r'/([^/]+)', fc_unit)])
    crystal = Crystal(cell_vec*ureg('angstrom'), atom_r, np.array(atom_typ), atom_mass*ureg('amu'))
    p_to_u_matrix = np.linalg.inv(phonon.primitive.primitive_matrix).transpose()
    sc_matrix = np.rint(np.matmul(phonon.supercell.supercell_matrix, p_to_u_matrix)).astype(np.int32)
    sc_atom_r = np.einsum('ij,jk->ik', phonon.supercell.scaled_positions, sc_matrix)
    pc_to_sc_atom_idx, sc_to_pc_atom_idx = np.unique(phonon.supercell.s2u_map, return_inverse=True)
    fc_mat, cell_origins = convert_fc_phases(phonon.force_constants, atom_r, sc_atom_r, pc_to_sc_atom_idx, sc_to_pc_atom_idx, sc_matrix)
    fc_mat = fc_mat * ureg(fc_unit.replace('au', 'bohr').replace('Angstrom', 'angstrom'))
    fc = ForceConstants(crystal, fc_mat, sc_matrix, cell_origins)
    
bands, x_tick_labels, split_args = _bands_from_force_constants(fc, q_distance=0.01*ureg('1 / angstrom'), frequencies_only=True)
bands.frequencies_unit = 'meV' # 'THz'
fig = eplt.plot_1d(bands.get_dispersion())

# Computes the powder average, printing progress every 10th |Q|-point
tt = 5*ureg('K')
dw = _get_debye_waller(tt, fc) # use default grid spacing of 0.1 1/A
qbins = np.linspace(0, 12, 201) * ureg('1 / angstrom')
qbin_cens = (qbins[:-1] + qbins[1:]) / 2
ebins = np.linspace(0, 100, 501) * ureg('meV')
z_data = np.empty((len(qbin_cens), len(ebins) - 1))
for iq, q in enumerate(qbin_cens):
    if iq % 10 == 0: print(iq, q)
    spec1d = sample_sphere_structure_factor(fc, q, dw=dw, temperature=tt, sampling='golden', jitter=True, energy_bins=ebins, npts=500)# / 1.2)
    z_data[iq, :] = spec1d.y_data.magnitude
spec2d = euphonic.Spectrum2D(qbins, ebins, z_data*spec1d.y_data.units)
spec2d.broaden(x_width=0.2*ureg('1 / angstrom'), y_width=2*ureg('meV'))
fig = eplt.plot_2d(spec2d, vmin=0, vmax=2)
spec2d.to_json_file(f'janus_results/{fname}-powder_spectrum.json')
#np.savez('janus_results/powder_data.npz', x_data=spec2d.x_data.m, y_data=spec2d.y_data.m, z_data=spec2d.z_data.m, allow_pickle=False)
plt.savefig(f'janus_results/{fname}-powder.png')

# Loads the INS data using Mantid and extract calculated spectra into plane np arrays
ws_MAR30231_80meV = mc.Load(Filename='MAR30231_80meV.nxspe', OutputWorkspace='MAR30231_80meV')
xdat, ydat, zdat = (spec2d.x_data.m, spec2d.y_data.m, spec2d.z_data.m)

# Make the 2D plot (3 panels: data, calc, difference)
slice_ws = mc.Slice(ws_MAR30231_80meV, Axis1="|Q|,0.0,12.0,0.06", Axis2="DeltaE,0.0,100.0,0.2", NormToOne=False)
zmeas = slice_ws.raw_ws.extractY()
fig, ax = plt.subplots(1, 3, figsize=(15,5))
mesh1 = ax[0].pcolormesh(xdat, ydat, zmeas.T, vmin=0, vmax=0.02)
mesh2 = ax[1].pcolormesh(xdat, ydat, zdat.T*67/4500, vmin=0, vmax=0.02)
mesh3 = ax[2].pcolormesh(xdat, ydat, (zmeas-zdat*67/4500).T, vmin=0, vmax=0.02)
for ii, msh in enumerate([mesh1, mesh2, mesh3]):
    ax[ii].set_ylim(0, 65)
    fig.colorbar(msh, ax=ax[ii])
plt.savefig(f'janus_results/{fname}-INS_2D.png')

# Make the 1D plot
cut_ws_0 = mc.Cut(ws_MAR30231_80meV, CutAxis="DeltaE,-10.0,60.0,0.25", IntegrationAxis="|Q|,8.0,12.0,0.0", NormToOne=False, IntensityCorrection=False, SampleTemperature=None)
fig = mplt.gcf()
fig.clf()
ax = fig.add_subplot(111, projection="mslice")
ax.errorbar(cut_ws_0, label="MAR30231_80meV 8.00<|Q|<12.00", color="black", marker="o", ls="none", lw=1.5, plot_over=False)
idx = np.where(xdat > 8)[0]
ycut = np.sum(zdat[idx-1,:], axis=0)
xcut = (ydat[1:] + ydat[:-1]) / 2
ax.plot(xcut, ycut/4500, '-r', label='MLIP Calculation')
ax.set_title('', fontsize=12.0)
ax.set_ylabel(r'Signal/#Events', fontsize=10.0)
ax.set_xlabel(r'Energy Transfer (meV)', fontsize=10.0)
ax.set_ylim(bottom=0, top=0.05)
ax.set_xlim(left=-10, right=60)
mplt.savefig(f'janus_results/{fname}-INS_1D.png')
