# MLIP calculations for Nd2GeMoO8

This script and the included data files calculates the phonon INS spectrum for Nd2GeMoO8 as part of the paper "Enhanced Magnetocaloric Effect via Quasi-Quartet Crystal Field Levels in Nd2GeMoO8" by W. Carry et al.

In order to run it you need to install both Mantid and Janus-Core, which currently can only be done using Conda:

```
mamba create -n janus311 -c mantid mantidworkbench=6.13 ase codecarbon phonopy pymatgen rich typer pytorch e3nn=0.4.4 opt_einsum torch-ema torchmetrics matscipy python-lmdb orjson
mamba activate janus311
python -m pip install --no-deps janus-core mace-torch
```

Then run the script, which will create a folder called `janus_results` with several `.png` files of the INS spectrum.

```
python nd2gemoo8.py
```

The calculation takes around an hour on a typical desktop (4-core) computer.
You can reduce the time by reducing the supercell size in line 25 (default 15 Angstrom).
