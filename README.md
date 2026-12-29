# SAMOS (Suite for Analysis of Molecular Simulations)

This software, distributed openly and free of charge (see LICENCE), analyzes
molecular dynamics simulations.  Currently implemented are:

* Tracer and charge diffusion coefficients from the mean-square displacement
  (MSD) or the integral of the velocity autocorrelation function (VAF)
* Vibrational density of states (power spectrum / VDOS)
* Atomic probability densities
* Radial distribution functions
* Several plotting utilities

Everything is pure Python (numpy/scipy). It used to lean on Fortran 90
(wrapped with f2py) and optionally C++ with OpenMP for the
computationally intensive parts; see "Backwards-incompatible changes"
below for what replaced each of those and why.

---

## Installation

```bash
pip install .
```

That brings in `numpy`, `ase`, `scipy` and `matplotlib`.

Drawing an ionic density in 3D needs `pyvista`, which is left out of
that list because of its size:

```bash
pip install ".[plot3d]"
```

No compiler is needed -- there is nothing left to build. (If you're
on an older checkout that still expects gfortran or a C++ toolchain,
pull the latest; see "Backwards-incompatible changes" below.)

---

## Examples

Working examples are in the `examples/` directory:

| Folder | What it shows |
|--------|---------------|
| `ex1-compute-MSD-from-LAMMPS/` | MSD from a LAMMPS dump |
| `ex2-compute-VAF-from-extxyz/` | VAF and VDOS from an extxyz file |
| `ex3-compute-RDF/` | Radial distribution function |
| `ex4-using-the-script/` | The three above reproduced with the command-line tools |
| `ex5-compute-ionic-density/` | Ionic probability density, written as a VTK grid and drawn |

Run `bash run.sh` from inside `examples/ex4-using-the-script/` to see
every command in action; the paths in it are relative to that
directory.

---

## Command-line usage

Every analysis is its own command, taking a trajectory path followed by
its options:

```
samos-msd TRAJECTORY [options]
```

| Command | What it computes |
|---------|------------------|
| `samos-msd` | Mean-square displacement and the diffusion coefficient |
| `samos-vaf` | Velocity autocorrelation function and its integral |
| `samos-vdos` | Vibrational density of states (Welch periodogram) |
| `samos-rdf` | Radial distribution function and its running integral |
| `samos-adf` | Angular distribution function over bond triplets |
| `samos-density` | Gaussian-broadened probability density, as a grid file |
| `samos-convert` | Read a LAMMPS dump and write it as a trajectory |

`samos` is a dispatcher for the same commands, so that `samos` on its
own lists what is available:

```bash
samos            # list the commands
samos msd ...    # identical to samos-msd ...
```

Options may be given in any order, with one exception: **put the
trajectory path first**.  A list-valued option such as `--species Li O`
placed immediately before the path swallows it, because argparse cannot
tell where the list ends and the path begins.

Time values are plain floats; the unit is set with `--t-unit`
(choices: `fs`, `ps`, `dt`; default: `ps`).

### Options accepted by every analysis command

`samos-convert` has a command line of its own; `samos-convert --help`
lists it.  The three output options at the bottom of this table belong
to the commands that produce a curve.  `samos-density` writes a grid
file, so it takes no `--write`; it has `--plot` and `--savefig` of its
own, which draw an isosurface rather than a curve.

| Flag | Description |
|------|-------------|
| `--format NAME` | How to read the file: `samos`, `lammps`, or any format ASE reads (`extxyz`, `cif`, `traj`, ...); the default `auto` goes by the file |
| `--lammps` | Read as LAMMPS dump (file must have an `element` column) |
| `--lammps-types SYM ...` | Read as LAMMPS dump; map integer types to symbols in order |
| `--lammps-elements SYM...\|FORMULA` | Read as LAMMPS dump; assign symbols per atom or via formula |
| `--units SYSTEM` | Convert arrays from a named unit system to samos internal units |
| `--lammps-input FILE` | LAMMPS input script of the run, read for the unit system and the length of an MD step |
| `-i/--index SLICE` | Analyse only these frames, e.g. `::10` or `500:1500:2` |
| `--species SYM ...` | Restrict analysis to these chemical symbols |
| `--allow-missing-species` | Drop a requested species the file does not contain instead of stopping |
| `--transform-species SYM` | Relabel all atoms as SYM |
| `--write FILE` | Write results to a CSV file |
| `--plot` | Show the plot interactively |
| `--savefig FILE` | Save the plot to FILE |
| `-q/--quiet` | Silence the analyzer progress output |

### What a command does when something is wrong

A mistake in the input -- a species the file does not contain, a format name that is not one, a file that is not there -- is reported as one line, `samos-rdf: error: ...`, and the command exits 2.
`--allow-missing-species` on a file that contains none of them writes nothing and exits 0, so a shell loop over many trajectories goes on to the next.
Anything else is reported as a serious error, with the traceback and a pointer to the issue tracker, and the command exits 1.

### Options that need a real trajectory

These are accepted by `samos-msd`, `samos-vaf` and `samos-vdos`, but
**not** by `samos-rdf` or `samos-adf`.  A time between frames presumes
the frames are a time series, and recentering and deriving velocities
both presume that atom *i* is the same atom in every frame.  The RDF
and the ADF work one frame at a time and need none of that, so they do
not offer them.

| Flag | Description |
|------|-------------|
| `--timestep FS` | Time between frames (fs); overrides the file, `--lammps-input` and `--time-file` |
| `--time-file FILE` | A file beside the trajectory holding a time column, e.g. a `fix ave/time` table or an i-PI output file |
| `--time-column NAME` | Its time column, by name or 1-based number, where the file does not name its columns |
| `--step-column NAME` | Its step column, which the frames of a dump are matched by |
| `--recenter` | Subtract centre-of-mass motion before analysis |
| `--compute-velocities` | Derive velocities from positions (Verlet formula) |
| `--precision {auto,fp32,fp64}` | Precision to read and compute at (default `auto`) |
| `--ignore-positions` | Keep the velocities, forces and cells, drop the positions |

`-n/--nblocks N` splits the trajectory into N blocks and is accepted by
`samos-msd`, `samos-vaf` and `samos-vdos`.  It is not accepted by
`samos-rdf` and `samos-adf`, which do not block-average.
On `samos-msd` and `samos-vaf` it defaults to `auto`; see below.

### The fit window and the blocks, measured rather than guessed

`samos-msd` and `samos-vaf` default to `-ts auto -te auto -n auto`, which reads the window and the block length off the trajectory itself.

For the MSD, the window is where the MSD grows linearly with time: the local slope of the MSD against time in log-log coordinates, which is 2 while an atom flies free, below 1 while it is caged, and 1 once it diffuses.
The widest range of lags where that slope sits at 1 is the window.
For the VAF, the window starts where the VAF has decayed into the noise of its own tail, which is where its running integral stops growing.

The block length comes from the statistical inefficiency of the squared displacements: how many steps one independent sample of the diffusion coefficient is worth.
A block is made at least that long and at least as long as the fit window, and the window is in turn capped so that five blocks fit, since the spread over fewer than five says little.
Both the window and the block layout are printed:

```
    ! Window and blocks worked out from the trajectory
      I will fit from 130 (130.0 ps) to 1666 (1666.0 ps)
      local slope of the MSD there (1 is diffusive): Ge 0.05, Li 0.95, P 0.05, S 0.03
      one sample is worth 102 step(s) (102 ps): 5 block(s)
```

That is a superionic conductor: Li diffuses, the framework does not, and the window comes from Li alone.
A species whose slope is nowhere near 1 does not get a say in the window; it is still fitted over it, and its diffusion coefficient comes out consistent with zero, which is the right answer for it.

Naming either end of the window keeps that end and measures the other, so `-ts auto -te 100` fits up to 100 ps and lets the data say where to start.
Fitting from below where the MSD becomes linear is allowed and warned about, with the slope over the window given so you can see how far off linear it is.
Where no species is diffusive at any lag, there is nothing to fit: the command says so, names the largest slope it found, and exits 2.
That is usually a trajectory too short for the diffusion it is being asked about.

`samos-vdos` keeps `-n 1` and does not accept `auto`: its blocks trade frequency resolution against spread, which is a choice rather than a measurement.

### Where the time between frames comes from

A dump says how many MD steps lie between frames but never how long a
step was, and extxyz has no convention for either.  Without
`--timestep`, samos takes what it can from the file and from what is
pointed at beside it:

| Source | What it supplies |
|--------|------------------|
| `ITEM: TIME` and `ITEM: UNITS` in the dump, from `dump_modify time yes` and `units yes` | the elapsed time of every frame, and the unit it is in |
| `--lammps-input` | `units` and `timestep`, so femtoseconds per MD step |
| `--time-file` | a time column, matched to the frames by step number |
| `time=` on an extxyz comment line | the time of every frame, read as femtoseconds |

Whichever applies is printed with its source, and `-q` silences that.
Where two sources disagree neither is used and the run stops, so pass
`--timestep` to settle it.  An input script that could have redefined
what was read, by a `jump` or a second `timestep` command, is not used
at all and says why.

```bash
# the script that ran it names the unit system and the MD step
samos-vdos traj.lammpstrj --lammps --lammps-input in.lmp --units metal

# or a table written alongside it, by column name
samos-vdos traj.lammpstrj --lammps --units metal \
    --time-file thermo.dat --time-column v_time
```

### Files whose frames hold different atoms

`samos-rdf` and `samos-adf` read a file whose frames differ in atom
count, species and cell -- a set of unrelated structures rather than a
trajectory.  Every frame is analysed and normalised on its own and the
results averaged, so this needs no correspondence between one frame's
atoms and the next's.

```bash
# structures.extxyz holds, say, Si8O16, Si12O24 and Al6O9
samos-rdf structures.extxyz --radius 4
samos-adf structures.extxyz --radius 2 --species-triplets O-Si-O
```

One thing to know about the averaging: a frame holding none of a pair's
species contributes nothing to that pair and still counts in the
average, so g(r) tends to the fraction of frames containing both
species rather than to 1.  That is the composition-averaged correlation
of the whole set.  The ADF is averaged the same way, per frame over
that frame's own center atoms, so a triplet is scaled by the fraction
of frames holding its center species.

`samos-adf` needs its bonds detected per frame for this, which `-r` and
`--bonds` do.  `--bonds-file` reads a LAMMPS `Bonds` section, a list of
global atom indices, and so still needs every frame to hold the same
atoms; so does `--static-bonds`, which freezes one frame's topology for
the rest of the run.  Both say so rather than producing nonsense.

`samos-msd`, `samos-vaf` and `samos-vdos` refuse such a file, and say
why: a correlation function in time has nothing to correlate if the
atoms change between frames.

### Reading LAMMPS dump files

A dump is recognised by its contents, so reading one takes no flag at all.
The flags below say how to resolve element names, which a dump without an `element` column does not carry, and `--format lammps` forces the reader on a file that samos would otherwise hand to ASE.

```bash
# Dump has an 'element' column -- no element list needed
samos-msd traj.lammpstrj --lammps --timestep 2

# Dump has a 'type' column -- supply symbols in LAMMPS type order
samos-msd traj.lammpstrj --lammps-types Li Ge P S --timestep 2

# No type or element column -- supply one symbol per atom
# Accepts a formula string or a space-separated list
samos-msd traj.lammpstrj --lammps-elements Li10GeP2S12 --timestep 2
samos-msd traj.lammpstrj --lammps-elements Al Al Al --timestep 2

# A file whose name says nothing about its contents
samos-rdf frames.dat --format extxyz -r 5
```

Preprocessing, on the commands that take a trajectory:

```bash
# Remove centre-of-mass drift
samos-msd traj.extxyz --recenter

# Derive velocities from positions (needed for VAF and VDOS when the
# trajectory does not store them)
samos-vaf traj.extxyz --compute-velocities
```

### Working precision

`--precision fp32` halves what a trajectory costs on disk and in memory, and runs the correlations through single-precision FFTs.
`fp64` forces double precision.
`auto`, the default, makes no decision of its own: it keeps whatever the file already holds, and stores fp64 when reading a LAMMPS dump, so nothing on disk is ever narrowed unasked.

```bash
# Store and analyse a 2501-frame dump in single precision
samos-vdos traj.lammpstrj --lammps --timestep 10 --precision fp32

# Write a single-precision trajectory out once, analyse it many times
python -m samos.io.lammps traj.lammpstrj --types Li Ge P S \
    --precision fp32 -o traj.tar.gz
```

The conversion factors are applied in double precision and the result rounded once, whichever precision is asked for.
Which analyses honour `fp32` is a property of their algorithm, and is registered in `_MIN_DTYPE` in `samos/utils/precision.py`:

| Analysis | Narrowest it runs at | Why |
|----------|---------------------|-----|
| VAF, VDOS | fp32 | Velocities are zero-mean and bounded, and the correlation is read straight off the FFT |
| MSD | fp64 | The identity subtracts two quantities of size `nstep * \|r\|^2` whose difference at short lag is smaller than the error an fp32 FFT leaves in either one |

So `samos-msd --precision fp32` computes at fp64 and says so once:

```
--precision fp32 was requested, but the MSD kernel needs to run at
fp64; computing at fp64.
```

A requested narrowing that the analysis can take is silent -- it is what was asked for.
Only the floor overriding a request is worth a line, and reading an fp32 trajectory with no `--precision` at all never warns.

No result array's dtype depends on the flag.
The per-atom correlations run at the precision asked for, but every accumulator they are summed into is fp64 and is stored as such, so a CSV or a saved `TimeSeries` reads the same either way.

### Trajectories without positions

The VAF and the VDOS are computed from the velocities alone, so the positions need not be there.
A dump whose header has no `x/y/z` columns reads as it stands, and `--ignore-positions` throws away the columns that are there -- for a dump they are not even parsed.
Together with `--precision fp32` this quarters what a velocity trajectory costs.

```bash
# Analyse a dump that carries positions, keeping only the velocities
samos-vdos traj.lammpstrj --lammps --timestep 10 \
    --ignore-positions --precision fp32

# Write one out once, analyse it many times
python -m samos.io.lammps traj.lammpstrj --types Li Ge P S \
    --ignore-positions --precision fp32 -o vel.tar.gz
```

Nothing else about the read changes: the velocities, forces, cells, thermo columns and `-a` columns are all still there, the reference structure still names the atoms, and the frame count, `--skip` and `--nsteps` all mean what they meant.
A dump holding nothing per atom at all reads as the cell of every frame, which is what an analysis of its fluctuations needs.

What needs the positions says so:

| Asked for | What happens |
|-----------|--------------|
| `samos-msd --ignore-positions` | Refused when the arguments are parsed |
| `samos-msd` on a trajectory stored without them | `ValueError` naming the trajectory |
| `--recenter`, `--compute-velocities` | `ValueError` naming the flag |
| `--ignore-positions` with `--changing-atoms structures` or an extxyz export | Refused when the arguments are parsed |
| `get_step_atoms`, `get_ase_trajectory` | `ValueError`, so no frame is written out with coordinates of zero |

### Selecting frames

`-i/--index` takes a Python slice and restricts the analysis to those
frames:

```bash
# First 1000 frames
samos-msd traj.extxyz --index :1000

# Every 10th frame
samos-rdf traj.extxyz --index ::10 --radius 6

# Every 2nd frame between 500 and 1500
samos-msd traj.extxyz --index 500:1500:2
```

A stride multiplies the timestep by the same factor, so time axes stay
in real femtoseconds: `--index ::10` on a 2 fs trajectory yields lags
spaced 20 fs apart, not 2 fs.

Combining a stride with `--compute-velocities` derives velocities from
the retained frames only, across the wider spacing.  That is consistent
but coarser than differencing every frame, and the commands warn when
you do it.

### MSD

```bash
# Window and blocks measured from the trajectory
samos-msd traj.extxyz

# Fit window 2-4 ps, 6 blocks, Li and O species
samos-msd traj.extxyz --species Li O -n 6 --t-start-fit 2 --t-end-fit 4

# Fit up to 100 ps, with the start and the blocks measured
samos-msd traj.lammpstrj --lammps --timestep 1000 --t-end-fit 100

# Specify fit window in femtoseconds
samos-msd traj.extxyz --t-start-fit 2000 --t-end-fit 4000 --t-unit fs

# Fit window in timesteps
samos-msd traj.extxyz --t-start-fit 160 --t-end-fit 320 --t-unit dt

# write results to CSV and save a plot
samos-msd traj.extxyz --write msd.csv --savefig msd.png

# LAMMPS dump, Li species, 3 blocks
samos-msd traj.lammpstrj --lammps-types Li Ge P S --timestep 1000 \
    --species Li -n 3 --t-start-fit 50 --t-end-fit 100
```

Command options: `-s/--stepsize N`, `-ts/--t-start-fit T`,
`-te/--t-end-fit T`, `--t-unit UNIT`.
`-ts`, `-te` and `-n` default to `auto`.

### VAF

VAF and VDOS require velocities.  If the trajectory file does not store
them, add `--compute-velocities` to derive them from positions -- which
is only possible if every timestep was written.

```bash
# Window and blocks measured from the trajectory
samos-vaf traj.extxyz

# 12 blocks, integral-averaging window 2-4 ps, max lag time 5 ps
samos-vaf traj.extxyz -n 12 --t-start-fit 2 --t-end-fit 4 --t-end 5

# extxyz without velocities: derive from positions first
samos-vaf traj.extxyz --compute-velocities --timestep 2 \
    -n 4 --t-start-fit 1 --t-end-fit 5

# Remove rigid-body angular momentum
samos-vaf traj.extxyz --compute-velocities \
    --remove-angular-momentum --t-start-fit 1 --t-end-fit 5

# Write VAF to CSV and save plot
samos-vaf traj.extxyz --compute-velocities --write vaf.csv --savefig vaf.png
```

Command options: `-s/--stepsize N`, `-ts/--t-start-fit T`,
`-te/--t-end-fit T`, `--t-end T`, `--t-unit UNIT`,
`--integration {trapezoid,simpson}`, `-a/--remove-angular-momentum`.
`-ts`, `-te` and `-n` default to `auto`.

### VDOS (vibrational density of states)

```bash
# 4 blocks, smoothing kernel width of 3 bins
samos-vdos traj.extxyz --compute-velocities -n 4 --smoothing 3

# Plot interactively
samos-vdos traj.extxyz --compute-velocities --plot

# Save to file
samos-vdos traj.extxyz --compute-velocities --savefig vdos.png
```

Command options: `-sm/--smoothing N`, `-a/--remove-angular-momentum`.

### RDF

```bash
# All pairs involving Li, radius 6 A
samos-rdf traj.extxyz --species Li --radius 6

# Explicit pairs, custom bin count
samos-rdf traj.extxyz --species-pairs Li-O O-O --bins 200

# LAMMPS dump
samos-rdf traj.lammpstrj --lammps-types Li Ge P S \
    --radius 6 --savefig rdf.png
```

```bash
# Force the exact-for-any-cell algorithm, as a check on the fast one
samos-rdf traj.extxyz --species-pairs Li-O --method skew
```

Command options: `-s/--stepsize N`, `-r/--radius A`, `-b/--bins N`,
`--species-pairs A-B ...`, `--no-int`,
`--method {auto,ortho,skew}`.  `--species` and
`--species-pairs` are mutually exclusive.

`--write` gives three columns per pair: `rdf_{A}_{B}`, the pair density `pairdens_{A}_{B}_A-3` and the running integral `int_{A}_{B}`.
The pair density is the number of atoms of B per cubic Angstrom at a distance r from an atom of A, and g(r) is it divided by the mean density of B in the cell.
A molecule or any other system read without a cell has no volume and so no mean density: there is then no `rdf_` column, a line says so, and the plot draws the pair density in its place.

`--method` chooses how pairs are found.  `auto` (the default) uses a
periodic k-d tree wherever the cell is orthorhombic, which is orders
of magnitude faster and lighter on memory for large systems, and falls
back to testing all 27 neighbour images otherwise.  `ortho` demands
the fast one and fails on a skewed cell; `skew` forces the slow one
even for an orthorhombic cell.  Both compute the distance to the
nearest periodic image, so they agree to rounding -- `skew` is there
as a check on `ortho`.

### ADF

The ADF needs a bond definition: a global cutoff, per-pair cutoffs, or
an explicit topology from a LAMMPS data file.

```bash
# Every pair within 3.2 A counts as a bond
samos-adf traj.extxyz --radius 3.2 --centers Si

# Per-bond cutoffs, explicit triplets (centre species in the middle)
samos-adf traj.extxyz --bonds Si-O:1.4:2.0 Al-O:1.6:2.2 \
    --species-triplets O-Si-O O-Al-O --write adf.csv

# Topology from a LAMMPS data file, detected once from the first frame
samos-adf traj.lammpstrj --lammps --bonds-file system.data --static-bonds
```

Command options: `-s/--stepsize N`, `-b/--bins N`, `-r/--radius A`,
`--bonds SPEC:RMIN:RMAX ...`, `--bonds-file FILE`, `--static-bonds`,
`--centers SYM ...`, `--species-triplets A-B-C ...`.  The three bond
sources are mutually exclusive and one is required; `--centers` and
`--species-triplets` are mutually exclusive.

Angles and bond cutoffs are measured in open space where the frames carry no cell or their `pbc` is off, so a molecule in a box of vacuum is not bonded across the padding and the cutoffs are not capped by the box.

### Ionic density

`samos-density` accumulates the positions of one species into a
gaussian-broadened probability density on a grid and writes it, with
the structure of the first frame, to a file.  The mobile species
itself is left out of the structure, so its density is not drawn on
top of its own atoms.

The extension of `-o` names the format:

| Extension | What is written | What reads it |
|-----------|-----------------|---------------|
| `.vtk` (default) | The grid, and the atoms beside it in `<name>-atoms.vtk` | ParaView, PyVista, VisIt |
| `.xsf` | The grid and the atoms in one file | VESTA, XCrySDen, OVITO |

A legacy VTK file holds one dataset, which is why the atoms go into a
second file; open both in ParaView and glyph the atoms by their
`atomic_number`.  A skewed cell is written as a structured grid with a
position per point, an orthogonal one as an origin and a spacing.
Either way the first layer of the grid is repeated at the far end, so
that a surface closes across the periodic boundary.

```bash
# Where the lithium goes, at the default 0.3 A broadening
samos-density traj.lammpstrj --lammps --species Li -o density.vtk

# A coarser grid and every 10th frame, for a long trajectory
samos-density traj.extxyz --species Li --grid-spacing 0.2 -s 10

# Draw the isosurface and the atoms into a png
samos-density traj.extxyz --species Li --savefig density.png
```

`--plot` opens the surface in a window and `--savefig FILE` writes it
to an image; both need `pyvista`, which `pip install ".[plot3d]"`
brings in.  The level is chosen by `--enclosed-fraction F`, the
fraction of the summed density the surface encloses (default 0.5), or
named outright with `--isovalue V`.

Command options: `-o/--outfile FILE`, `--sigma A`, `--n-sigma N`,
`--grid-spacing A`, `-s/--stepsize N`, `--plot`, `--savefig FILE`,
`--enclosed-fraction F`, `--isovalue V`.  One run writes one grid, so
`--species` takes a single symbol; with none it takes every atom.  The
grid costs memory as the cube of `--grid-spacing`.

### Converting a LAMMPS dump

`samos-convert` reads a dump once and writes it as a samos trajectory
or an extxyz file, so that a long dump is parsed once rather than at
the start of every analysis.

```bash
samos-convert traj.lammpstrj --lammps-input in.lmp -o traj.tar.gz
samos-convert traj.lammpstrj --elements Li10GeP2S12 --save-extxyz
```

It takes the reader's own options rather than the analysis ones;
`samos-convert --help` lists them.

---

## Python API

```python
from samos.trajectory import Trajectory
from samos.analysis.dynamics import DynamicsAnalyzer

traj = Trajectory.load_file('traj.extxyz')
traj.recenter()

d = DynamicsAnalyzer(trajectories=[traj])

# MSD -- fit window and block length both in ps
msd = d.get_msd(
    species_of_interest=['Li', 'O'],
    t_start_fit=2., t_end_fit=4., t_unit='ps',
    block_length=8., nr_of_blocks=None)

# VAF
vaf = d.get_vaf(
    species_of_interest=['Li'],
    t_start_fit=2., t_end_fit=4., t_end=5., t_unit='ps',
    nr_of_blocks=12)

# Power spectrum / VDOS
pws = d.get_power_spectrum(
    species_of_interest=['Li', 'O'],
    nr_of_blocks=4, smothening=3)
```

Time parameters (`t_start`, `t_end`, `t_start_fit`, `t_end_fit`,
`block_length`, `t_long_end`) all accept a plain numeric value; the
unit is set once per call via `t_unit` (`'fs'`, `'ps'`, or `'dt'`).
`stepsize_t` and `stepsize_tau` are always plain integer timestep counts.

`get_msd`, `get_vaf` and `get_power_spectrum` each take `precision=`, with the same three values and the same floor as the flag.
`read_lammps_dump` and `cli.load_trajectory` take it too, where it decides only what gets stored.
`AttributedArray.cast_float_arrays(dtype)` narrows or widens an existing trajectory in place, and `float_dtype` reports what one holds.

`read_lammps_dump` and `cli.load_trajectory` take `ignore_positions=`, and `Trajectory.has_positions` says whether a trajectory holds any.

### Frames that do not share their atoms

```python
from ase.io import read
from samos.structurelist import StructureList
from samos.analysis.rdf import RDF

structures = StructureList.from_atoms(read('structures.extxyz', index=':'))

rdf = RDF(structures=structures)
res = rdf.run(radius=4., species_pairs=[('Si', 'O')], nbins=100)
```

`RDF.run` takes each pair as a two-element tuple, not as the `Si-O`
string the `--species-pairs` flag accepts; `samos.cli.run_rdf` is what
splits those strings.

`StructureList` keeps every atom of every frame in one flat array plus
a table of frame offsets, so its frames may differ in atom count,
species and cell.  `Trajectory` is the special case where every frame
holds the same atoms in the same order, which is what lets it keep
rectangular `(nstep, nat, 3)` storage; it is a subclass, so it is
accepted anywhere a `StructureList` is.

`RDF` and `ADF` work one frame at a time and take either.
`DynamicsAnalyzer` needs a `Trajectory`, since it follows atom *i*
from frame to frame.

`ADF` takes a `StructureList` as long as its bonds are detected per
frame from `bonds=` cutoffs.  The three ways of giving it explicit
topology -- `set_bonds`, `load_bonds_lammps` and `static_bonds=True` --
are lists of global atom indices, so they raise `TypeError` unless
every frame holds the same atoms in the same order.  That is tested
with `StructureList.has_uniform_composition` rather than by class: a
structure list whose frames happen to agree carries the indices as well
as a `Trajectory` does, and is accepted.

---

## Backwards-incompatible changes

The following changes break existing call sites.

### Analyzers take `structures=`, not `trajectory=`

`RDF`, `ADF` and anything else built on `BaseAnalyzer` now name their
frames `structures`, because a `StructureList` is enough for a
per-frame analysis and a `Trajectory` is only one kind of one:

```python
# OLD -- TypeError: RDF got unexpected keyword argument(s): trajectory
RDF(trajectory=traj)
# NEW
RDF(structures=traj)
```

`set_trajectory` is now `set_structures` and the `.trajectory`
property is now `.structures`.  `DynamicsAnalyzer` is unaffected: it
still takes `trajectories=[...]`, since it genuinely needs
trajectories.

### `Trajectory.from_atoms` no longer reorders atoms

Given frames whose chemical symbol lists disagreed,
`Trajectory.from_atoms` used to sort each frame by atomic number and
try again.  That makes the symbol lists agree without making atom *i*
the same atom: two frames holding one motionless structure, listed as
`H O H` and `H H O`, came out with a displacement of 1 A invented
between them, and the guard then passed.

Such frames now raise `ValueError` pointing at
`StructureList.from_atoms`.  The LAMMPS reader, which the repair was
written for, never came through here anyway -- it sorts by atom id,
which carries the identity that atomic number cannot.

### `shortest_distance` is now measured within the RDF radius

`RDF.run` reports `shortest_distance` and `shortest_distance_<pair>`.
These used to be the shortest distance between any two atoms of the
pair, ignoring the requested `radius`, because the old code computed
every distance anyway.  The fast `ortho` algorithm only ever sees
pairs inside `radius`, so both algorithms now report the shortest
distance **within `radius`**, and `inf` when nothing is in range.

The two definitions differ only when a species pair has no neighbour
inside the whole RDF radius, in which case g(r) is zero everywhere and
the number was not describing anything useful.

### Time-parameter API (dynamics module)

Old code used per-parameter unit suffixes:

```python
# OLD -- no longer accepted; raises InputError
d.get_msd(t_start_fit_ps=2., t_end_fit_ps=4., block_length_dt=640)
d.get_vaf(t_end_fs=5000., nr_of_blocks=12)
```

New code passes a plain value and a single `t_unit` per call:

```python
# NEW
d.get_msd(t_start_fit=2., t_end_fit=4., t_unit='ps',
          block_length=8., nr_of_blocks=None)
d.get_vaf(t_end=5., t_unit='ps', nr_of_blocks=12)
```

Passing an old-style suffix kwarg (e.g. `t_end_fit_ps`) now raises an
`InputError` with an explicit migration message.

### RDF normalisation

`RDF.run` now normalises each sampled frame by its own number density
and averages the result, so `g(r)` is the mean of the per-frame `g(r)`.
It previously divided the summed histogram by whichever frame happened
to be sampled last, which left the RDF of a variable-cell (NPT)
trajectory dependent on the frame order.  Fixed-cell results are
unchanged by this.

The ideal-gas reference now excludes the centre atom, so a species
paired with itself is normalised by `N-1` instead of `N`.  Like-pair
RDFs therefore rise by a factor `N/(N-1)` -- 1 % for 100 atoms of a
species, 11 % for 10 -- and now tend to 1 at large `r` rather than to
`(N-1)/N`.  Unlike-pair RDFs and all `int_*` running integrals are
unaffected.

### Removed: unreachable Fortran and the code that reached it

`samos/lib/rdf.f90` held two Fortran routines and neither was reachable
from working code.  `calculate_rdf` was called only by `RDF.run_fort`,
which raised `NotImplementedError` on its first line.
`calculate_angular_spec` was called only by `AngularSpectrum`, which
`ADF` supersedes; it also wrapped a fractional coordinate as `1 - f`
instead of `f - 1`, mirroring the displacement instead of translating
it, so an angle whose bond crossed the cell boundary came out wrong
even in a cubic cell (180 degrees reported as 45).

Removed with them: `samos.lib.rdf` as an importable module, and
`samos.plotting.plot_rdf.plot_angular_spec`, whose only producer was
`AngularSpectrum`.  Use `ADF` and `plot_adf` instead.

`mdutils.f90` also lost `recenter_positions` and
`recenter_velocities`.  `Trajectory.recenter()` replaced them some time
ago and nothing but a cross-check test still called them; that test
went too.  The remaining `recenter` tests assert the property directly
-- the centre of mass ends up at zero -- rather than agreeing with
another implementation.

`samos/lib/rdf.f90` is gone entirely, so at that point the Fortran
extension built from `gaussian_density.f90` and `mdutils.f90` only.
Both have since stopped being built too (see "get_gaussian_density
no longer needs a Fortran build" and "mdutils.f90 is disabled"
below) -- nothing is compiled any more.  **Rerun `pip install -e .`**
after pulling this.

### Minimum-image convention

`RDF`, bond detection and `ADF` now share one `MinimumImage` helper,
which Minkowski-reduces the cell once and then tests the 27 neighbour
images.  It is exact for any cell shape.

Two schemes were replaced.  `RDF.run` tested the eight corners of the
cell, which is exact for a reduced basis but not otherwise; describing
the same lattice with a sheared basis used to change the answer.  Bond
detection and `ADF` wrapped each fractional coordinate to (-0.5, 0.5]
independently, which picks one periodic image without comparing it to
the others and is exact only for a rectangular cell -- in an fcc
primitive cell it got roughly one pair in seven wrong.

RDF and ADF results are unchanged for rectangular cells.  ADF angles
and bond counts change for non-orthogonal cells, and RDF results change
for a non-reduced basis; in both cases the new numbers are the correct
ones.  Cost is 1.1-1.2x the previous runtime.

`BondAnalyzer._pbc_wrap` is gone; use `MinimumImage(cell).vectors(diff)`
or `.distances(diff)`.

### Radius guard

`RDF.run` and bond detection now warn once per run when the radius or
the largest bond cutoff exceeds `MinimumImage.max_radius`, half the
shortest lattice vector.  Past that an atom has more than one periodic
image in range while minimum-image counting keeps only the nearest, so
the histogram is biased low.  It is a warning, not an error: the
results are biased rather than meaningless.

### Constructor keywords are explicit and order-independent

`Trajectory`, `DynamicsAnalyzer`, `RDF`, `ADF` and the other analyzers
took `**kwargs` and called `set_<keyword>` for each entry in the order
the keywords were typed.  That made correctness depend on argument
order, because two of the setters depend on earlier ones:

    Trajectory(atoms=a, positions=p)      # worked
    Trajectory(positions=p, atoms=a)      # ValueError: Types have
                                          # not been set
    Trajectory(atoms=a, cells=c, positions=p)   # TypeError from
                                                # inside np.tile

Each constructor now names its keywords explicitly, so they are
tab-completable and appear in the API documentation, and applies them
in dependency order regardless of how they were passed.  All three
lines above now work.

Two consequences for callers:

* An unrecognised keyword raises `TypeError: Trajectory got unexpected
  keyword argument(s): postions` instead of `AttributeError:
  'Trajectory' object has no attribute 'set_postions'`.
* The keywords are keyword-only.  No call site in samos passed them
  positionally, since that was never possible.

Two error messages were improved at the same time.  `Trajectory.nat`
now says which methods supply the atom count rather than `Types have
not been set`, and `set_cells` explains that a bare 3x3 cell needs a
step count to be broadcast over, instead of failing inside `np.tile`.

### `atom_indices` is ignored when `do_com` is set

`get_msd(do_com=True, atom_indices=[...])` used to intersect
*atom_indices* with the single pseudo-atom that `do_com` produces.
That silently emptied the selection whenever *atom_indices* did not
contain index 1, and the Fortran kernel was then handed zero atoms and
returned uninitialised memory.  *atom_indices* selects individual
atoms, and `do_com` leaves none, so it is now skipped in that case.

### `atom_indices` counts from zero

`get_msd(atom_indices=[...])` used to be matched against the
Fortran-indexed selection, so it was 1-based while
`get_indices_of_species` and the rest of the API are 0-based: with four
Li atoms, `atom_indices=[0]` selected nothing and returned `nan`, `[1]`
returned atom 0 and `[4]` returned atom 3.  The indices are now
0-based, and a selection that leaves a species with no atom raises
instead of returning `nan`.

### Stress units

The internal stress unit is now `eV/A^3` (1 eV/A^3 = 160.2177 GPa), and
`UNIT_SYSTEMS` carries a real `s_conv` for every unit system.  It was
1.0 everywhere before, so stress read with `read_lammps_dump(...,
units=...)` came through in the file's own unit (bar for `metal`, atm
for `real`, Pa for `si` and `electron`) despite the documentation
saying otherwise.  Stress values now change by the corresponding
factor; nothing else does.

### CLI structure

The single `samos TRAJECTORY [global options] COMMAND [command options]`
script has been replaced by one command per analysis.  Options no longer
have to be split across the command name:

```bash
# OLD
samos traj.extxyz --species Li -n 6 msd --t-start-fit 2 --t-end-fit 4

# NEW (samos msd ... is equivalent)
samos-msd traj.extxyz --species Li -n 6 --t-start-fit 2 --t-end-fit 4
```

Two short flags changed meaning, because they used to denote different
things on either side of the command name:

| Old | New |
|---|---|
| `msd -n N` (OpenMP threads) | `-n` is always `--nblocks` |
| `msd -b BACKEND` | `-b` is always `--bins` |
| `vaf -i METHOD` | `--integration METHOD` |

`msd`'s `-n`/`-b` used to mean OpenMP threads and compute backend.
Both moved to `-j/--num-threads` and `--backend` at the time, and both
have since been removed entirely along with the C++ backend they
controlled -- see "The C++ backend is disabled" below.

`-n/--nblocks` is no longer accepted by `samos-rdf` and `samos-adf`,
which never used it.

`--timestep`, `--recenter` and `--compute-velocities` are no longer
accepted by `samos-adf` either.  The ADF reads one frame at a time and
used none of the three: a timestep does not enter a distribution of
angles, and both of the others presume a correspondence between frames
that `samos-adf` no longer requires.  Drop them from the command line;
nothing about the result changes.

The `run_msd`, `run_vaf`, `run_vdos`, `run_rdf` and `run_adf` functions
that back these commands now live in the importable `samos.cli` module,
together with `load_trajectory`.

### CLI time flags

Old per-parameter flags have been replaced:

| Removed flag | Replacement |
|---|---|
| `--t-start-fit-ps` | `--t-start-fit` (with `--t-unit ps`) |
| `--t-end-fit-ps` | `--t-end-fit` (with `--t-unit ps`) |
| `--t-end-ps` (VAF) | `--t-end` (with `--t-unit ps`) |

The `--t-unit` flag is per command and defaults to `ps`.

### `_get_running_params` return value

Previously returned a 14-element positional tuple.  Now returns a
`RunningParams` namedtuple; callers must access fields by name
(e.g. `rp.t_start_fit_dt` instead of `rp[5]`).

### The ionic density is written as a VTK grid

`samos-density` defaults to `-o density.vtk` and `get_gaussian_density`
to `outputfile='density.vtk'`, where both wrote an xsf file before.
The extension now picks the format out of `GRID_WRITERS`, and one it
does not know raises `InputError`; `.xsf` was previously appended to
whatever name was given.  A `.vtk` grid is written with the atoms
beside it in a second file, since the format holds one dataset.

`get_gaussian_density` returns a `DensityResult` -- the grid, the
cell, the structure written beside it and the files written -- where
it returned nothing before.  `samos.plotting.plot_density` takes that
result and draws it.

### `get_gaussian_density` no longer needs a Fortran build

`get_gaussian_density` now bins the density onto the grid in pure
numpy and hands the array to `write_xsf` directly, instead of writing
the header in Python and having Fortran open the same file again in
append mode to finish it. Nothing builds
`samos/lib/gaussian_density.f90` -- the file is kept in the repo for
reference, but it is dead code: nothing imports it any more.

The Fortran carried two bugs, both fixed rather than ported over:

* It folded an atom into the cell with `inv(cell.T)` but converted
  back with `cell` instead of `cell.T`.  That round trip only returns
  to where it started for a symmetric cell, so density written for a
  skewed cell was placed at the wrong position relative to the atoms
  in the same file.
* Every grid candidate's weight was computed one grid step further
  along each axis than the storage cell it was written to -- for any
  cell shape, not just skewed ones. Invisible only because the
  gaussian is usually broader than one grid spacing, so the shift
  didn't stand out.

`get_gaussian_density`'s own arguments were unchanged by that work;
its output format has since moved to VTK (see above).
The output `.xsf` file now uses the same `%.4E` grid formatting as
every other writer in `samos.io.xsf`, rather than the Fortran's
`%20.10f`, and the density itself is shifted by one grid cell (and,
for skewed cells, correctly placed at all) relative to files written
by the old code.

### The C++ backend is disabled

`samos/lib/mdutils_cpp_omp.cpp` re-implemented 4 of the 6 Fortran
routines with OpenMP, but never `get_com_velocities` or
`calculate_vaf_specific_atoms` -- so `backend='cpp'` silently fell
back to the (slower) Fortran path for VAF, with no warning that the
faster backend a caller asked for was not actually used. It had also
drifted from the Fortran it duplicated: a comment claimed a different
averaging method that, on inspection, the Fortran used too.

`get_msd`'s `backend` and `num_threads` keywords are gone, along with
`samos-msd`'s `--backend` and `-j/--num-threads` flags -- the Fortran
kernel is the only one now, so there is nothing left to pick between.
Nothing builds this file, so `pybind11` is no longer a
build dependency and the `-fopenmp` compiler flag (the one that broke
the macOS build, see "Removed: unreachable Fortran..." above) is gone
from the build entirely. The source is kept in the repo for reference
-- it compiles to nothing and nothing imports it.

### `mdutils.f90` is disabled

`get_msd` and `get_vaf` loop over every pair of time origins, which
costs O(N^2) in trajectory length; the same quantities come from a
Fast Correlation Algorithm (an FFT-based identity) in O(N log N).
`samos/analysis/_fft_dynamics.py` replaces all six Fortran routines
with that, measured 20-200x faster end to end (the gap grows with
trajectory length, since one side is quadratic and the other is not).
Nothing builds `mdutils.f90` -- **no compiler is needed to install
samos any more** -- and it was the last file that needed one, so
`meson`/`ninja` have dropped out of the build dependencies and
`setup.py` itself is gone: `pyproject.toml` is the whole build.
The source is kept in the repo for reference.

Two behavioural differences, both deliberate fixes rather than
carried-over bugs:

* **`get_msd`'s time axis was off by one.** `calculate_msd_specific_
  atoms`, `..._decompose_d` and `..._max_stats` all looped their lag
  index from 1, so lag 0 was never computed and every value in the
  returned array was actually the MSD one `stepsize_t` later than the
  time `t_list_fs` labelled it with -- silently biasing every fitted
  diffusion coefficient, not just plot axes. Confirmed with a
  constant-velocity trajectory, whose MSD at any lag is exactly
  predictable: `msd_array[i]` matched `t_list_fs[i] + one step`, not
  `t_list_fs[i]`. `calculate_vaf_specific_atoms` never had this bug
  (its loop already started at 0). Index 0 is now genuinely lag 0
  (trivially zero) for MSD too.
* **`stepsize_tau` no longer does anything.** It used to subsample
  time origins so the O(N^2) loop had less work to do, at the cost of
  noisier statistics. An O(N log N) correlation costs the same
  whether it uses one origin in twenty or all of them, so subsampling
  no longer buys anything; every origin is now always used, and
  passing `stepsize_tau` as anything but 1 raises a `UserWarning` and
  is otherwise ignored.

Both change existing results by a small, real amount -- better
statistics from using every origin, and the axis fix -- not
regressions. `tests/ref/vaf_H2O-64-300K.json` and `tests/ref/
msd_iso_dec_H2O-64-300K.json` were regenerated accordingly; see
`tests/test_dynamics.py`, `TestDynamics`'s docstring, for the size of
the shift and how it was confirmed to be exactly this and nothing
else (the new engine was checked against `samos.lib.mdutils` directly
-- still buildable by hand even though nothing in samos does so any
more -- at `stepsize_tau=1` on this same trajectory, agreeing to
roundoff).
