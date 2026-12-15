# Ashen

A wrapper around [JOREK](https://www.jorek.eu/) for preparing, running and
analysing shots. Extracted from `castor3d/util/`, where the JOREK tooling had
accumulated inside an older CASTOR3D-only project.

Two rules keep this package portable, and both are load-bearing:

1. **No module contains an absolute machine path.** They all come from
   `site.toml` (see below).
2. **No library module touches `sys.path`.** Only the shims in `bin/` do, and
   they derive it from their own location.

The previous arrangement violated both -- `sys.path.append("/tokp/work/geosu/castor3d/")`
was copied into six files, two of them libraries -- which is what made the code
unusable anywhere but one directory on one cluster.

## Getting it importable

In preference order. None of these involves an absolute path.

**1. Just run it (no setup).** The shims put `src/` on `sys.path` relative to
themselves, so a bare clone works:

```bash
git clone <url> ~/ashen
python ~/ashen/bin/run_jorek --show-config
```

**2. For notebooks and interactive use.** One line in `~/.bashrc`:

```bash
export PYTHONPATH=$HOME/ashen/src:$PYTHONPATH
```

**3. If `pip` is available** (usually is, into user site-packages -- not required):

```bash
pip install --user -e ~/ashen
```

Requires Python **3.11+** (stdlib `tomllib`). The HPC runs 3.13; keep syntax
within 3.11 so the package imports in both places.

## Configuring a campaign

Copy `site.example.toml` to your campaign root as `site.toml`:

```
Columbia/NL_kinks/site.toml
```

Running from any folder underneath finds it by walking up. **Relative entries
resolve against the config file's directory**, never the current directory:

```toml
[paths]
exe        = "./exe"
template   = "./template"
jorek_re   = "../jorek_RE"
```

So the campaign describes itself. Rename `NL_kinks`, move the whole tree, or
clone it to another machine, and nothing needs editing -- the property the old
code lacked, where the campaign name was baked into `run_jorek.py` *and* into
every `shotfile.py`.

Check what was picked up:

```bash
python ~/ashen/bin/run_jorek --show-config
```

It prints where `site.toml` was found, what each key resolved to, and flags
targets that do not exist on this machine.

Resolution order: `$ASHEN_SITE` → nearest `site.toml` walking up from the
current directory → `~/.config/ashen/site.toml`.

`site.toml` is gitignored; only `site.example.toml` is tracked.

## Profiles and boundary without CASTOR3D

A shotfile can give the current profile and the boundary as files in the run
folder, with no `castor_params`:

```python
ffprime_method = "current"
current_file   = "j_prof.dat"   # two columns: x, j [A/m^2]
current_coord  = "psi_n"        # or "rho": x is r/a
current_R0     = 1.37           # m; optional with a plasma boundary

T_method = "const"
T_const  = 100.0                # Te + Ti, eV

bnd_method         = "file"
bnd_file           = "bnd.dat"  # two columns: R, Z [m]
bnd_file_is_plasma = True
```

`qa` and `g` are still required with a boundary file in the run folder: they
name the STARWALL response. On a campaign boundary (below) they are not.

**The current.** `j` is the toroidal current density at `R = current_R0` on
each flux surface, positive in the direction the CASTOR3D-sourced runs carry
theirs. `x` runs from 0 (axis) to 1 (plasma edge). `run_jorek` writes

    FFprime = -mu_0 * current_R0 * j

to `ffprime_prof.dat`. That is JOREK's `FFprime`: SI units, and minus the
textbook F dF/dpsi, since JOREK solves `Delta* psi = FFprime - R^2 dp/dpsi`
and `j_phi = -Delta* psi / (R mu_0)`.

- On a flux surface `j_phi` goes as `1/R`, so it equals `j` only at
  `R = current_R0`.
- The pressure-gradient part of the current is left out. With `T_method =
  "const"` and a flat density there is none and the conversion is exact.
  Otherwise the error is of order beta.
- With `freeboundary = True` JOREK scales a profile read from a file so the
  total current matches the fixed-boundary equilibrium it solved first. The
  profile's size is therefore set by that first solve.
- `current_coord = "rho"` maps r/a to psi_N as a circular cylinder would.
  Shaping and toroidicity move the surfaces, so give `psi_n` when you have it.

**The temperature.** Besides `T_method = "const"`, a profile from a file:

```python
T_method = "file"
T_file   = "T.dat"      # two columns: psi_N of the plasma (0 to 1), Te + Ti [eV]
```

- It is converted to JOREK's units (`T * e * mu_0 * n_0`, `n_0` from
  `rho_const`) and written to `T_prof.dat`. T must be positive everywhere.
- With `extend_bnd`, the edge value is held through the vacuum region.
- A T that varies makes a pressure gradient, which carries current that the
  current-to-FF' conversion leaves out (above). At the low beta of these
  runs that is small, but the equilibrium's current is then not exactly the
  profile asked for.

Or a profile from four numbers, when all that is wanted is a plausible
shape:

```python
T_method = "parametric"
T_core   = 20.0     # Te + Ti on the axis [eV]
T_edge   = 2.0      # at the plasma edge, and in the vacuum beyond [eV]
T_alpha  = 1.0      # optional: larger = flatter core
T_beta   = 2.0      # optional: how it meets the edge; >= 2 arrives with no gradient
```

    T(psi_N) = T_edge + (T_core - T_edge) * (1 - psi_N**T_alpha)**T_beta

- psi_N is the plasma's own: 0 on the axis, 1 at the plasma edge.
- The defaults are the parabola `(1 - psi_N)**2`. `T_alpha = 4` or more
  keeps the core flat and puts the fall near the edge.
- With `rho_method = "const"` the pressure has the same shape:
  `p = n (Te + Ti)`.
- `T_core = T_edge` is `T_method = "const"`.
- The case viewer's "Temperature profile" section sets these four numbers
  with the profile and its pressure drawn as you go, over the folder's
  present `T_prof.dat`, and saves them to the shotfile.

**Extension.** With `extend_bnd` the plasma edge sits at `1/extend_ratio` of
the domain's psi_N (written to `real_psi_edge.dat`), and `FFprime` is 0
beyond it. A `j` that is not 0 at `x = 1` drops to 0 within one grid interval
there, and `run_jorek` warns.

**The boundary.** `bnd_file_is_plasma = True` treats the file as the plasma
boundary: with `extend_bnd` it is scaled by `extend_ratio`, as a CASTOR3D
boundary is, and the file's own points go to `original_bnd.dat`. It is
resampled to 50 points. `False` (the default, as before) writes the file's
points as the domain boundary unchanged. `psi_bnd` (default 0) is the psi
written on the boundary when no CASTOR3D psi supplies it.

`current_R0` may be left out when the boundary is the plasma's (CASTOR3D, or
`bnd_file_is_plasma = True`): it is then the centre of that boundary.

The conversions are in `ashen.current_profile`: `ffprime_from_current`,
`current_from_ffprime`, `psi_n_from_rho`, `temperature_to_jorek`.

### One boundary for a campaign

Keep the plasma boundary in the template and name it in the shotfile:

```
NL_kinks/template/symlink/boundary/boundary1.dat      # two columns: R, Z [m]
```

```python
bnd_method = "template"
bnd_file   = "boundary1.dat"
```

- `run_jorek` symlinks it into the run folder under the same name, so
  every run on `boundary1.dat` uses the one file. It is the plasma
  boundary: with `extend_bnd` it is scaled by `extend_ratio`, and
  resampled to 50 points, as a CASTOR3D boundary is.
- **The STARWALL response is named after it**, with a suffix for the
  extension:

      template/symlink/starwall/starwall-response_boundary1_ext1.2.dat
      template/symlink/starwall/starwall-response_boundary1_noext.dat

  `ext1.2` is `extend_ratio`. The response depends on the domain boundary
  and the wall, not on the plasma, so one `--run_sw` serves every q0, l_i,
  q_edge and resistivity run on that boundary. A different `extend_ratio`
  is a different domain and gets its own file.
- `qa` and `g` are not needed in the shotfile. The batch job is named
  `<boundary>_<eta>`.
- **`n_pol` is in the name** unless it is 60 (every response made before
  2026-12-10): `starwall-response_boundary1_ext1.2_npol90.dat`. A run with
  `"n_pol": 90` in `namelist_options` looks for that file, and preparing
  refuses a response whose header has another number of boundary elements.
  To make one, prepare a folder with that `n_pol` and run `--run_sw`; with
  `starwall_jobscript = "1node_starwall_2h"` (or `_23h`) STARWALL is
  submitted as a batch job, and `run_jorek shotfile.py --archive_sw`
  archives it after the job ends. That checks that `log_sw` finished and
  N_bnd = n_pol, never replaces an archived response, and links it back.
- **The toroidal harmonics are in the name** unless they are n = 1, 2 (the
  template `input_starwall`, and every response made before 2026-12-15):
  `starwall-response_boundary1_ext1.2_n1-5.dat`, or `..._npol80_n1-5.dat`
  with n_pol. Set them in the shotfile as
  `starwall_options = {"n_harm": 5, "n_tor": [1, 2, 3, 4, 5]}`, both in the
  folder that makes the response and in every run that uses it: JOREK
  couples to the wall only the n the response holds, and leaves any other
  n with the fixed boundary at the grid edge, which acts like an ideal wall.
  `n_tor` must be distinct n >= 1 in increasing order, and `n_harm` must
  equal its length (STARWALL reads only the first `n_harm` entries).
  A non-contiguous set is written `_n1_3_5`. The batch job name carries the
  same suffix.
- The name does not record the wall. After changing `input_starwall`,
  `R_geo` or `Z_geo`, or the contents of the boundary file, move the old
  response aside and run `--run_sw` again: JOREK checks only the number of
  boundary elements when it reads a response, so an out-of-date one is
  used without complaint.
- An existing run's `original_bnd.dat` is a ready-made boundary file for
  that case (the CASTOR3D boundary, unrounded).

### The current from q0, l_i and q_edge

```python
ffprime_method = "q_li"
current_q0     = 1.05
current_li     = 1.2
current_qa = 3.3
```

`current_qa` is q at the plasma edge, the q_edge of the model below. (It was
called `current_q_edge` at first; a shotfile with the old name is refused
with a message naming the new one.)

`run_jorek` builds the profile, writes it to `j_prof.dat` (psi_N, j in A/m^2,
headed by how it was made) and converts it to `ffprime_prof.dat` as above.
`j_prof.dat` is rewritten on every run; to edit a profile by hand, copy it
and switch to `ffprime_method = "current"`.

- **Shape.** `j = j0 (1 - rho^alpha)^nu` on a circular cylinder. `alpha` and
  `nu` are solved so that the cylinder's l_i and q0/q_edge are the ones asked
  for. `alpha = 2` is the Wesson profile.
- **Size.** `j0 = B0 (1 + kappa^2) / (mu_0 R0 kappa q0)`, q0 on the axis of an
  ellipse. `R0`, `a` and `kappa` come from the plasma boundary's extents,
  `B0 = F0 / R0`, and `F0` from `namelist_options` or the template's `in_eq`.
- **It needs the plasma boundary**: `bnd_method = "castor"`, or `"file"` with
  `bnd_file_is_plasma = True`.
- **Not every combination exists.** At a given l_i and q_edge the family
  reaches a window of q0 (for l_i = 1.2, q_edge = 3: 0.76 to 1.48).
  Outside it `run_jorek` stops and states the window. The window belongs
  to this family (`alpha` from 1 to 30), not to physics.
- **JOREK will not hit the targets exactly.** The model has no
  triangularity, Shafranov shift or toroidicity. To see what the
  equilibrium has, `ashen.diagnostics.equilibrium.achieved_q_li(paths, step,
  f0=...)` gives q0, q at the plasma edge and l_i from the step's q-profile
  and zeroD caches, defined as the model defines them. JOREK's own `li3`
  and `q95` cover the whole domain, vacuum region included: in
  `qa3.3_g3.2/eta1e-3_adv0.1` the plasma has l_i = 1.39 and edge q = 3.23,
  against `li3` = 1.64 and `q95` = 4.46.

`ashen.shotfile.set_shotfile_values(path, {"current_q0": 1.1})` rewrites such
lines in a shotfile. It only replaces plain values and refuses a computed
one (`rho_const = n0`).

## Several runs from one scan file

A scan file creates a set of run folders that share a base shotfile and
differ in a few shotfile fields, e.g. the same q0, l_i and q_edge at several
resistivities. It lives in the campaign (anywhere under the folder that holds
`site.toml`):

```toml
# NL_kinks/scans/qa2.1_eta.toml
base   = "base_shotfile.py"        # an ordinary shotfile: everything the runs share
folder = "qa2.1_li1.0_q01.0"       # parent folder of the runs
name   = "eta{eta}"                # run folder name, built from the varied values
# copy = ["some_file.dat"]         # files to put in each run folder (optional;
#                                  # a campaign boundary needs none)

[vary]
eta = [1e-3, 1e-4, 1e-5]
```

```bash
run_jorek --scan scans/qa2.1_eta.toml                 # list what it would create
run_jorek --scan scans/qa2.1_eta.toml --apply         # create and prepare the folders
run_jorek --scan scans/qa2.1_eta.toml --apply --run   # ... and submit each main run
```

That makes `qa2.1_li1.0_q01.0/eta1e-3`, `.../eta1e-4`, `.../eta1e-5`. Each gets
the base shotfile with only the varied lines rewritten, so every run folder
holds its own complete `shotfile.py`, and `run_jorek`, the viewer notebook and
`analyse` work in it as in any other.

- **The campaign is the scan file's.** `base`, `folder`, `copy` and
  `cases.toml` are relative to the folder holding `site.toml`, found by
  walking up from the scan file. The command works from any directory.
- **Several keys in `[vary]`** give every combination. For hand-picked ones
  use `[[runs]]` tables instead, one per run, each listing its values.
- **Names** come from the values and are never read back. A value is
  written as you would: `1e-3`, `2.5e-4`, `2.1`. A format spec overrides
  that (`{eta:.0e}`). Every varied key must be in `name`, or runs collide.
- **Only shotfile fields can be varied**, and only lines the base shotfile
  sets to a plain value: a computed one (`rho_const = n0`) is refused.
- **Without `--apply` nothing is written.**
- **Applying acts only on runs it creates.** A run folder already there
  with the same shotfile is not touched, prepared or launched again, so a
  scan can be extended (add `1e-6` to the list) and re-applied while the
  earlier runs are going. One whose `shotfile.py` differs is left alone
  unless `--force`.
- **Stage flags** (`--run`, `--run_i`, `--run_eq`, `--run_sw`, `--run_r`)
  apply to each run created. A run that cannot be prepared is reported and
  the others go on; the exit status is then non-zero.

**`cases.toml`.** Applying a scan also appends to the campaign's
`cases.toml` (creating it if needed), unless the scan has `cases = false`:

```toml
[cases."qa2.1_li1.0_q01.0/eta1e-3"]
note  = "qa2.1_eta.toml: eta = 1e-3"
steps = { first_last = true }

[comparisons.qa2.1_eta]
note  = "from qa2.1_eta.toml"
cases = ["qa2.1_li1.0_q01.0/eta1e-3", "qa2.1_li1.0_q01.0/eta1e-4", "qa2.1_li1.0_q01.0/eta1e-5"]
x_values = [0.001, 0.0001, 1e-05]
x_label  = "eta"
```

- `steps = { first_last = true }` is the run's first and last restart,
  read from the folder each time `cases.toml` is loaded. Change it per
  case as you like.
- The comparison is named after the scan file (`comparison = "..."`
  overrides). It gets `x_values` when exactly one numeric key is varied.
- It only appends. A case already there is not repeated. A comparison
  already there is not edited: when a scan has grown, the lines it should
  now have are printed for you to paste.

## Runaway and thermal current (`re_current`)

For a run with the RE fluid (`with_refluid = True`): how much of the
toroidal current the runaways carry and how much the thermal plasma.

```bash
python ~/ashen/bin/analyse --case "qa3.3_g3.2/eta1e-3_adv0.1" --diag re_current
python ~/ashen/bin/plot    --case "qa3.3_g3.2/eta1e-3_adv0.1" --diag re_current
```

or the **Run analyse --diag re_current** button in the case viewer.
`plot` writes `profiles/re_current.png` in the run folder and prints the
last step's three totals.
In the case viewer, the **total**, **runaway** and **thermal** checkboxes
next to the step slider choose which of the three curves both panels draw.

- **Left panel: totals against time.** `Ip_tot` and the runaway current
  from the zeroD files, and their difference.
  The case viewer's **whole domain** / **inside plasma** toggle chooses the
  region. "Whole domain" is JOREK's `Ip_tot` / `Ipre_tot`, over the entire
  grid including an extended boundary's vacuum region. "Inside plasma" keeps
  only the current inside the real plasma edge (psi_N ≤ `real_psi_edge`).
  zeroD's own `Ip_in` / `Ipre_in` cannot do this: JOREK counts "in" as
  psi_N ≤ 1 against `psi_bnd`, which with an extended boundary is the grid
  edge, so "in" is nearly everything.

  Each JOREK total is instead multiplied by the share of its own integrand
  that lies inside the edge. The share is integrated over that step's
  restart (n = 0 parts; triangles the edge cuts count their area inside).
  The amount still comes from JOREK, and the restart only splits it. The
  restart integral matches JOREK's whole-domain totals to 0.2–0.5 %, and
  that error largely cancels in the share. A step without its restart is
  left blank. `re_current_figure(..., region="plasma")` in a notebook.
- **Right panel: per radial position.** Total, runaway and thermal
  toroidal current density against psi_N along the outer midplane
  (JOREK-grid psi_N; the dashed line is the plasma edge of an extended
  boundary).
- **Thermal = total - runaway.** This is the model's own split: JOREK's
  resistivity acts on `zj - zj_RE`.
- **It is a cut, not a flux-surface average**, and it does not give the
  current enclosed by a surface.
- **`profiles/re_current_ratio.png`: thermal / runaway against time and
  psi_N**, as a colour map (two steps or more). Red is more runaway
  current, green more thermal, yellow equal; the scale is logarithmic and
  saturates at a factor 100 either way. Hatching marks where the thermal
  current runs against the runaway current. Grey is where there is no
  current to take a ratio of (beyond the plasma of an extended boundary),
  or where a step's profile does not reach.
  Underneath, on the same time axis: `l_i(3)` from JOREK's zeroD (whole
  domain, vacuum included with an extended boundary) and, for steps with
  a q-profile cache, the l_i of the plasma only (cylinder definition).
  `analyse --diag re_current` gathers that q-profile for its steps itself.
- **Against R as well as psi_N.** The profiles are gathered against psi_N
  by default. `re_current_coords` on the case chooses the radial
  coordinate(s), `"Psi_N"` and/or `"R"` (major radius, m):

  ```toml
  [cases."qa3.3_g3.2/eta1e-3_adv0.1"]
  re_current_coords = ["Psi_N", "R"]
  ```

  `analyse --diag re_current` then gathers both, and `plot` draws both:
  the R figures are `re_current_R.png` and `re_current_ratio_R.png`, with
  no plasma-edge line (that is a psi_N). In the case viewer, **ψ_N** / **R**
  switches the section between them; a coordinate not gathered yet says
  how to get it.
- **Steps** are the case's `steps`, or its own:

  ```toml
  [cases."qa3.3_g3.2/eta1e-3_adv0.1".re_current]
  steps = { first_last = true }
  ```

- **Needs** a `jorek2_postproc` built with the RE fluid (for
  `recurrdens`) and `vpar_re_sign` in the run's `in_main` (for the sign of
  the runaway total: JOREK's `Ipre_tot` has the opposite sign convention
  to `Ip_tot`).

## Restarting a run

```bash
python ~/ashen/bin/run_jorek shotfile.py --run_r                 # prepare the folder again, then restart
python ~/ashen/bin/run_jorek shotfile.py --run_r --keep-inputs   # restart with the folder as it is
```

`--run` and `--run_r` queue with the shotfile's `jobscript`. `-job NAME`
uses another file from site.toml's jobscripts folder for that one launch,
without changing the shotfile:

```bash
python ~/ashen/bin/run_jorek shotfile.py --run_r -job 2h
```

`--run_r` prepares the folder from the shotfile like every other stage and
then submits `in_main_r`. For a run prepared by the ashen you have now,
that rewrites the same files.

`--keep-inputs` is for a run prepared by an older ashen, whose inputs a
fresh preparation would change (the density normalisation, the boundary
points). It sets only `tstep_n`, `nstep_n` and `nout` in `in_main_r` from
the shotfile and submits. Profiles, the boundary, `in_eq`, `in_main` and
every other field of `in_main_r` are left as the run was started with; to
change one of those for the restart, edit `in_main_r` by hand. Add
`--dry-run` to see what it would do.

Plain `--run_r` refuses, writing nothing, when the folder's `in_main_r` has
a `central_density` other than the one it would write, and says which of
the two commands to use. It refuses the same way when the folder's
`rho_prof.dat` is in the other density format (below) from the one it
would write.

### The old density normalisation: `--legacy-density`

Before 2026-10-07, `run_jorek` wrote `rho_const / 1e20` into
`rho_prof.dat` as well as `central_density`. The density was normalised
twice: `rho_const = 1e18` ran at 1e16 m⁻³, with 1% of the CASTOR3D
pressure. `--legacy-density` prepares a folder that way again, to
reproduce or continue a run from then. Only `rho_prof.dat` changes;
`central_density`, `T_prof.dat` and everything else are as now.

```bash
python ~/ashen/bin/run_jorek shotfile.py --legacy-density --run
python ~/ashen/bin/run_jorek shotfile.py --legacy-density --run_r      # restart a legacy folder
python ~/ashen/bin/run_jorek --scan scan.toml --apply --legacy-density
```

It says so when used. A folder prepared with it must be restarted with
it (or with `--keep-inputs`): plain `--run_r` refuses rather than switch
the run to the current normalisation. `--legacy-density` does not go with
`--keep-inputs`, which writes no profiles.

## Choosing the time step

```bash
python ~/ashen/bin/run_jorek shotfile.py --suggest-tstep           # the plan, and why
python ~/ashen/bin/run_jorek shotfile.py --suggest-tstep --apply   # write it into the shotfile
```

Run it in the run folder, before `--run` or `--run_r`. It launches
nothing. It plans the job as a *sequence* of time steps, up to JOREK's 10
stages (`tstep_n` / `nstep_n`): large while the run is linear, small where
it turns nonlinear. With `--apply` it writes them into the shotfile,
keeping the job's length in time (`sum(tstep_n * nstep_n)`), with a
comment above saying what they were before.

To have it done every time, from the first preparation on:

```python
tstep_plan = True       # in shotfile.py
```

Then `run_jorek shotfile.py` (preparing), `--run`, `--run_i`, `--run_r`
and `--scan --apply` plan first and write the plan into the shotfile. A new
run is planned from similar runs; each restart is planned again from the
run's own record, which by then says the most. `--dry-run` prints the plan
and writes nothing. If no plan can be made, the shotfile's steps stay.

**What limits the step.** JOREK steps implicitly (Gears or
Crank-Nicolson), so a large step is not unstable in the CFL sense. A step
*fails* when GMRES does not converge within `gmres_max_iter` iterations
(`>>>>> NO CONVERGENCE AFTER 000200 ITERATIONS. ABORTING <<<<<`). The
preconditioner factorises each toroidal harmonic on its own, so GMRES has
to supply the coupling between harmonics. That coupling grows with the step
and with the size of the perturbation. The count (`Number of iterations:`
in the log, every step) therefore climbs as the run goes nonlinear, and
steeply as the step nears its limit. In `qa2.1_g1.8/eta1e-5_adv0.1` at
dt = 1 it went 2 (to t = 600), 9 (t = 900), 41, 103, then 200 at t = 986
and the job stopped. The restart at dt = 0.5 took 44 where dt = 1 had
taken 200.

**Which runs are compared.** Only jobs whose counts compare:

- *The same build class*: `-O0` builds (the "C0" runs) against optimised
  ones. In the nina-fork model600 build the n_RE right-hand side is 0 when
  optimised and correct at -O0, so the two solve different problems. The
  class comes from the `compile_flags` JOREK writes in each job's log, and,
  for the run being planned, from the same string inside the exe it will
  run. Never from the exe's name.
- *The same solver settings and grid*: `gmres_tol`, `gmres_4`, `gmres_m`,
  `iter_precon`, solver library, scheme, `n_tor`, `n_plane`, grid, and the
  preconditioner's mode families, as the folder's `in_main_r` (or `in_main`)
  with the shotfile's `namelist_options` over it. A raised `gmres_max_iter`
  only moves the target.
- *The mode families* are read from each job's log (JOREK lists them when it
  sets up the preconditioner). The default (`autodistribute_modes`) puts each
  toroidal mode number in a family of its own; one family holding every
  harmonic (`autodistribute_modes = False`, `n_mode_families = 1`,
  `modes_per_family(1)` and `mode_families_modes(1,1:...)`) lets the
  preconditioner carry the coupling between harmonics, so a nonlinear step
  takes a fraction of the iterations. The two are planned only from their
  own kind of job: a run that switches has little on record at first, and
  the plans improve as its jobs add to it.
- Of those, the three *nearest* in parameters: qa, g (or l_i), eta,
  density, and each job's own RE settings as its log reports them
  (`re_adv_fact`, `Dre_par`, `Dre_num`, `Dre_iso`, `tgnum_nre`,
  `vpar_re_sign`). A restart that changed `Dre_par` counts with its new
  value. A log copied into another folder counts once.

For a restart, the run's own steps from the restart time on come first; the
similar runs fill in where it has none.

**Lining runs up.** The hard steps come at the nonlinear onset: over the
campaign's runs, between about 1/gamma before and 4/gamma after it, with
onsets anywhere from t = 30 to over 3000. So a similar run's steps are
placed by phase: up to 3/gamma before its onset at their own time (the
start-up transients come at the same time in every run), after that at this
run's onset plus their time since theirs, stretched by gamma_theirs /
gamma_ours (between 0.5 and 20): a slower run spends longer in each phase.

This run's onset and gamma:

- measured, for a restart that is past its onset;
- for a restart still linear, gamma from its record and the onset from the
  energy it has reached, which grows as exp(2 gamma t) up to the onset;
- for a new run, the earliest onset of runs with the same equilibrium
  (same build first, then any build), and gamma their median (or, failing
  that, of the same equilibrium at another eta). Rates below 1e-3 are taken
  as failed fits.
- `tstep_onset = <t>` in the shotfile overrides it.

An estimated onset is moved 2/gamma earlier.

**The plan.** On a grid over the job, the allowed step is the smallest of:

- *Iterations*: for each placed step that took N iterations at dt, the
  step that would take `tstep_safety x gmres_max_iter` (default 0.7 x 200
  = 140), by N ~ dt^q. q is measured where two jobs stepped the same state
  with different steps (a crash and its restart), on the safe side of the
  range: the largest q when the step would grow, the smallest when it must
  shrink; with no pair, 1..3. A step that did not converge counts as at
  least the cap. Never more than 2 x the step taken there: a step that took
  1 iteration says nothing about one ten times larger.
- *Accuracy*: `tstep_accuracy / gamma` (default 0.1). At 0.1, Gears' error
  in a growth rate is under 1%.
- *NaN*: a job of this run that stopped on NaNs after the restart time
  halves its step (a heuristic: NaNs say nothing of how far over it was).

Where nothing is on record the nearer records' smaller value holds; after
the last record, the smallest since the onset (the output says from when).
The stages are then the at most 10 constant steps under that curve that
take the fewest steps, each rounded down to two figures. A stage never
takes more than twice the step before it, nor than twice the step the
restart ends on: variable-step Gears is only zero-stable for a ratio below
1 + sqrt(2). A larger rise goes through ramp stages of 10 steps per
doubling while the 10 stages allow, else the stage is held to twice.

Each stage line in the output says what sets it: the run, the job's log,
the time, step and count, or the accuracy cap.

Settings, as shotfile keys:

```python
tstep_plan = False      # True: plan before every preparation and launch
tstep_safety = 0.7      # at most this fraction of gmres_max_iter in any one step
tstep_accuracy = 0.1    # dt <= this / linear growth rate
tstep_onset = None      # when the run turns nonlinear, if known better than the record
```

The first plan after updating ashen reads every run's logs again (the
records now keep each job's build and RE settings): on toki's ~200 runs,
about ten minutes, once. `util --func tstep_harvest` does it beforehand for the
runs in cases.toml.

### Where the history is kept

Each launch (`--run`, `--run_i`, `--run_r`) first copies the folder's
`log`, which the job is about to overwrite, into `logs/`, gzipped (about
16 times smaller), named by the steps it ran and how it ended:

```
logs/log_s000001-s000986_gmresfail.gz
logs/log_s000961-s004052.gz
logs/log_s003401-s003589_mixed.gz
```

The endings are `gmresfail`, `nan`, `sigterm`, `walltime` (from SLURM's
`.err`) or none. `_mixed` means another job's output follows in the same
file: two jobs were launched in the folder at once, and the second's `tee`
truncated `log` while the first went on writing into it. Only the first
job's steps are read from such a file. If the log cannot be copied, nothing
is launched. `logs/index.json` keeps each archive's checksum, so the same
log is kept once.

The steps are also read into `tstep_history.json.gz` (a few kB), which
the time-step plan reads for other runs. It is rebuilt from `logs/` at any
time (`util --func tstep_harvest`).

Logs from before this, and SLURM's `<jobname>.<jobid>.out` copies of every
batch job, are filed with `util --func archive_logs` (see Housekeeping).

## Looking at a case from a notebook

Each run folder has a `case_viewer.ipynb` that shows that run: its current
profile, boundaries, equilibrium and diagnostics. Open it in VS Code (over
Remote SSH on the HPC, or locally) and run its cell. It needs `ipywidgets`,
`matplotlib` and `h5py` in the notebook's Python:

```bash
pip install --user ipywidgets ipykernel h5py
pip install --user ipympl      # optional: zoom and pan in the four view
```

**Where the notebook comes from.** `run_jorek shotfile.py` writes it into
the run folder if the folder has none, before it reads the shotfile. So it
is there even when `run_jorek` then refuses the shotfile (a q0 outside the
reachable window, a missing field): the viewer is how that gets fixed.
`--dry-run` writes nothing. `run_jorek` never overwrites one. To write or
replace it yourself:

```bash
python ~/ashen/bin/case_viewer                  # the current folder
python ~/ashen/bin/case_viewer qa2.1_g2.2/eta1e-3_adv0.1 qa3.3_g3.2/eta1e-3_adv0.1
python ~/ashen/bin/case_viewer --existing */*/  # every folder that already has one
```

It writes the notebook where there is none, and replaces one whose cells
are not the current ones (`replaced:`; saved figures and edits in it are
lost). A notebook that already has the current cells is left as it is, with
its saved figures (`current:`). `--existing` skips folders without a
notebook, so a wide glob does not put one in every directory.

**Updating the viewer.** The notebook is one cell: it drops any ashen
already imported, imports it again and calls `viewer.case_viewer`, which
draws every view. So after updating ashen (`git pull`), run the cell again:
no kernel restart, and nothing to do to the notebook file. A view added to
`case_viewer` (the `_SECTIONS` list in `viewer.py`) appears in every run
folder the same way. Notebooks written before 2026-10-08 call each view in
its own cell; they still work but do not show new views, so replace them
once with `bin/case_viewer`.

The notebook shows the folder it sits in. Its cell imports ashen; if the
kernel cannot (a VS Code kernel does not always see the shell's
`PYTHONPATH`), it falls back to the `src/` of the checkout that wrote it.
That path is the one machine path in the notebook: after moving ashen, run
`bin/case_viewer` from the new place. `notebooks/case_viewer.ipynb` in the
repository is the same notebook, kept for reference. The single views
(`viewer.profile_tuner(".")`, `viewer.four_view(".")`, ...) can still be
called on their own from any notebook.

Everything is drawn from files already in the folder. JOREK's tools run
only when you press one of the gather buttons:

- **Run analyse --diag four** and **Run analyse --diag profiles**, above
  those two views, run `analyse` for this run and then redraw. The run
  must have an entry in the campaign's `cases.toml` (the nearest one above
  the folder); if it has none, the button prints the lines to add. What is
  gathered (steps, variables, modes) is what that entry says.
- **Gather q-profile + zeroD for this step** (equilibrium view) and
  **Gather JOREK's q-profile** (tuner) make two short `jorek2_postproc`
  calls for one step. They need no `cases.toml` entry.

A gather runs inside the notebook and holds it until it finishes;
`analyse --diag four` over many steps takes as long as it does from the
shell. Its output appears under the button. For a long gather, use the
shell or a job as before and just re-run the cell afterwards.

| Cell | Shows | Reads |
|---|---|---|
| `viewer.profile_tuner(RUN, step=0)` | sliders for q0, l_i, q_edge; j, q and FF' of that profile; JOREK's q-profile and achieved q0, l_i, q_edge beside them | `shotfile.py`, the plasma boundary, `F0`; the step's q-profile and zeroD caches |
| `viewer.boundary_view(RUN)` | plasma boundary, domain boundary, JOREK's grid boundary, STARWALL's wall | `original_bnd.dat`, `in_bnd`, `boundary.txt`, `input_starwall` |
| `viewer.equilibrium_view(RUN)` | psi_N contours of a restart with the plasma edge marked, q, and j_phi on the nodes | `jorek<step>.h5`, the q-profile cache |
| `viewer.temperature_tuner(RUN)` | boxes for T_core and T_edge [eV] and sliders for T_alpha and T_beta of `T_method = "parametric"`; the profile and its pressure at `rho_const`, over the folder's `T_prof.dat` in grey. Buttons: Save to shotfile, Regenerate inputs, Reset to shotfile | `shotfile.py`, `T_prof.dat` |
| `viewer.energies_view(RUN)` | the magnetic energy of each toroidal harmonic against time, as `plot_live_data.sh -q magnetic_energies` shows it (`quantity="kinetic_energies"` for another). Reload button for a run still going; zoom and pan with `ipympl` | `macroscopic_vars.dat` |
| `viewer.four_view(RUN)` | for Psi (`variable="T"` for another): mode amplitudes against step and their radial structure at one step (linear unless "log radial structure" is ticked). The modes are chosen from the shotfile's qa (`current_qa` for a `"q_li"` profile, else `qa`): for n = 1 and 2, m up to one past the highest rational surface in the plasma, so qa = 2.8 gives 1/1 2/1 3/1 and 3/2 4/2 5/2 6/2. A checkbox per mode turns it off. **amplitude** switches the left panel between each mode's maximum over the radius and its value on its own q = m/n surface (needs the steps' q-profile caches, which `analyse --diag four` gathers; dots then mark the surfaces on the right). Controls update the figure in place. With `ipympl` installed (`pip install --user ipympl`, restart the kernel) the figure has a toolbar to zoom and pan; a zoomed range is kept across steps until **Reset view**. | the `four` caches, `shotfile.py` |
| `viewer.profiles_view(RUN)` | a cached radial profile at every gathered step | the `profiles` caches |

**Step and time together.** Every panel against time (magnetic energies,
the runaway current totals and ratio map) has the time step along its top
edge, and every panel against the step (the four view's amplitudes, and the
runaway panels when the zeroD caches give no times) has the time along its
top. The mapping is the run's own, from the `times` lines of
`macroscopic_vars.dat`, so a run whose `tstep` changed part way is labelled
correctly: the top axis is then unevenly spaced. Without that file the
panel keeps its one axis.

**The folder's own profile.** Whenever the run folder has an
`ffprime_prof.dat`, the tuner also draws that profile as a broad grey line
on all three panels, and gives its q0, l_i and qa: the current density, the
safety factor and FF' of what the run will actually use, whatever
`ffprime_method` made it. With `"castor"` that is the CASTOR3D profile, and
the sliders start on its values, so the model lies over it and can be tuned
against it. With `"q_li"` it shows whether the inputs match the sliders.

- The grey j and q are the cylinder picture of that FF'
  (`current_profile.profile_from_ffprime`): the same estimate the sliders'
  curves are, so the two compare like for like. JOREK's own q, in red when
  its caches exist, is the real one.
- How far the estimate is off, on `qa3.3_g3.2/eta1e-3_adv0.1` (a CASTOR3D
  run): the cylinder picture of its FF' gives q0 = 0.95, l_i = 1.26,
  qa = 2.97; JOREK's equilibrium from that same FF' has 0.93, 1.39, 3.23.
  So expect JOREK to land about 9% higher in qa and 10% higher in l_i than
  the sliders say, and close in q0.
- It needs the folder to have been prepared once (`ffprime_prof.dat` and a
  plasma boundary to take R0, a and kappa from).

**The tuner's buttons.**
- **Save to shotfile** writes `current_q0`, `current_li`, `current_qa`
  and `ffprime_method = "q_li"` into `shotfile.py`
  (`set_shotfile_values`). A q0 outside the reachable window is not saved.
- **Reset to shotfile** puts the three sliders back to the values saved in
  `shotfile.py`, read afresh. It writes nothing.
- **Regenerate inputs** prepares the run folder from the shotfile, exactly
  as `run_jorek shotfile.py` does, and submits nothing. It needs the
  campaign's `site.toml`. It rewrites `j_prof.dat`, `ffprime_prof.dat`, the
  T and rho profiles, the boundary and the namelists.
- Then run the equilibrium yourself (`run_jorek shotfile.py --run_eq`) and
  gather step 0's q-profile and zeroD; re-running the cell shows what JOREK
  achieved against what was asked.

It works in a new run folder that has only `shotfile.py` and a plasma
boundary file, before any restart exists.

**Warnings.** A yellow band under the buttons says when things are out of
step (`viewer.tuner_status`):
- the sliders differ from `shotfile.py`: not saved;
- `shotfile.py` differs from what `j_prof.dat` and `ffprime_prof.dat` were
  made for: saved, but the inputs have not been regenerated;
- the inputs have never been made from this shotfile;
- the shotfile uses another `ffprime_method`, so the three values are not
  what the run uses.

A **red** band appears when the folder's name gives other values than the
profile: a run in `qa2.1_li1.0_q01.0/eta1e-3` whose l_i is 1.2 shows "Folder
name says l_i = 1.0 ..., but the profile has l_i = 1.2." It looks for
`qa<x>`, `li<x>` and `q0<x>` in the run folder's name and its parent's, and
compares to the digits written (`li1.0` agrees with 1.04). It follows the
sliders, so it shows before you save. The name is only checked, never used.

The input files are judged by the `requested:` line at the top of
`j_prof.dat`. `run_jorek shotfile.py` always regenerates before it submits,
so stale inputs only reach JOREK if it is launched by hand. The band does
not know whether the equilibrium shown was run from the current inputs.

**Limits.**
- `equilibrium_view` contours psi on the grid nodes, not on JOREK's Bezier
  elements, and takes the axis as the node of largest current: good for
  looking, not for measuring.
- The viewer has not been run over Remote SSH on the HPC yet.

**Poincaré plots.** The "Poincaré plots" section shows each step's cached
punctures in turn: **◀** / **▶** step through the cached steps, the slider
jumps to any, and **point size** sets the marker size. **Run analyse
--diag poincare** above it gathers more.

**Runaway density.** For a run with the RE fluid, the "Runaway density
(from the restart files)" section maps n_RE in the poloidal plane at a
chosen step and toroidal angle, read from the restart itself (no gather
step). Beside the map are the map's density along the horizontal line
through the magnetic axis against R (same toroidal angle; every harmonic,
or the n > 0 part when that is ticked), with the first restart in grey,
the axis dotted and the plasma edge dashed, and the size of each toroidal
mode. The line above
the figure gives e c ∫ n_RE dA, its change since the first restart, and
JOREK's own `Ipre_tot`: if runaways leave the domain, the first two fall.
The next two lines say how much n_RE has changed since the first restart
and since the previous one. Each gives the RMS and the peak of the
difference as fractions of that step's density (all harmonics, then n = 0
alone), or "none, identical" when nothing moved. Values are on the grid
nodes, linear in between.

The **E×B flow** menu draws the poloidal E×B flow at the same toroidal
angle as streamlines over the n_RE map. This is the flow that carries n_RE
in JOREK's RE-fluid equation. Line width follows the speed, and the largest
speed (m/s) is under the map. Choose "n > 0 part (the kink)" to see the
kink's convection cells, or "every n" to include the n = 0 rotation. It is
read from the restart's u (variable 2): v_R = −R ∂u/∂Z,
v_Z = R ∂u/∂R, over `sqrt_mu0_rho0`, as jorek2_postproc's
`V_ExB_R`/`V_ExB_Z`. u is fitted smoothly over the nodes and differentiated
there, so it is good for the pattern, not for exact speeds. A
streamline is the flow at one instant and one angle, not the path the
plasma takes: the kink pattern itself rotates toroidally. Step through the
restarts to see n_RE carried along.

**Which term moves the runaway density.** The next section compares, at one
step, where n_RE actually changes with where the terms of its own equation
say it should. It reads everything from the restarts, nothing gathered.
- **Actual ∂n_RE/∂t:** the difference of the restarts either side.
- **E×B term:** −(1/R)∇·(R n_RE v_E), from u's n > 0 part (the kink) or
  every n.
- **Parallel streaming term:** as written in
  `mod_elt_matrix_fft.f90`, with `re_adv_fact`, `vpar_re_sign`, `F0` and
  `gamma_rel` from the log, else in_main, else JOREK's defaults (the
  title says which).
- **Last map:** n_RE with the E×B flow over it.

The comparison is **by position**. Each map has its own scale, and each
term's title gives its signed pattern correlation r with the actual change:
+1 means same places, same sign; −1 means same places, opposite sign. The
terms as written can be orders of magnitude stronger than the change seen,
so read shapes and r, not amounts. The fitted strengths are in the title,
as a and b (1 means acting as written).

Smooth large-scale changes all look alike, so the title also gives a
**baseline**: how well the n_RE profile sliding rigidly in R and Z matches
(|r| and the fitted velocity). A term's r means something only if it
clearly beats that. **Average over φ** compares the n = 0 parts: radial
transport by the kink's flow. The title says how far the fastest flow moves
between the restarts used: if that is comparable to the structures, the
time difference blurs them.

**Setting the steps.** The "Steps to analyse (cases.toml)" section sets
this run's `steps` in the campaign's cases.toml from a start step and a
step size: it writes `steps = { start = <start>, step = <size> }`, the
restarts at start, start + size, ... up to the last one, and shows what
that gives before you press
**Save to cases.toml**. Comments and every other line of the file are kept;
per-diag step overrides are left alone.

Poincaré tracing is the slow diag, so the section has a second row for its
own steps, set the same way and written as
`[cases."<run>".poincare] steps = { start = <start>, step = <size> }`
(added after the case's other tables if it is not there). **Copy from case
steps** fills the row with the start step and step size above, to edit from
there; **Save Poincaré steps** writes them. `analyse --diag poincare` then
traces only those steps; every other diag keeps the case's. The case itself
must be in cases.toml first.

**Trying it without JOREK.** `notebooks/case_viewer_demo.ipynb` writes a
made-up campaign into `notebooks/demo_campaign/` (`ashen.demo.
make_demo_campaign`) and shows every view on it. The run's inputs come from
the real `run_jorek` code and a `"q_li"` shotfile, so Save and Regenerate
work. Its "JOREK output" is invented: the cylinder model a little off the
request, and modes that grow and saturate. It is for trying the interface,
not for physics. Re-running the first cell rebuilds the outputs from the
saved shotfile; delete the folder to start over.

Each view is also a plain function returning a matplotlib Figure
(`viewer.tuner_figure`, `boundary_figure`, `equilibrium_figure`,
`four_figure`, `profiles_figure`), usable without a notebook.

## Gathering analysis data for a case

Copy `cases.example.toml` to a campaign folder as `cases.toml` and define a
named entry per investigation -- see the file for the format. A case's name
*is* the run folder it points at (`[cases."qa2.1_g2.3/eta1e-3_RE"]` reads
that exact path) -- there is no separate `folder` key to override it. Then,
from anywhere:

```bash
python ~/ashen/bin/analyse --list                          # show defined cases
python ~/ashen/bin/analyse --case "qa2.1_g2.3/eta1e-3_RE" --diag zerod --diag poincare --diag profiles --diag four
```

`--force` re-runs even where cached output already exists (default: reuse it).
This gathers and caches data only; `bin/plot` (below) draws figures from it.

**Choosing cases.** `--case` works the same in `analyse`, `plot` and
`ptrace`. It takes:

- a case's name: `--case "qa2.1_g2.3/eta1e-3_RE"`;
- a pattern, quoted: `--case 'qa2.1*'` is every case whose name starts
  `qa2.1`. `*`, `?` and `[...]` work as in the shell, except that `*` also
  crosses the `/` between folder and run;
- a folder holding cases: `--case qa2.1_g2.3` is every case under it.

Several may follow one `--case`, and `--case` may be repeated. The cases run
in `cases.toml` order, each once. A value that selects nothing is an error,
before anything runs.

Quote patterns. Unquoted, the shell expands `qa2.1*` itself, to the run
folders in the current directory. That usually still works, because each
folder selects the cases under it -- but zsh refuses a pattern that matches
no file, and a stray matching file (`qa2.1_notes.txt`) becomes an unknown
case.

```bash
python ~/ashen/bin/analyse --diag poincare --case 'qa2.1*'
python ~/ashen/bin/plot --diag four --case qa2.1_g2.3 qa2.1_g2.5
```

**Gather, then plot, in one command.** `-plot DIAG` (or `--plot`, repeatable)
runs `plot --diag DIAG` afterwards, for the cases that gathered:

```bash
python ~/ashen/bin/analyse --diag four -plot four
python ~/ashen/bin/analyse --diag poincare -plot connection_length -plot poincare
python ~/ashen/bin/analyse --diag four -plot four --four-linear --dpi 200
```

- `DIAG` is any of plot's diags, spelled as plot spells them
  (`connection_length`, not `connection length`).
- Options `analyse` doesn't know are passed on to `plot`. They are checked
  before the gather starts, so a typo fails at once rather than after it.
- `--cases`, `--case`, `--site` and `--n-workers` apply to both.
- A case whose gather failed is not plotted. The exit status is non-zero
  if either stage failed.
- `-plot` doesn't choose what is gathered: `--diag` does. Plotting a diag
  whose data was never gathered reports that, as `plot` alone would.

`--diag poincare` also runs `zerod` even if not requested explicitly: `plot`'s
LCTT figure reads each step's true time from the zeroD cache, so a
poincare-only gather would otherwise leave it with nothing to read. Cache-gated
per step, so this costs nothing once zerod has already run.

`bin/plot` itself also backfills a missing zeroD step on demand, for any
figure that needs true time (LCTT, `four`'s time-axis/growth-rate, `profiles`'
colour-by-time) -- it's cheap (one `jorek2_postproc` call, no tracing), so a
separate `analyse --diag zerod` pass isn't required first. Reported
concisely, one line per step:

```
  zerod: missing for step(s) [3000, 3200], gathering
  zerod: step 3000 done
  zerod: step 3200 done
```

A step whose restart genuinely doesn't exist (or whose `jorek2_postproc`
call fails for another reason) is reported and skipped the same way, and the
figure falls back to its existing "no zeroD cache" behaviour for that step
rather than crashing the whole `plot` invocation.

### Poincaré scans are incremental

The Poincaré cache stores **one field line per starting point**
(`poinc_dir/poinc_s<step>.h5`), so a scan can be grown rather than repeated:

- adding a `psi_n` to `psi_n_in` traces only the new starting positions
- raising `n_turns` resumes each line from its last puncture and traces only
  the shortfall
- re-running an unchanged request traces nothing at all

Raising `ang_sample_freq` re-samples the flux surface, so only the positions
that coincide with the previous sampling are reused.

`psi_n_in` accepts an explicit list, or a generated range --
`{ start, stop, step }` (fixed spacing) or `{ start, stop, n }` (fixed point
count, like the legacy `np.linspace(min, max, 20)`).

A resumed trace is stitched from more than one integration (`n_segments > 1` on
the record). For stochastic lines it will not match an uninterrupted trace of
the same length point-for-point -- it samples the same field and the same
invariant set, so island widths, diffusion and Poincaré plots are unaffected,
but it is not bit-reproducible. Use `--force` when a result must be.

### Radial profiles (jorek2_postproc)

`--diag profiles` gathers `case.vars` against `case.coords_var` (default
`"R"`; use `"Psi_N"` for a psi-normalised profile) at every requested step,
cached to `postproc/<coords_var>_<var>_<step>.npz` (or `..._<mode>_<step>.npz`
for anything other than plain `midplane` -- see below). `q` and `Jgrad` are
compound vars expanded into their components (`r_minor`/`Btheta`/`Btor`, and
`currdens`/`Btheta`/`Btor`/`r_minor` respectively) before gathering.

`case.tor_mode` is a list -- a bare string is accepted and normalised to a
one-element list -- of any of `"midplane"`, `"midplane outer"`,
`"midplane inner"`, `"average"`. Listing more than one gathers the same
variables multiple ways for comparison, e.g. `tor_mode = ["midplane outer",
"average"]` for **toroidal current density vs `Psi_N`**:

```toml
coords_var = "Psi_N"
vars       = ["currdens"]
tor_mode   = ["midplane outer", "average"]
```

**Use `"midplane outer"`, not bare `"midplane"`, when `coords_var = "Psi_N"`.**
Bare `midplane` cuts through the magnetic axis, so `Psi_N` runs `1 -> 0 -> 1`
along it and the profile is double-valued; `midplane outer` is single-sided
and monotone while surfaces stay nested. Neither does any flux-surface
finding or field-line tracing -- `Psi_N` is just an ordinary pointwise
expression, evaluated the same way `currdens` is -- so it always produces a
profile, at every step, regardless of how disrupted the field is. It is a
**cut**, not a flux average, though: the value at a point is the local field
at that point on that line, not `<J>` over the whole surface.

**`average` is a genuine flux-surface average, and it can fail.** It traces
field lines to build each flux surface, which means it depends on those
surfaces actually existing and closing -- something a nonlinear kink/tearing
run can violate at exactly the timesteps of physics interest. When it fails
the underlying JOREK process exits non-zero (occasionally via a hard abort
inside the tracer); `gather_profiles` catches this **per step**, warns, and
moves on rather than losing the rest of the gather -- see `KNOWN_ISSUES.md`
#9 for the full mechanism. `Case.profile_rad_range` (default `[0.001,
0.999]`, matching `jorek2_postproc`'s own default) is the main lever for
keeping it alive longer: pulling the upper bound in off the separatrix keeps
tracing inside the still-nested core. `profile_surfaces`/`profile_nmaxsteps`/
`profile_deltaphi` are the remaining tracing knobs, all `average`-only and
separate from the identically-named `jorek2_four` fields (`nstpts` etc.) --
same physical parameters, different consumer.

After gathering, `analyse` prints a warning naming any `tor_mode` that
produced **zero** profiles across every step -- distinct from a mode that
partly worked (expected for `average` on a disrupting run) versus one that
never worked at all (more likely a configuration problem, e.g.
`profile_rad_range` set too wide for this case from the start).

### Fourier decomposition (jorek2_four)

`--diag four` gathers a toroidal Fourier decomposition of each restart step,
one `jorek2_four` process per step. Unlike Poincare tracing this isn't
incremental -- a decomposition of a single restart isn't resumable, so a step
with an existing cache (`four_dir/four_s<step>.h5`) is skipped whole unless
`--force` is given.

`jorek2_four`'s own `nstpts`/`nTht`/`nmaxsteps`/`deltaphi`/`nsmallsteps`/
`rad_range` knobs (normally read from a hand-written `four_params.nml`) come
from the case's `[defaults]`/`[cases.*]` entries instead -- `analyse` generates
that file itself per step. An unconfigured case reproduces `jorek2_four`'s own
built-in defaults exactly.

`--diag four` also gathers each step's q-profile via `jorek2_postproc`'s
`qprofile` command (cached to `postproc/qprofile_s<step>.dat`, same
cache-gating/`--force` rules as above) -- `plot --diag four`'s rational-surface
overlay needs it; see below.

### Cores

One `jorek2_poincare` or `jorek2_four` process per restart step, each
OpenMP-threaded internally. Set the split in `site.toml`:

```toml
[diagnostics]
n_workers   = 0   # restart steps at once; 0 = derive from cpu_count
omp_threads = 0   # OpenMP threads per process; 0 = min(8, cpu_count)
```

`--n-workers` / `--omp-threads` override per invocation. None of JOREK's
`jorek2_*` tools use MPI, so these two are the only axes that exist.

### Step padding differs between postproc builds

JOREK's two halves are not symmetric about how wide a step index is, which
is what makes a mismatch quiet. *Importing* a restart tries both widths
(`mod_import_restart.f90:2686`), so `jorek08002.h5` and `jorek008002.h5`
read equally well. *Naming an output* uses `rst_file_ind_fmt(1)` alone
(`step_range_string`, `exec_commands.f90:1068`) -- one fixed width,
whatever the restarts happen to use. Builds differ in which entry comes
first, so the width is a property of the binary you ran, not of the run.

The visible symptom was a tool that "succeeded" and a reader that then
failed on a file sitting right there under a name one character longer.

Ashen resolves this on read. Anything **JOREK** writes -- restarts,
`zeroD_quantities_*`, `fluxsurface_at_psi_*`, `qprofile_*`, and the
profile tables collected out of a scratch dir -- is looked up at this run's
own width first and then at the other, so a folder may hold both spellings,
including a run continued under a different build. What gets *collected*
into a cache is filed under one spelling, so nothing downstream needs to
know which build produced it.

The other direction is covered too: a restart staged for a `jorek2_*` tool
is put in its scratch folder under both widths (hard links to one copy, no
extra disk). Some builds open a restart at one width only -- the RE-fluid
branches' `jorek2_postproc` looks for `jorek%05d.h5` and nothing else -- so
such a postproc can be used on a run written by a 6-digit build, e.g. for
`--diag re_current`, whose `recurrdens` expression the develop-based
branches do not have. Steps from 100000 up have no 5-digit spelling.

Anything **ashen** writes -- the Poincare, profile and jorek2_four caches --
keeps exactly one spelling. A second accepted name there would be a way to
end up with two caches for one step rather than a way to find the one that
exists.

Nothing is renamed on disk: JOREK's output keeps the name JOREK gave it, so
legacy tooling reading the same run folder is unaffected.

All of this is decided in one module, `ashen.padding`; nothing else formats
a step width. It also covers a third case: a JOREK binary that looks a file
up by a name *it* builds, trying only its own width (the particle tracer's
field reader does this). Staging for such a binary uses the width that
build writes, read from `communication/mod_import_restart.f90` in the
checkout it was compiled from. `--show-config` prints it for both `jorek`
and `jorek_re`, e.g.:

```
[restart step width]
  jorek    = 6 digits
  jorek_re = 6 digits
```

### Which jorek2_* tools a run folder gets

Every gather runs the `jorek2_postproc` (and `jorek2_poincare`,
`jorek2_four`) in the run folder itself. `run_jorek` links them in from one folder under
`template/symlink/`: `RE` when the shotfile has `with_refluid = True`,
`standard` otherwise. A tool must have been compiled with the same model
and number of variables (`n_var`) as the run, or it stops on every restart
with

```
ERROR: The number of variables in the restart file and the compiled JOREK binary does not agree.
```

and the gather reports outputs "not produced". For a run whose model
matches neither folder, put its tools in a folder of their own and name it
in the shotfile:

```
NL_kinks/template/symlink/model600_fixed_T_rho/jorek2_postproc -> <that build>/jorek2_postproc
```

```python
diag_exe_folder = "model600_fixed_T_rho"
```

- It replaces the `RE`/`standard` choice. Only what that folder holds is
  linked, so put every tool the run needs in it.
- `jorek2_four` is used from the run folder when the folder linked one in,
  and from `exe/` (the main build, `site.exe`) otherwise. `analyse --diag
  four` prints which one it runs. A shotfile `four_exe` still wins over
  both (it names a file under `exe/`).
- `util/` still follows `with_refluid`.
- A name with no such folder stops `run_jorek` before anything is written,
  listing the folders there are.
- It takes effect when the folder is prepared (`run_jorek`, or
  `--run_r` without `--keep-inputs`). In a folder prepared already, relink
  by hand: `ln -sf <template>/symlink/<folder>/jorek2_postproc .` (and
  the same for `jorek2_four`).

### A binary built from another JOREK checkout (`jorek_source`)

`namelist_options` keys are checked against `namelist /in1/` in
`models/model<N>/initialise_parameters.f90` of the JOREK checkout in
site.toml (`jorek_re` with `with_refluid`, else `jorek`), and that
checkout's `util/` is linked into the run folder. If the run's `exe` was
built from a different checkout, e.g. a patched branch in its own folder,
name that checkout in the shotfile:

```python
exe = "jorek_model600_RE_ntor5_nrefix"
jorek_source = "/tokp/work/geosu/Columbia/jorek_george"
namelist_options = {"nre_exb_compr_fix": True, "nre_par_stream_fix": True}
```

- Absolute, or relative to the folder holding site.toml.
- A folder without `models/` stops `run_jorek` before anything is written.
- Without it, a key only the other checkout declares is refused, and the
  message says to set `jorek_source`.
- Diagnostic tools still come from `template/symlink/` (`diag_exe_folder`).

A key may set an element of an array or a component of a derived type, as
Fortran namelists allow: `"fbnd(2:4)": 0.0`, `"bcs(:)%dirichlet%nre": False`.
The check uses the variable the key assigns to (`fbnd`, `bcs`), and the key
is written to in_main / in_main_r exactly as given. For example, to drop
JOREK's Dirichlet condition on n_RE at the grid edge:

```python
namelist_options = {"bcs(:)%dirichlet%nre": False}
```

### Seeing what the jorek2_* tools are doing

By default a tool's stdout is discarded and its stderr kept back to be quoted
if it exits non-zero -- so a successful gather is quiet, and a failing one
reports the tool's own complaint. Neither helps with a tool that *hangs*,
which prints nothing either way.

`--tool-output` (on `analyse`, `plot` and `timestep`) hands the tool this
terminal instead of capturing it, so its output arrives **live**:

```bash
python ~/ashen/bin/analyse --case NAME --diag zerod --tool-output
```

```
==== qa2.1_g2.3/eta1e-3_RE ====
--- jorek2_postproc step 3000
    exe /path/to/run/jorek2_postproc
    cwd /path/to/run
 reading namelist in_main
 ...
```

The header is printed *before* the launch, so it appears even if the tool
then hangs -- which distinguishes "the exe never started" from "it started
and stopped partway". Because the streams are inherited, a non-zero exit no
longer quotes stderr into the error message (it is already on screen) and
`ToolResult.stdout`/`.stderr` come back empty.

The flag drops `analyse` to one step at a time, since concurrent steps
sharing one terminal interleave unreadably; pass `--n-workers` explicitly to
override that.

`jorek2_poincare` is a special case, but not an exception: its progress
messages are *also* parsed, to tell which output block belongs to which field
line. So rather than choosing, its streams are teed -- drained line by line
and echoed as they arrive, while still being kept for the caller. A failing
tee therefore does quote stderr in the error message, unlike the inherited
case. Note that tracing prints one line per field line, so a wide `psi_n_in`
is loud.

Both echoed streams go to **stderr**, whichever they came from, so `analyse`'s
own progress on stdout stays separable:

```bash
python ~/ashen/bin/analyse --case NAME --diag poincare --tool-output 2> ptrace.log
```

`ASHEN_TOOL_OUTPUT=1` does the same thing without a flag -- for a jobscript,
or a notebook calling into `ashen` directly.

## Plotting

`bin/plot` draws figures from data `analyse` already gathered, and reads the
same `cases.toml`. It never *traces* -- no `jorek2_poincare`, no `four`, none
of the slow work, which is what keeps it fast enough to iterate on. It will,
though, top up three cheap `jorek2_postproc` caches on demand if a figure
needs one and it is missing or unreadable: zeroD (every true-time x-axis),
the q-profile (rational-surface lines), and the edge `Btor` profile
(`delta_b_over_b`). Each is one call per step; each is reported as it runs
and skipped rather than fatal if it fails.

```bash
python ~/ashen/bin/plot --list
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag poincare --diag connection_length --diag four --diag profiles --diag theta_hist
```

Kept as a separate command from `analyse` on purpose: gathering is slow and
batch, plotting is fast and iterative, and re-plotting should never risk
touching the gathering path.

- `--step N` (repeatable) restricts every diag drawn this run to specific
  steps, overriding any configured per-diag steps (default: each diag's own
  steps -- see below).
- `--step all` draws every step each diag already has cached, per case,
  whatever cases.toml lists: the Poincare caches for poincare,
  connection_length, theta_hist and wetted_fraction; `four_s*.h5` for four;
  the case's variables for profiles; both current densities for
  re_current. It gathers nothing, prints how many steps each diag found
  (skipping a diag with none),
  and also works with `--compare` (scan_map quantities that reduce over no
  diag use the zeroD-cached steps). It can't be combined with step numbers.
- `--linear` / `--smooth` control the connection-length colour maps.
- `--psi-range MIN MAX` further bounds-filters whichever psi_n_in list is
  already in effect for connection-length -- plot-time only, no re-gather
  needed.
- `--four-linear` draws four's mode-amplitude time series on a linear scale
  instead of the default log (and keeps the radial figures linear too).
  The radial eigenfunction figures are linear by default; `--four-radial-log`
  (or the case field `four_radial_log = true`) puts them on a log axis.
- `--four-radial-quantity {abs,real,phase}` -- `four`: draw the radial
  figures as `|amp|`, the phase-aligned signed part, or the phase; overrides
  the case's `four_radial_quantity`.
- `--theta_target_psi`, `--theta_bins`, `--theta_psi_n_range MIN MAX` override
  `theta_hist`'s case config; `--n-cols` sets its grid width (see below).
- `--theta_wetted_threshold FLOAT` overrides `wetted_fraction`'s bin-count
  threshold (comparison-only, see below).
- `--compare NAME` (repeatable) draws a `[comparisons.*]` figure instead of
  per-case figures; `--list-comparisons` shows what's defined (see below).
- `--analyse` first gathers what the requested figures read, exactly as
  `analyse --diag ...` would, then draws them. It gathers only the steps
  the figures draw (`--step`, else each figure's `[cases.NAME.<diag>]`
  steps). A scan map gathers for its quantities: the delta-B family needs
  `four`, `wetted_fraction` and `lc_finite_*` need `poincare`, and the
  equilibrium ones (`li`, `q95`, `eta`, ...) need nothing beyond zeroD and
  the q-profile, which plot gathers on demand anyway. Cached steps are
  kept; add `--force` to regather them. A case that fails to gather is
  reported and left out of the figure, and the exit status is 1.
  `--n-workers` sets how many steps are gathered at once. `--step all`
  can't be combined with it.

  ```bash
  python ~/ashen/bin/plot --compare 'qa3.1_g*/eta1e-3_adv0.1' --diag scan_map \
      --x-quantity li --y-quantity delta_b_max --analyse
  ```
- `--n-workers N` sets how many steps plot's gathers run at once: the zeroD
  and q-profile caches it fills in on demand, and `--analyse`. Left unset,
  it is site.toml's `[diagnostics] n_workers`, else derived from the core
  count exactly as `analyse` derives it. Poincare figures are rendered
  `--n-workers` at a time too, but serially when neither is set.
- `--dpi N` overrides the figure resolution.
- `scan_map` (comparison-only, see below): `--x-quantity`/`--y-quantity`/
  `--c-quantity NAME` pick the per-run scalars; `--map-encoding
  {color,size}` picks how the third is shown; `--map-log-x`/`--map-log-y`/
  `--map-log-c {auto,on,off}` override each axis/encoding's scale;
  `--edge-q-psi-n PSI_N` and `--equilibrium-step STEP` configure the
  `edge_q`/`q95`/`li` family; `--annotate-points` labels each point.
  `--list-quantities` lists the per-run scalars these accept and exits --
  works with no `cases.toml` present, for use while writing one.

### Steps without knowing the run's length

A `{start, stop, step}` table may leave out `start`, `stop` or both. The
run's own restarts (`jorek<step>.h5` in the case's folder) fill them in:

```toml
steps = { step = 400 }                 # every 400 steps, first restart to last
steps = {}                             # every restart
steps = { start = 1000, step = 400 }   # from step 1000 to the last restart
steps = { first_last = true }          # the first and the last restart only
```

- `start` defaults to the run's first restart, `stop` to its last, which is
  included. A `stop` you give stays exclusive, as it is with both ends given.
- The steps are picked from the restarts that exist: those at `start`,
  `start + step`, `start + 2 step`, and so on. With restarts every 200
  steps, `{ step = 300 }` gives every 600th.
- They are counted from the first restart, not from 0. A run whose first
  restart is 200 gives 200, 600, 1000, ... for `{ step = 400 }`.
- The folder is read each time `cases.toml` is loaded, so a run still going
  gets further each time. In `[defaults]`, each case gets its own run's range.
- With both `start` and `stop` given, nothing changes: the range is taken as
  written, whether or not those restarts exist yet.

### Different step ranges for different diags

Steps resolve through a three-tier `default -> case -> case+diag` tree, most
specific wins. `[defaults]`/a case's own `steps` (both already existed) are
the first two tiers; a nested `[cases.NAME.<diag>]` table with its own
`steps` -- `<diag>` being one of `zerod`, `poincare`, `profiles`, `four`,
`connection_length` -- is the third, e.g. a long range for `four`'s growth
curve alongside a handful of `poincare` snapshots for the same run:

```toml
[cases."qa2.1_g2.3/eta1e-3_RE"]
steps = { start = 200, stop = 5800, step = 200 }

[cases."qa2.1_g2.3/eta1e-3_RE".four]
steps = { start = 200, stop = 12000, step = 200 }   # four gets a longer range

[cases."qa2.1_g2.3/eta1e-3_RE".poincare]
steps = [200, 3000, 5800]                            # poincare only these
```

A `steps` list can also mix explicit values with one or more `{start, stop,
step}` tables as entries -- e.g. a dense early stretch plus a coarser range
after it:

```toml
steps = [200, 400, 600, 800, { start = 1000, stop = 5800, step = 200 }]
```

Entries are unioned and returned sorted, so a value covered by both an
explicit entry and a range (like a range's own `start`) collapses to one
rather than being processed twice. `cases.example.toml` has a fuller example.

Both `analyse` and `plot` respect it -- `analyse --diag four` gathers exactly
the `four`-overridden steps, not the case's plain ones. `--step` on the
`plot` command line still outranks all three config tiers when given.
`connection_length`'s own override only *selects which already-gathered
poincare steps to plot* (same "no interpolation" rule `lc_psi_n_in` has
below) -- it never gathers new data on its own, so its steps must be a
subset of whatever `poincare` (or its own override) actually traced.
`[defaults.<diag>]` works too, seeding every case, but is replaced wholesale
-- not merged key-by-key -- by a case's own `[cases.NAME.<diag>]` table.

### Plotting a different psi_n selection than you gathered

`lc_psi_n_in` is a separate, plot-time-only case setting for
`connection_length` -- independent of `psi_n_in`, which controls what
`analyse` actually traces. It takes the same list/range formats as
`psi_n_in`, plus a `{ min, max }` bounds filter over whatever `psi_n_in`
resolved to:

```toml
lc_psi_n_in = [0.3, 0.5, 0.7]                          # explicit subset
lc_psi_n_in = { start = 0.1, stop = 0.9, step = 0.2 }  # generated range
lc_psi_n_in = { min = 0.2, max = 0.8 }                 # bounds filter
```

Omit it to plot every gathered `psi_n_in`, as before. **No interpolation**:
`connection_lengths_for_step` matches a plot-time psi_n against the cache
exactly (same quantisation `LineKey` uses), so a value that wasn't actually
traced during gathering renders as a visible black cell rather than an
error -- widening `lc_psi_n_in` beyond what was gathered doesn't add real
data, only `analyse --diag poincare` with a wider/denser `psi_n_in` does.

### Connection length against poloidal angle (`lc_theta`)

`plot --diag lc_theta` writes `poinc_dir/LCtheta_<step>.png`, one per step:
psi_n on the y-axis, the poloidal angle each field line *started* at on the
x-axis, coloured by that line's own connection length. It shows the spread
in theta that the LC/LCTT maps average away. Each LC cell is the harmonic
mean of one row of this figure. It reads the same Poincare cache as
`connection_length`, with the same psi_n selection (`lc_psi_n_in`,
`--psi-range`), colour scale (`--linear`) and confined-line convention
(black). Pick the time with `--step`:

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag lc_theta --step 4200
```

- theta is `atan2(Z - Z_axis, R - R_axis)`, the convention jorek2_poincare
  uses for its stored thetas. The axis moves during the run and is not
  logged per step, so it is recovered from the step's own cached punctures
  (each one's stored theta puts the axis on a line through it; a least-squares
  fit, checked to reproduce every theta to 1e-3 rad). A step where no single
  axis fits is skipped with a message.
- Angular resolution is `ang_sample_freq` (default 8). Raise it in
  cases.toml and re-run `analyse --diag poincare`: the existing samples are
  kept and only the new ones are traced. Grey dots mark the samples; they
  are evenly spaced along the flux surface, not in theta, so each row's
  cells have their own widths.
- Legacy `.npz` caches record no start points, so they give no figure.
- In a run with the RE fluid (in_main sets `vpar_re_sign`, `re_initialize`
  or `initial_re_current_fraction`), n_RE at the Poincare section's toroidal
  angle is contoured over the map. It is read from the step's restart, and
  the levels are 0.02-0.9 of the largest n_RE in view. `--no-nre-contours`
  leaves them out. This shows where the runaways sit relative to the
  stochastic region (for example, held in intact islands). It mixes
  displacement with transport, so it does not show whether they moved.

### Field lines reaching the edge of the grid (`edge_connection`, `edge_theta`)

Streaming can only carry runaways out of the domain along field lines that
actually reach its edge. jorek2_poincare stops a line the moment it leaves
the grid, and the Poincare cache records that (`terminated`) with the turns
made before it. These two diags read those records; there is nothing new to
trace.

- `plot --diag edge_connection` writes `poinc_dir/LCedge_<first>_<last>.png`
  against time and psi_n. Top panel: the share of each surface's lines that
  reach the grid edge. Bottom panel: the harmonic-mean length along them to
  the edge, black where none do.
- `plot --diag edge_theta --step N` writes `poinc_dir/LCedgetheta_<N>.png`:
  each line's length to the edge at the psi_n and angle it started from,
  with n_RE contours as in `lc_theta` (`--no-nre-contours`).

Length is turns × 2πR0, the same per-turn length as the connection length.
It is not the connection length: that counts turns inside the real plasma
edge, and a line can leave the plasma and stay in the vacuum region. A line
that never reaches the edge only did not within the turns traced (the title
gives the number); raise `n_turns` to look further. In an RE-fluid run the
title also says how long streaming at re_adv_fact·c takes over the median
length. Steps cached only as legacy `.npz` are skipped: those never
recorded whether a line left the grid. `--psi-range`, `lc_psi_n_in` and
`--linear` apply as for `connection_length`.

### Connection length and n_RE transport over time (`lc_nre`)

`plot --diag lc_nre` writes `poinc_dir/LCnRE_<first>_<last>.png` for a run
with the RE fluid. It has two panels on one time axis and the same psi_n axis:

- top: the LCTT map of the requested steps (Poincare caches, as
  `connection_length`; `--linear`, `--smooth`, `--psi-range`, `lc_psi_n_in`
  apply);
- bottom: the change in the surface-averaged n=0 n_RE since the first
  restart in the range, divided by that restart's peak. It reads **every**
  restart from the first requested step to the last. n_RE needs no
  gathering, so this panel gets the restarts' full time resolution.
- A dashed line on both panels marks the innermost requested surface with
  a field line leaving (L_c finite).

Radial transport shows up as blue inside and red outside wherever the
dashed line has moved in. A flat bottom panel under an open top one means
the field is stochastic but the runaways are not moving.

- psi_n on the nodes is the n=0 psi normalised with the
  `psi_axis_t`/`psi_bnd_t` JOREK recorded for that restart, divided by
  `real_psi_edge` to match the LC axis. Each bin is the volume-weighted mean
  of the nodes in it (40 bins). Like the case viewer's density view, it uses
  node values, not JOREK's Bezier interpolation: good for seeing where n_RE
  moves, not for percent-level numbers. A bin no node falls in is grey.
- Times come from the zeroD cache for the LC panel when there is one,
  otherwise from the restarts' own `t_now`, as the n_RE panel uses.
- `--n-workers` reads the restarts in parallel.

### Highlighting rational surfaces in Poincare plots

Setting `poincare_highlight = true` (plus `modes`, the same `[m, n]` pairs
used by `four`) colours the field lines nearest each mode's `q = m/n`
resonant surface, dimming everything else to grey. Colour is auto-assigned
per mode (sorted `(n, m)` order into `plotting.colors.DISCRETE_PALETTE`) --
the same mode always gets the same colour on every figure that draws it.
Override individual modes with `mode_colors`, a table keyed `"m,n"` matching
a `modes` entry; any mode left out keeps its auto-assigned colour. The
same colours are used for `plot --diag four`'s mode-amplitude lines:

```toml
modes       = [[3, 2], [2, 1]]
mode_colors = { "3,2" = "red", "2,1" = "blue" }
```

It needs the q-profile cache -- `analyse --diag poincare` gathers it
automatically once this is set, the same way it already force-includes
`zerod`. Because Poincare only traces the discrete `psi_n_in` grid requested,
a computed rational surface is snapped to the *nearest actually-traced* line
rather than requiring an exact match; which physical line that is can shift
step to step as the q-profile evolves -- that tracks the real resonance
moving, not a bug.

**Marking rational surfaces on radial profiles.** `mark_rational = true`
(case field, or `--mark_rational` for one invocation) draws the same
`modes`' `q = m/n` crossings on `plot --diag profiles` figures, with a
legend labelling each mode (`mode_colors` overrides apply here too) --
needs `coords_var = "Psi_N"`. Auto-gathers the q-profile cache for any
requested step that's missing one, in parallel under `--n-workers`.

The surfaces are resolved **per step**, because q evolves through a run and
a surface pinned to one step misrepresents every other. Since the static
figure overlays all steps at once, each surface is drawn as a shaded band
spanning where it travelled, with a dashed line at its position at the
**last** step -- so the figure shows both where the resonance ended up and
how far it moved to get there. A surface that barely moves gets no visible
band, just its line; one that merges away before the last step keeps its
band but has no line to sit on. A step whose q-profile can't be gathered is
named and left out rather than filled in from a neighbour.

Surfaces are followed between steps by position, not by their order within
a step, so a reversed-shear pair that merges partway through doesn't
re-label the survivor and smear its band across the domain.

**Puncture size.** `poincare_point_size` (case field, plot-time only, default
`0.1`) sets each puncture's marker area -- matplotlib's scatter `s`, in
points². The default is tuned for a dense scan; a short run, or a plot zoomed
into a small region, usually wants it larger. `plot --point-size N` overrides
it for one invocation without editing `cases.toml`.

Covered this pass: Poincare puncture plots, the LC/LCTT connection-length
maps, jorek2_four mode-amplitude time series, radial profiles, and the
field-line theta-crossing histogram -- see below. Everything else the legacy
`data_jorek.py` plotted (macroscopic-variable traces, field-line diffusion,
the derived q-profile/`dJ/dr`, stochastic factor) is not ported -- see
`KNOWN_ISSUES.md` #8. Colour is by each line's `psi_n` through a colormap by
default (`ashen.plotting.colors`); a discrete palette is also available.

### Field-line theta-crossing histogram

`--diag theta_hist` answers "where poloidally do field lines leave?" -- for
each traced line it finds the first puncture past `theta_target_psi` (a
user-facing plasma-fraction `psi_n`, default `1.05`) and histograms the
poloidal angle `theta` there over `theta_bins` bins (default `500`) spanning
`(-pi, pi]`. A line that never crosses (confined) contributes nothing. One
figure per case, one panel per step, written to `theta_hist.png`; the CLI
also prints how many lines crossed out of how many were considered per step,
so a `target_psi` set too high to produce anything shows up immediately
rather than as a flat, silent histogram.

```toml
[cases."qa2.1_g2.3/eta1e-3_RE"]
theta_target_psi  = 1.05
theta_bins        = 1000
theta_psi_n_range = [0.2, 0.9]   # optional: only count lines starting in this psi_n_in range
```

`--theta_target_psi`, `--theta_bins`, `--theta_psi_n_range MIN MAX`, and
`--n-cols` override the case config per invocation. `theta_psi_n_range`
filters by each line's **starting** flux surface (its `psi_n_in`), unlike
`lc_psi_n_in`'s bounds filter above which selects *which already-gathered
surfaces to plot* -- here every traced surface within range is pooled into
one histogram, not drawn as separate panels.

Ported from a notebook (`Columbia/NL_kinks/prod_plots_draft0.ipynb`,
`plot_theta_histogram_matrix`) -- see the docstring of
`ashen.diagnostics.theta_histogram` for how `real_psi_edge` is applied
(exactly once, scaling the threshold, never dividing the traced data).

### Comparing across runs

Most figures are about one run's own evolution. `[comparisons.*]` in
`cases.toml` groups **already-defined cases** into a single cross-run figure
instead -- e.g. a resistivity scan's theta-crossing histograms, one panel per
run rather than per step:

```toml
[comparisons.eta_scan]
note          = "resistivity scan, theta dispersion at the q=1 crossing"
cases         = ["qa2.1_g2.3/eta1e-3_RE", "qa2.1_g2.3/eta1e-4_RE", "qa2.1_g2.3/eta1e-5_RE"]
x_tick_labels = ["$\\eta = 10^{-3}$", "$\\eta = 10^{-4}$", "$\\eta = 10^{-5}$"]
n_cols        = 5
```

```bash
python ~/ashen/bin/plot --list-comparisons
python ~/ashen/bin/plot --compare eta_scan --diag theta_hist --theta_target_psi 1.05
```

Each member's own steps still supply that panel's pooled time window --
`[cases.NAME.theta_hist] steps = [...]` picks which steps one run's panel
draws from, the same per-diag override mechanism as everywhere else in
`cases.toml`. Figures land in `./figures/`, named
`<comparison-name>_<diag>.png`, not in any one member's own run folder.
Asking for a diag without a comparison renderer (e.g. `--compare eta_scan
--diag profiles`) is reported and skipped, not silently ignored.

**Comparing by pattern, without a table.** `--compare` also takes a case
selector, as `--case` does: a pattern (quoted, so the shell leaves it
alone) or a folder.

```bash
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta*0.1' --diag theta_hist
python ~/ashen/bin/plot --compare qa2.1_g2.8 --diag scan_map --x-quantity eta --y-quantity q95
```

The matching cases become a one-off comparison, in cases.toml order, each
labelled by its path below the folder they share (`eta1e-3_adv0.1`, ...).
Its figures are named after the pattern with `/`, `*` and the like made
`_` (`qa2.1_g2.8_eta_0.1_theta_hist.png`). A `[comparisons.NAME]` of the
same name always wins. It has no `x_values`, so `wetted_fraction` and the
`four` delta-B comparison, which need them, say so and skip; `theta_hist`,
`particle_exits` and `scan_map` (with `--x-quantity`/`--y-quantity`) work.

**Listing cases.** Several selectors separated by commas are one
comparison of all the cases they select, in the order given (a case
selected twice is drawn once, at its first place). Each can be a case, a
pattern or a folder. Spaces after the commas are fine inside the quotes:

```bash
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta1e-3, qa2.1_g2.8/eta1e-4' --diag particle_exits
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta1e-3,qa3.3_g3.2/eta*' --diag scan_map --x-quantity eta --y-quantity f_tot
```

If any one of them selects nothing, nothing is drawn and it is reported
like any unknown name, so a typo doesn't quietly drop a case. The figures
are named after the whole list (`qa2.1_g2.8_eta1e-3_qa2.1_g2.8_eta1e-4_*`).

#### Wetted fraction vs. a scan parameter

`--diag wetted_fraction` also has a single-run figure under plain `--case`
mode -- that case's own wetted-fraction evolution across its own steps, one
point per step rather than one pooled point per case. The `--compare`
renderer described here is the cross-run one: for each member case it pools
the same theta-crossing histogram `theta_hist` would,
then reduces it to one scalar: the fraction of bins whose count exceeds a
threshold, so "wetted" means "above what uniform spreading over theta would
give". That one number per case is plotted against `x_values`, an explicit
numeric value per member -- **not** inferred from the run folder's own name
(e.g. parsing `"eta1e-3"` out of `"eta1e-3_RE"`): `CLAUDE.md` flags
CASTOR3D's directory-name parsing as exactly the kind of hazard this project
exists to not repeat, so a folder rename must never silently change what
gets plotted.

**Set the analysis parameters on the comparison itself**, not per case: a
scan is only a fair comparison if every point was computed with the same
`theta_target_psi`/`theta_bins`/`theta_psi_n_range`/threshold, so
`[comparisons.*]` accepts all four and applies them to every member
uniformly, instead of each `[cases.*]` entry needing a matching copy (or
every case in the file sharing one `[defaults]`, which would also affect
anything else those cases are used for). The threshold itself is
`theta_wetted_threshold`; unset, it falls back to `1/theta_bins` -- the value
a perfectly uniform distribution would put in every bin.

```toml
[comparisons.eta_scan]
cases                  = ["qa2.1_g2.3/eta1e-3_RE", "qa2.1_g2.3/eta1e-4_RE", "qa2.1_g2.3/eta1e-5_RE"]
x_values               = [1e-3, 1e-4, 1e-5]
x_label                = "$\\eta$ [$\\Omega \\cdot$ m]"
theta_target_psi       = 1.05
theta_bins             = 500
theta_wetted_threshold = 0.002
```

```bash
python ~/ashen/bin/plot --compare eta_scan --diag wetted_fraction
```

Precedence, most specific wins: a CLI flag (`--theta_target_psi`,
`--theta_bins`, `--theta_psi_n_range`, `--theta_wetted_threshold`) overrides this
comparison's own setting, which overrides the member case's own setting,
which falls back to the diagnostic's built-in default. A member case can
still set these individually for when it's plotted **outside** this
comparison (e.g. its own `theta_hist` figure via `--case`) -- the comparison
tier only wins while `--compare eta_scan` is the one being drawn:

```bash
python ~/ashen/bin/plot --compare eta_scan --diag wetted_fraction --theta_wetted_threshold 0.01
```

`theta_hist` under `--compare` respects the same comparison-level
`theta_target_psi`/`theta_bins`/`theta_psi_n_range` (just not
`theta_wetted_threshold`, which only `wetted_fraction` uses) -- so one
`[comparisons.eta_scan]` table keeps both figures computed identically.

If a member case has its *own* non-default setting for one of these fields
and the comparison also sets it, the comparison wins silently for the
resolved value -- but the CLI prints a warning naming which case and field
got shadowed, so a leftover per-case override doesn't quietly do nothing:

```
qa2.1_g2.3/eta1e-4_RE: comparison 'eta_scan' sets theta_target_psi=1.0, overriding this case's own theta_target_psi=1.02
```

No warning when a case simply never set the field (nothing to shadow), and
none when a CLI flag is given for that field (a CLI flag legitimately
outranks both tiers, so its override isn't surprising).

Written to `figures/<comparison-name>_wetted_fraction.png`; the CLI also
prints each case's fraction. `x_values` is required for this diag --
`theta_hist` on the same comparison works fine without it, since its panels
are keyed by case label, not a numeric axis. Ported from the core of the
notebook's `eta_plot` (`Columbia/NL_kinks/prod_plots_draft0.ipynb`, cell 0),
generalised over what the plotted scalar is -- `ashen.plotting.
wetted_fraction` takes any `(x, y)` pair, not only wetted fraction, for
whatever the next "scalar vs. scan parameter" plot turns out to need.

#### Overlaying several related scans: `datasets`

A comparison names its members one of two ways, never both: flat `cases`
(above), or nested `[comparisons.NAME.datasets.DATASET]` tables -- for more
than one *related* scan sharing the same x-axis, e.g. a resistivity scan
repeated under two different profile assumptions. `wetted_fraction`, `four`
and `scan_map` (below) all draw `datasets`; `theta_hist` needs flat `cases`
and reports/skips a `datasets`-only comparison rather than silently drawing
nothing.

```toml
[comparisons.wetted_vs_eta]
note     = "wetted fraction vs. eta, normal profile vs. rho19"
x_values = [1e-3, 1e-4, 1e-5]
x_label  = "$\\eta$ [$\\Omega \\cdot$ m]"

[comparisons.wetted_vs_eta.datasets.normal]
cases = ["qa2.1_g2.3/eta1e-3_RE", "qa2.1_g2.3/eta1e-4_RE", "qa2.1_g2.3/eta1e-5_RE"]

[comparisons.wetted_vs_eta.datasets.rho19]
cases = ["qa2.1_g2.3_rho19/eta1e-3_RE", "qa2.1_g2.3_rho19/eta1e-4_RE", "qa2.1_g2.3_rho19/eta1e-5_RE"]
color = "tab:red"
```

```bash
python ~/ashen/bin/plot --compare wetted_vs_eta --diag wetted_fraction
python ~/ashen/bin/plot --compare wetted_vs_eta --diag wetted_fraction --dataset rho19
```

Each dataset is drawn as its own coloured, legend-labelled series on one axes
(`ashen.plotting.wetted_fraction.plot_wetted_fraction_datasets`). A dataset's
own `x_values`/`x_tick_labels` fall back to the comparison's -- set them on a
dataset only when that one scan's points genuinely differ. `color` is
optional; omitted, each dataset gets one from
`ashen.plotting.colors.DISCRETE_PALETTE` by position. The legend text itself
is `dataset_label` if set, else the dataset's TOML key (`rho19` above).
`--dataset NAME` (repeatable) restricts a draw to only the named dataset(s).
`theta_target_psi`/`theta_bins`/`theta_psi_n_range`/`theta_wetted_threshold`
apply uniformly across every dataset's cases, same as flat-mode comparisons.

#### Delta-B vs. a scan parameter

`--compare NAME --diag four` draws the same kind of "scalar vs. `x_values`"
figure as `wetted_fraction`, but for delta-B: one delta-B (or delta-B/B)
number per case, converted from that case's `Psi` jorek2_four cache exactly
as the single-run `four_deconfinement_step`/`four_max_delta_b` caption does
(see [Fourier decomposition](#fourier-decomposition-jorek2_four) below), then
plotted against `x_values`. `--delta-b-quantity` picks which scalar:

- `max` (default) -- the domain-wide peak over every mode and every
  requested step, same value `four_max_delta_b`'s caption line shows.
- `mode` -- the peak of one `(m, n)` mode's own series, needs
  `--delta-b-mode M,N` (same `[m, n]` convention as `cases.toml`'s `modes`).
- `deconfinement` -- the domain-wide value at the case's own
  `four_deconfinement_step`; a case that hasn't set one is skipped (reported,
  not silently zero).

```bash
python ~/ashen/bin/plot --compare eta_scan --diag four
python ~/ashen/bin/plot --compare eta_scan --diag four --delta-b-quantity mode --delta-b-mode 3,2
python ~/ashen/bin/plot --compare eta_scan --diag four --delta-b-quantity deconfinement
python ~/ashen/bin/plot --compare eta_scan --diag four --delta-b-over-b
```

`--delta-b-over-b` plots `delta_b_over_b` instead of `delta_b` -- it needs
the same step-0 Btor profile as the single-run figure (auto-gathered on
demand, same as there). Each member case's own `steps`/`modes` still select
what's fetched, the same `steps_for("four")`/`--step` override as everywhere
else; `x_values` is required, same as `wetted_fraction`. Written to
`figures/<comparison-name>_<delta_b|delta_b_over_b>_<quantity>.png`. Also
draws `datasets`-style comparisons (one legend-labelled series per dataset,
`--dataset NAME` to restrict), the same split as `wetted_fraction` above.

#### 2D scan map: one point per run

`--compare NAME --diag scan_map` is the most general cross-run figure: one
point per member run, **x and y each a named per-run scalar** (not
`x_values` -- see below), and optionally a third scalar encoded as point
colour or ring size. `ashen.quantities` is the registry of what a "named
scalar" can be -- `plot --list-quantities` is the authority on the current
list (do not duplicate it here; it will only drift):

```
$ python ~/ashen/bin/plot --list-quantities
eta (log) -- resistivity from the run's namelist, JOREK units; in ohm m (times the log's sqrt(mu0/rho0)) with --si
edge_q (linear) -- qprofile interpolated at edge_q_psi_n (default 1.0)
q95 (linear) -- zeroD column, at the equilibrium step
li (linear) -- the plasma's own l_i from the q-profile (cylinder definition), at the equilibrium step
li3 (linear) -- zeroD li3 at the equilibrium step: inside the last closed surface, vacuum included with an extended boundary
wetted_fraction (linear) -- fraction of theta_hist bins above threshold, pooled over steps
delta_b_max (log) -- domain-wide peak delta-B over every mode and step
delta_b_over_b_max (log) -- domain-wide peak delta-B/B over every mode and step
...
zerod:<COLUMN> (linear) -- any zeroD column, at the equilibrium step
```

Each name is **one unambiguous scalar** -- the over-time reduction is part
of the name (`delta_b_over_b_max` vs. `delta_b_over_b_at_deconfinement`),
not a separate knob, so a figure axis labelled "delta_b/B" cannot silently
mean "max" for one run and "final value" for another. `edge_q` and `q95`
are two different definitions on purpose: `edge_q` interpolates the cached
q-profile at a configurable `psi_n` (default 1.0, the separatrix), while
`q95` is JOREK's own zeroD column computed its own way -- registering both
separately keeps a figure honest about which one it plotted.

```toml
[comparisons.eta_q_map]
note       = "max delta-B/B across the (eta, q95) plane"
cases      = ["qa2.1_g2.3/eta1e-3_RE", "qa2.1_g2.3/eta1e-4_RE", "qa2.1_g2.3/eta1e-5_RE"]
x_quantity = "eta"
y_quantity = "q95"
c_quantity = "delta_b_over_b_max"
```

```bash
python ~/ashen/bin/plot --compare eta_q_map --diag scan_map
python ~/ashen/bin/plot --compare eta_q_map --diag scan_map --map-encoding size
```

**No `x_values` needed.** `eta` is read from the run's own namelist, `q95`
and `delta_b_over_b_max` from its own caches -- there is no hand-maintained
parallel array to keep in sync with what the run actually solved, and
nothing parses the run folder's name (the CASTOR3D hazard `CLAUDE.md` warns
about). A comparison may still carry `x_values` for its `wetted_fraction`/
`four` figures alongside `x_quantity`/`y_quantity` for its `scan_map` --
the two coexist without conflict.

**SI units: `--si`.** `eta` is in JOREK units by default. `--si` (or
`si = true` on the comparison) gives it in Ω·m instead: the namelist's eta
times the `sqrt(mu0/rho0)` printed under NORMALIZATION FACTORS in each
run's own `log`, the factor JOREK and `jorek2_postproc` use. Taken from the
log, not recomputed, so it is what that run's build used (builds before the
August 2026 merge took rho0 with the proton mass, later ones with the
atomic mass unit, 0.4% apart). A run without that line in its log drops
out of an SI map with a note rather than getting a guessed factor. The
other quantities are already in SI or have no units, so `--si` leaves them
alone.

```bash
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta*0.1' --diag scan_map --x-quantity eta --y-quantity f_tot --si
```

**The particle wetted area** (`f_tot`, `f_pol`, `f_tor`, `s`, and `area`,
the wetted area in m², `f_tot` times the wall's area; and the
peak, `peak_density` and `peaking`, below) is
available as quantities too, computed exactly as the case's own
`--diag particle_wetted` figure computes it (same wall, trace window,
`ptrace_initial_psi_n_range` and `ptrace_wetted_bins`). Their bootstrap
errors are drawn as error bars on x and y, and each case prints how many
hits its numbers rest on:

```bash
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta*0.1' --diag scan_map --x-quantity eta --y-quantity f_tot
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/*' --diag scan_map --x-quantity f_pol --y-quantity f_tor --c-quantity s
```

Compare cases at similar hit counts and the same bins: with N hits over K
cells, even a perfectly uniform deposition reads f_tot ≈ 1 / (1 + (K − 1)/N)
(0.24 for 400 hits on 36 × 36 cells), and `s` falls with it. The error bars
show scatter, not this bias; coarser `ptrace_wetted_bins` reduce it.

**The two encodings** (`map_encoding`, default `"color"`):

| encoding | third quantity shown as | datasets told apart by |
|---|---|---|
| `color` | point colour + colourbar | marker shape (`plotting.MARKER_CYCLE`) |
| `size`  | ring radius + a size legend | colour (`DISCRETE_PALETTE`) |

Whichever encoding is *not* active is free for datasets to use instead --
under `size` encoding a dataset's `color` distinguishes it; under `color`
encoding its `marker` does. Both fields can be set on the same
`[comparisons.X.datasets.Y]` table regardless of which figure is drawn from
it; `plot` notes when a figure ignores the one it doesn't need. `c_quantity`
is optional -- omitted, the figure is a plain 2D scatter of runs with no
third quantity at all, and under `color` encoding each dataset is then drawn
in its own `color` as well as its own `marker`, since colour encodes nothing
else.

**`edge_q`'s clamping.** `jorek2_postproc` writes the q-profile over the
case's `rad_range`, whose default outer bound is `0.999` -- so the default
`edge_q_psi_n = 1.0` lands just off the end of the grid on essentially every
run. Rather than silently extrapolating, `edge_q` **clamps** to the nearest
grid point within a small tolerance and reports that it did so; a target
further off the grid than that returns no value at all rather than a number
the cached data doesn't actually contain. See `KNOWN_ISSUES.md` for the
open physics question this raises about what `edge_q`'s default should mean.

Axis/colourbar labels default to each chosen quantity's own label
(`ashen.quantities.Quantity.label`); a comparison's `x_label`/`y_label`/
`c_label` override that default the same way `x_label` already does for
`wetted_fraction`. `equilibrium_step` (comparison-level, default: each
case's own first plotted step) is what `edge_q`/`q95`/`li` are read at --
deliberately not per-case, since a scan mixing "q95 at step 200 for this run
and step 3000 for that one" isn't a scan. Written to
`figures/<comparison-name>_scan_map_<y>_vs_<x>[_<c>].png`.

### Radial profiles

`--diag profiles` draws one figure per `(coords_var, var)` gathered by
`analyse --diag profiles` -- one **panel per `tor_mode`** (sharing a y-axis),
one **line per restart step** within each panel, coloured by true time (from
the zeroD cache) or step index if that cache is incomplete. Saved to
`<coords_var>_<var>_profile.png`.

A `tor_mode` with no cached data still gets its (empty, labelled) panel rather
than being silently dropped -- when comparing e.g. `["midplane outer",
"average"]`, that `average`'s panel is empty (or thins out partway through
the step sequence) *is* the result: it shows directly where the flux-surface
average stopped being computable, rather than requiring a run through the
warnings `analyse` printed at gather time. See `KNOWN_ISSUES.md` #9.

**`currdens`'s radial gradient.** Whenever `currdens` is among the drawn
`vars`, `|d(currdens)/d(coords_var)|` (absolute value, `np.gradient` over
the already-cached radial grid -- no extra gather) is drawn automatically
alongside it, saved to `<coords_var>_currdens_grad_profile.png`. Absolute
value because a sharpening *magnitude* is the tearing-mode-onset signal
(same convention as the legacy `gather_profiles.py::plot_postproc_profs`
Jgrad panel) -- the sign flips depending on which side of the peak you're
on and isn't the interesting part. Not a separate `vars` entry -- always on
when `currdens` is plotted, off otherwise; a step with fewer than two
radial points is dropped from that mode's derivative line (can't
differentiate a point).

`profile_cmap` (case field, plot-time only, default `"turbo"`) sets the
colourmap for the time/step colourbar -- any matplotlib colormap name.
Defaults to a rainbow-style map rather than the package's usual `viridis`,
since a profile figure is read by eye for "which step is this line", and a
rainbow's wider hue range makes that easier to track than viridis's narrower
one. `--profile-cmap NAME` overrides it for one invocation without editing
`cases.toml`.

`profile_ylim` (case field, plot-time only) pins a variable's y-axis to
`[min, max]` instead of matplotlib's auto-scaling, keyed by variable name --
same convention as `four_ylim`. `currdens`'s auto-drawn gradient figure is a
separate quantity/figure and needs its own entry, keyed `"<var>_grad"`:

```toml
profile_ylim = { currdens = [0, 5e5], currdens_grad = [0, 1e7] }
```

Applies to both the static PNG and (if `animate`) every GIF frame, in place
of the animation's usual fixed-to-the-data-range y-limits.

**Animating the time evolution.** `animate = true` (case field, or
`--animate` for one invocation) additionally writes
`<coords_var>_<var>_profile.gif` alongside the PNG -- one frame per restart
step, each panel showing only that step's curve (not the whole family at
once), coloured the same way as the static figure, with fixed axis limits
so panels don't rescale frame to frame. `mark_rational`'s surfaces, if on,
move with the frame -- each frame draws its own step's crossings, so a
resonance visibly tracks the profile it belongs to. The legend is built
once from every step's modes, so it doesn't flicker as surfaces come and
go. Skipped, with a
printed note, for a figure with fewer than two steps.

Every frame's title states the restart step *and* the true time (from the
zeroD cache, if available) as text -- regardless of which of the two the
colourbar itself is keyed on. So even when the zeroD cache is incomplete
and the colourbar falls back to colouring by step index, a frame's real
time is still readable; and even when the colourbar is by time, the step
number stays visible too.

### jorek2_four mode-amplitude time series

`--diag four` draws one figure per variable, one coloured line per `(n, m)`
mode -- the peak `|amplitude|` over the radial (psi_n) grid at each restart
step, from the caches `analyse --diag four` already wrote
(`four_dir/four_s<step>.h5`). Each restart step is drawn as a marker, joined
by a line, so a sparse or irregular step selection stays legible rather than
implying data between steps that weren't actually gathered.

Two x-axis variants are always written, mirroring connection_length's
LC/LCTT split: `four_dir/<variable>_modes_step.png` (raw step index) and
`four_dir/<variable>_modes_time.png` (true time in microseconds, from the
zeroD cache). The time variant is skipped -- with a printed note, not an
error -- if the zeroD cache doesn't cover every requested step.

`four_vars` and `modes` (case fields, plot-time only) restrict which
variables/modes get drawn; empty (default) draws everything found in the
cache. `modes` is shared with `poincare_highlight` and `mark_rational`
(below) -- one list, one convention. Entries are `[m, n]` pairs (poloidal,
toroidal) -- `[3, 2]` is `m=3, n=2`, matching how a mode is normally written
(`m/n`):

```toml
four_vars = ["Psi", "T"]
modes     = [[2, 1], [3, 2], [1, 1]]   # [m, n] pairs
```

A step or `(variable, n, m)` combination missing from the cache shows as a
gap (`nan`) in that line rather than an error. `--four-linear` switches the
default log amplitude scale to linear.

**Rational-surface overlay / `four_quantities`.** `analyse --diag four` also
gathers each step's q-profile (`jorek2_postproc`'s `qprofile` command, cached
to `postproc/qprofile_s<step>.dat`) alongside the Fourier decomposition -- no
separate `--diag` needed. For every `(n, m)` mode with `n != 0`, that cache
locates the mode's resonant surface (`q = m/n`, solved by linearly
interpolating the q-profile's crossings, same as JOREK's own `find_q_surface`
postproc command) and pins the mode's `|amplitude|` to that surface.

`four_quantities` (case field, plot-time only, default `["max"]`) chooses
what actually gets drawn:

```toml
four_quantities = ["max"]                        # default: domain-wide max only
four_quantities = ["rational_surface"]            # only the q=m/n-pinned value
four_quantities = ["max", "rational_surface"]     # both: max solid, rational dashed
```

With both selected, the rational-surface value overlays as a dashed line in
the same colour as its mode's solid max line -- the useful comparison,
whether a mode's growth is actually concentrated at the radius it resonates
on, or the domain-max is being driven by something else (numerical noise
near the axis, a different structure entirely). With `rational_surface`
alone, that value becomes the primary (solid) line instead, and the y-axis
label changes from `max |var|` to `|var| @ rational surface` accordingly.

A reversed-shear q-profile can cross a given `q` more than once; every
crossing is kept and drawn (not just the strongest). `n = 0` modes have no
rational surface (`m/0`) and are never part of the rational-surface series.
A case gathered before this feature existed (no `qprofile_s*.dat` cache), or
one with no `n != 0` modes at all, prints a note and skips the
rational-surface figure rather than erroring -- `four_quantities = ["max"]`
(the default) is unaffected either way.

**Radial eigenfunctions / `four_quantities = ["radial"]`.** `max` and
`rational_surface` are both scalar-per-step time series -- they reduce each
mode's radial profile to one number. `radial` draws the profile itself:
`|amplitude|` against `psi_n`, one figure per variable
(`four_dir/<var>_eigenfunction_psin.png`), one panel per `(n, m)`, one
colour-graded line per step.

```toml
four_quantities = ["radial"]            # eigenfunctions only
four_quantities = ["max", "radial"]     # both: time series and eigenfunctions
```

No extra gathering is needed -- `jorek2_four` already writes the whole radial
table and `analyse --diag four` already caches it; the scalar quantities were
simply discarding it. A case that has been analysed can be plotted this way
with no further `analyse` run.

Unlike the time-series quantities, this figure's x-axis is `psi_n`, so it
needs **no zeroD cache**: there is no step-to-time conversion to make, and a
`radial`-only case neither requires nor warns about one. Steps colour the
lines instead, on the shared colourbar.

When `modes` is set, each mode's `q = m/n` surface is resolved **per step**,
since q evolves through a run and every step's curve is on the figure. The
q-profile cache is gathered on demand for any step missing one (in parallel
under `--n-workers`). Each surface is shaded over the range it swept across
the plotted steps, with a dashed vertical line where it sat at the last step
-- the same treatment as `plot --diag profiles --mark_rational`. One shared
set of markers is drawn on every panel (each labelled and coloured by mode),
so a panel shows its neighbours' surfaces too. A step whose q-profile can't
be gathered is reported and left out of the band; if none can, the curves
are drawn without markers.

The y-axis is shared across panels and **linear by default**, which shows
each eigenfunction's shape. For modes spanning orders of magnitude, set
`four_radial_log = true` on the case, or pass `--four-radial-log` for one
invocation; the time-series figures keep their own log default either way.
On a log axis a mode whose profile decays into a very small tail can stretch
the shared range enough to flatten everything else -- `four_ylim` (keyed by
variable, as for the time-series figures) pins it. `--four-linear` keeps
both figure families linear, overriding a radial log request.

```toml
four_quantities = ["max", "radial"]
four_radial_log = true               # radial on a log axis (default: linear)
```

**Signed eigenfunctions / `four_radial_quantity`.** `jorek2_four` writes the
full complex coefficient `c(psi_n)` and the cache keeps its real and imaginary
parts, so the radial figures can draw more than `|c|` with no regathering:

```toml
four_radial_quantity = "abs"     # |amplitude| (default)
four_radial_quantity = "real"    # signed, phase-aligned
four_radial_quantity = "phase"   # radians, relative to the peak
```

`--four-radial-quantity {abs,real,phase}` overrides it for one invocation.
The raw `Re(c)` is **not** drawn: its phase is measured from `theta* = 0`,
`phi = 0`, which drifts as the mode rotates, so the sign and shape would
change between steps for no physical reason. Instead each step's profile is
rotated by the phase at its `|c|` peak -- `Re(c e^{-i phi0})` is positive at
the peak and comparable across steps, while a real sign change (e.g. across
a tearing mode's rational surface) survives. `phase` is noise wherever `|c|`
is near zero. Both are always drawn linear (a log request is reported and
ignored), `phase` on fixed `[-pi, pi]` bounds instead of `four_ylim`, and
each goes to its own `<var>_eigenfunction_real_psin.png` /
`<var>_eigenfunction_phase_psin.png` so the `|c|` figure is never
overwritten.

`delta_b`/`delta_b_over_b` are not drawn as radial curves. Requesting one
under `radial` falls back to the `Psi` eigenfunction.

**Growth rate.** `four_growth_rate = true` (case field, plot-time only) fits
each drawn mode's exponential growth rate -- `gamma` [1/s], the slope of
`ln|amplitude|` vs real time -- and shows it two ways: appended to that
mode's legend label (`n=1, m=2 (γ=1.23e+05 /s)`, on both the step and
time figures, since `gamma` is a single physical number independent of
which x-axis it's shown against) and written to
`four_dir/growth_rates.txt`, one row per `(variable, m, n)`. Needs the
zeroD cache for real time -- skipped with a printed note, not an error, if
it's incomplete, same as the time-axis variant.

`four_growth_steps = [start_step, end_step]` restricts the fit to that
inclusive step range instead of every requested step -- useful for picking
the visually-linear region of a growth curve, since points near the noise
floor (pre-growth) or past saturation bias a whole-range least-squares fit.
A mode with fewer than 2 valid (finite, positive-amplitude) points in the
window is silently omitted from the fit rather than given a meaningless
line:

```toml
four_growth_rate  = true
four_growth_steps = [1000, 3000]   # inclusive; omit to fit every step
```

**`delta_b_over_b`.** A pseudo-variable for `four_vars` -- not a raw
`jorek2_four` output (there is no `B` primitive in JOREK's restart file, only
`Psi`, the poloidal flux), so it's derived from `Psi`'s amplitude. A flux
perturbation `Psi_mn exp(i m theta)` has a field normal to the surface of
`(1/R) dPsi/dl_pol`:

```
delta_b(m,n)(psi_n) = |m| * |Psi_mn(psi_n)| / (R_axis * r(psi_n))
delta_b_over_b      = delta_b / B_ref
```

`r` is the surface's effective minor radius, the radius of the circle that
holds its toroidal flux: `pi r^2 B0 = 2 pi * integral of q dpsi`, with
`B0 = F0 / R_axis`. For a shaped surface that is `sqrt(area / pi)`.

- It needs each step's q-profile and zeroD caches (`psi_axis`, `psi_bnd`)
  and `F0` from the case's namelist. `plot` gathers a missing q-profile or
  zeroD on demand. A step still without them is a gap in the line.
- The value per step is the largest `delta_b` over the radial grid, so the
  `1/r` is applied before the maximum is taken. For `m = 1`, `Psi` goes as
  `r` at the axis, so `delta_b` is finite there and often largest there.
- Approximations: `R_axis` stands for `R` everywhere on the surface, and the
  poloidal angle is taken to advance evenly along it.
- Until 2026-10-07 this was `(m / R_axis^2) |Psi_mn|`, with `R_axis` in
  place of `r`: too small by about `R_axis / r`, a factor of 4 to 7 for the
  2/1 and 3/2 modes of `qa3.3_g3.2/eta1e-3_adv0.1`.

`R_axis` is read from the run's `log` (`ashen.logfile.r_axis`). `B_ref` is
`Btor` interpolated to the plasma edge (`psi_n = 1`) from the cached
step-0 (initial-equilibrium) midplane profile
(`ashen.diagnostics.profiles.edge_toroidal_field`) -- a fixed reference
field, not the perturbed run's own evolving field. `m = 0` modes are dropped
(no radial field in this form) rather than drawn as a flat zero line.

`B_ref` needs `Btor` at step 0 (`"midplane outer"`, not bare `"midplane"`,
which is double-valued in `Psi_N`) -- `plot` gathers this one profile itself
on demand if it isn't already cached
(`ashen.diagnostics.profiles.ensure_edge_toroidal_field`), the one deliberate
exception to `bin/plot` otherwise never running a `jorek2_*` tool (see the
module docstring): a single-valued lookup like this is cheap and one-off,
unlike a full profiles gather, so doing it inline doesn't blur the
`analyse`/`plot` slow-batch/fast-iterative split the rest of this file
describes. A run whose step-0 restart is missing, or whose `jorek2_postproc`
fails, prints `skipping delta_b_over_b: ...` and moves on -- same as any
other missing input this section describes -- rather than aborting the whole
`--diag four` plot.

Only computed when explicitly requested -- an empty/unset `four_vars` never
picks it up, since it isn't "everything found in the cache". Works with
either `four_quantities` selection (whole-domain max or rational-surface
value). At a rational surface, `r` is that surface's:

```toml
four_vars = ["delta_b_over_b"]              # only the derived quantity
four_vars = ["Psi", "delta_b_over_b"]       # raw flux amplitude alongside it
```

**At the domain edge: `four_delta_b_at = "edge"`.** By default `delta_b`
is the largest value over the radial grid, which is inside the plasma. With

```toml
four_vars       = ["delta_b"]
four_delta_b_at = "edge"
```

it is the value at the outermost radial point instead: the edge of JOREK's
domain. With `extend_bnd` that is in the vacuum outside the plasma (1.2 times
the plasma's size by default), so it is what a probe there would see.

- The figures are `delta_b_edge_modes_step.png` / `_time.png`, with the
  radius in the y label, e.g. `@ domain edge (r = 0.447 m)`. The default
  figures are not overwritten.
- It applies wherever that case's `delta_b` is used: `delta_b_over_b`, the
  `--compare ... --diag four` figures and the `delta_b_*` scan-map
  quantities. Those print a line saying the edge value was taken.
- The radius is fixed by the run's domain. For a probe further out, at the
  wall say, the field does not follow a simple `r^-(m+1)` fall-off here
  (tested on `qa3.3_g3.2/eta1e-3_adv0.1`); JOREK's `jorek2_fields_xyz`
  computes it at any point.
- The modes are harmonics in jorek2_four's straight-field-line angle. Near
  the domain edge that angle is far from the geometric one, so one physical
  perturbation is spread over several `m`: in the run above the n = 1 power
  at the edge sits in m = 3 to 7, with 2/1 smaller. A real probe sees the
  sum over `m` at its own position, and a poloidal probe array would not
  measure these harmonics.
- Without `extend_bnd` the domain edge is the plasma edge.

**`delta_b`** is the same quantity un-normalised, in Tesla, with no division
by `B_ref`. It does not need the `Btor` profile, so it still works on a run
that hasn't gathered step-0 profiles; `delta_b_over_b` does not. The two can be
requested together (`four_vars = ["delta_b", "delta_b_over_b"]`) and are
computed independently, so a missing `Btor` profile skips only
`delta_b_over_b`.

A run whose log is missing `R_axis` prints one `skipping delta_b,
delta_b_over_b: ...` message and drops both (neither can be computed without
it); missing only the step-0 `Btor` profile prints `skipping
delta_b_over_b: ...` and `delta_b` is still drawn. Either way the rest of
the requested `--diag four` plot is unaffected, not an error.

`four_max_delta_b = true` (case field, plot-time only, default off) adds a
small boxed caption in the lower-right corner of either figure giving the
peak value actually drawn -- `max δB = 1.2 T` or `max δB/B = 0.03` -- the
largest finite value across every mode and step in that figure, so a reader
doesn't have to eyeball the plot to answer "how big does this get." No other
`four_vars` variable gets a caption, with or without the flag.

```toml
four_vars        = ["delta_b_over_b"]
four_max_delta_b = true
```

**Y-axis bounds.** `four_ylim` (case field, plot-time only) pins a
variable's y-axis to a fixed `[min, max]` range instead of matplotlib
auto-scaling each figure independently -- useful for comparing the same
variable's amplitude across several runs/cases at a glance. Keyed on the
same variable name used in `four_vars` / the output filename (including
`delta_b`/`delta_b_over_b`); a variable not listed keeps auto-scaling:

```toml
four_ylim = { Psi = [1e-6, 1e-1], T = [1e-4, 1e1] }
```

**Deconfinement step.** `four_deconfinement_step` (case field, plot-time
only, a time step -- e.g. from a separate diagnostic, not computed here)
draws a vertical dashed line marking it on every four-mode figure. On the
step-axis (`*_modes_step.png`) figures it's drawn directly at that step; on
the time-axis (`*_modes_time.png`) figures it's drawn at that step's real
time, read from the zeroD cache -- gathered on demand if missing, the same
precedent as `delta_b_over_b`'s `Btor` profile above. The step need not be
one of the case's own requested `steps`. If its zeroD cache can't be
gathered (e.g. the restart doesn't exist), the step-axis line still draws
but the time-axis one is skipped with a printed note. Unset (default) draws
nothing:

```toml
four_deconfinement_step = 1200
```

Whenever `four_deconfinement_step` is set, the `delta_b`/`delta_b_over_b`
figures' boxed caption also gets a `δB at deconfinement = ...% of max` /
`δB/B at deconfinement = ...% of max` line by default -- the domain-wide
value at that step (max across modes), expressed as a percentage of that
same figure's own peak value (also the domain-wide max across modes, but
over every requested step, not just the deconfinement one). No
interpolation, same rule as `connection_length`'s `psi_n` matching: a step
not among the case's own requested `steps` produces no caption line,
silently, rather than a wrong number -- if the line doesn't appear, check
`four_deconfinement_step` matches one of `steps` (or this diag's own
`[cases.NAME.four] steps` override) exactly. Independent of
`four_max_delta_b` -- with both set, the caption gets two lines,
`max δB/B = ...` then `δB/B at deconfinement = ...% of max`. Set
`four_deconfinement_caption = false` to keep the vline but drop just this
caption line:

```toml
four_deconfinement_step    = 1200
four_deconfinement_caption = false   # vline only, no caption
```

Connection lengths use `R0` extracted from the run's log
(`ashen.logfile.r_axis`) rather than the legacy hardcoded `R0 = 1.36` -- see
`KNOWN_ISSUES.md` #6 and #7 for what changed and what's still an open question.

## Tracing particles

`bin/ptrace` runs a particle-tracing executable -- normally one of JOREK's
own `particles/examples` programs -- unmodified, against the restarts of a
run that already exists. ashen wraps it; it does not change what it
computes. A case traces when it sets `ptrace_exe`, alongside its other
keys in `cases.toml` (and `[defaults]` can seed any
`ptrace_*` key, like the rest). `ptrace_exe` is a path **relative to the run
folder**, so a binary in the run's `exe/` is `./exe/<name>`:

```toml
[cases."qa2.1_g2.3/eta1e-3_RE"]
steps            = { start = 200, stop = 5800, step = 200 }
ptrace_exe        = "./exe/re_gc_current_density_initialisation"
ptrace_start_step = 3000
```

```bash
python ~/ashen/bin/ptrace --list                                      # tracing cases, and the programs
python ~/ashen/bin/ptrace --case "qa2.1_g2.3/eta1e-3_RE" --dry-run    # what it would link and run
python ~/ashen/bin/ptrace --case "qa2.1_g2.3/eta1e-3_RE" --run_i      # run it here
python ~/ashen/bin/ptrace --case "qa2.1_g2.3/eta1e-3_RE" --run        # queue it (jobscripts/2h)
python ~/ashen/bin/ptrace --case "qa2.1_g2.3/eta1e-3_RE" --run -job 23h
python ~/ashen/bin/ptrace                                             # where every trace stands
```

**Launching**, as `run_jorek` launches a main run:

- `--run_i` runs the program here: `site.toml`'s `interactive_prelude`, then
  `mpirun` with the case's `ptrace_n_mpi` ranks and `ptrace_omp_threads`
  threads.
- `--run` queues it with `sbatch` and a jobscript from `site.toml`'s
  `jobscripts` folder: `2h` unless `-job` names another (`-job 23h`, or any
  file there). The job runs in the ptrace folder. The jobscript's own
  `#SBATCH` lines and `srun` set the ranks and threads, so `ptrace_n_mpi` and
  `ptrace_omp_threads` don't apply. The jobscript is part of the trace's
  cache key: re_gc's particle count depends on the rank count.
- With neither, `ptrace` runs nothing. It reports each trace's state:
  not traced, `[cached]`, queued or running, out of date, or failed.

A queued job is concluded the next time `ptrace` runs for its case (with
or without a flag). At that point its restart links are removed and its
result is recorded. The jobscripts pipe the program through `tee`, which
hides its exit status. So a queued trace counts as done only if SLURM
doesn't report it failed (`sacct`, e.g. `TIMEOUT`) *and* it wrote
`part_restart.h5` or stopped at a lost particle. While its job is queued
or running, a trace's folder is left alone, even with `--force`.

**Any executable, under any name.** ashen never goes by the
executable's filename: a zero exit is success, and what it does beyond
that it reads from what the program writes -- a `ptrace_gc: NOTE:` line in
the log is repeated as a `note:`, ex7's `PARTICLE IS LOST, STOPPING` is
reported as a lost particle rather than a failure, a run that exits 0
without writing `part_restart.h5` gets a note, and the plots use whichever
particle files are in the folder. So a program built per model under its
own name (`ptrace_gc_refluid_fixed_T_rho`) works the same. JOREK's own
programs, for reference:

| program | what it traces (all fixed in its source) | writes |
|---|---|---|
| `re_gc_current_density_initialisation` | 32 relativistic guiding-centre electrons **per MPI rank**, sampled from the current density (20 MeV, pitch near pi), 1e-5 s from `ptrace_start_step`'s own time -- or the particles in `ptrace_particles`, if given | `part_diag.h5`, `part_restart.h5` |
| `ex6_jorek` | one relativistic full-orbit electron, **starting at t = 2.5 ms**, for 1e-5 s | `diag.h5`, `part_restart.h5` |
| `ex7_jorek` | one relativistic guiding-centre electron, **starting at t = 2.5 ms**, for 1e-6 s; stops at the first lost particle | `diag.h5`, `part_restart.h5` |

Anything else -- particle positions, energies, time step, duration -- means
editing the program in JOREK and rebuilding it; ashen only chooses which
restarts it sees and how it is launched. Keys: `ptrace_start_step`
(first restart it sees; default the run's first), `ptrace_end_step` (last
restart it sees; default the run's last), `ptrace_particles` (a JOREK particle file to start from,
*copied* in as `part_restart.h5` because the program overwrites that file
at the end; ex6/ex7 and `ptrace_gc` ignore it), `ptrace_inputs` (files
copied into the ptrace folder under their own names before the run, for a
program that reads some), `ptrace_n_mpi`, `ptrace_omp_threads`
(default: `site.toml`'s `[diagnostics]`). Like `ptrace_exe`, the paths in
`ptrace_particles` and `ptrace_inputs` are **relative to the run folder**, so
a bare `"seeds.dat"` is the file in the run folder.

Each trace runs in `<run>/ptrace/<executable filename>/` (for `ptrace_gc`, a
folder under that per energy and marker count, see below), with its output in
`ptrace.log`. A completed trace is `[cached]` until its settings, restarts,
particle file or executable change; `--force` reruns it. `--tool-output`
echoes the program live. ex7 stopping at a lost particle is reported as
such, not as a failure.

A finished `ptrace_gc` trace -- `[cached]`, just done, or a queued job found
ended -- also says what it covered, read from its `ptrace.log`:

```
  [cached] steps 3000..5000 (3 restart(s)): .../ptrace/ptrace_gc/E10MeV_n1000
  markers: 1000, 640 lost (64 %)
  traced 17.5 / 18.5 us (94.6 %), JOREK steps 3000 -> ~4882 / 5000
  stopped early: losses stalled
```

The time is traced against what it was set to trace (to the last restart,
or `t_span`). The JOREK step it reached is interpolated in time between
the restarts around it, hence `~`; past the last restart (`t_span` with
`hold_last_field`) there is no step and only the time is given. "stopped
early" appears when `ptrace_gc` ended the trace itself (`stop_when_stalled`,
or every marker off the grid). Other programs' logs give no summary.

**ex6/ex7 start at a hard-coded 2.5 ms**, whatever `ptrace_start_step` is: they
pick the last linked restart before that time, so choose restarts that span
it -- otherwise the particle starts in fields from the wrong time, and the
program only prints a warning. They also abort when they find no next
restart, so give them at least two.

**How the restarts reach the program.** JOREK's particle field reader looks
at most 20 file numbers ahead for the next restart, opens each at one
width only (`rst_file_ind_fmt(1)`), and -- for ex6/ex7 -- chooses its first
file with `last_file_before_time`, which only understands 5-digit names. So
the ptrace folder links the chosen restarts in as a consecutive sequence
under **both** widths (`jorek00001.h5` and `jorek000001.h5 -> ../../jorek03200.h5`,
...). Each file carries its own time, so nothing is lost by the
renumbering. Between restarts the fields are interpolated linearly in time,
so the restarts traced through must share one grid. The restart links are
removed again once the program exits, so the folder holds only what the
run produced (`--dry-run` marks them).

**Building.** In the JOREK checkout the run was built from, `make <program>`
with the **same `MODEL`** as the run (variable indices differ between
models); the binary lands in the checkout's top folder. Copy it where
`ptrace_exe` points -- e.g. the campaign's shared `exe/`, which a prepared
run folder links as `./exe`. Keep its name to keep ashen's checks for it.

### ashen's own tracer: `ptrace_gc`

JOREK's programs hard-code their particles (and re_gc's current-density
sampling can hang on some equilibria). `fortran/ptrace_gc.f90` is a
configurable ex7: guiding-centre electrons started at the (R, Z, phi),
energy and pitch you list -- or drawn from the current profile -- pushed
with RK4 through static or evolving fields, with nothing hard-coded.

**It traces from `ptrace_start_step` to `ptrace_end_step`** -- from the
first linked restart's time to the last one's -- static or evolving. No
`ptrace_end_step` means every later restart of the run. (`t_span` > 0 in
the settings traces for that long instead; static fields with a single
restart need it.)

**Settings** are keys of the case in `cases.toml`: each one as
`ptrace_<name>`, with a default for most. There is no settings file of your
own to keep (`ptrace_params.nml` is gone, and listing one in `ptrace_inputs`
is an error that says so):

```toml
[cases."qa2.1_g2.3/eta1e-3_RE"]
ptrace_exe        = "./exe/ptrace_gc"
ptrace_start_step = 3000
ptrace_end_step   = 3400
ptrace_initialiser = "current_pdf_simple"
ptrace_n_markers   = 1000
ptrace_E_kin_eV    = 1e7
ptrace_cos_pitch   = 0.9
```

| key | default | |
|---|---|---|
| `ptrace_n_markers` | none: required | how many markers, up to 100000 |
| `ptrace_E_kin_eV` | none: required | kinetic energy [eV] |
| `ptrace_initialiser` | `"markers"` | how the markers are placed, see below |
| `ptrace_R0`, `ptrace_Z0` | none: required for `"markers"` | where each marker starts [m] |
| `ptrace_phi0` | 0 | its toroidal angle [rad] |
| `ptrace_cos_pitch` | none: required | v_par / v, in -1..1 |
| `ptrace_charge` | -1 | [e] |
| `ptrace_mass` | 5.48579909065e-4 | [amu]: an electron |
| `ptrace_dt` | 1e-10 | RK4 step [s] |
| `ptrace_diag_step` | 1e-8 | between `ptrace_diag.h5` writes [s] |
| `ptrace_n_snapshots` | 100 | about how many `part_restart_s<step>_t<time>.h5` snapshots over the trace, however long it is; 0 = only the final `part_restart.h5` |
| `ptrace_snapshot_step` | not set | a fixed time between snapshots [s] instead; when set it is used and `n_snapshots` is not (0 = only the final one) |
| `ptrace_t_span` | 0 | 0: trace from `ptrace_start_step` to `ptrace_end_step`; > 0: for this long [s] instead |
| `ptrace_field_mode` | `"evolving"` | or `"static"`: the start step's field, frozen |
| `ptrace_hold_last_field` | false | with `t_span` past the last restart: keep its field (true) or stop there (false) |
| `ptrace_stop_when_stalled` | false | stop the trace early once the markers have all but stopped leaving, see below |
| `ptrace_stall_rate_fraction` | 0.05 | ...when the loss rate has fallen to this fraction of its peak |
| `ptrace_stall_min_lost` | 0.10 | ...but not before this fraction of the markers has left, |
| `ptrace_stall_min_time` | 0.5 | ...or this fraction of the trace has passed, whichever is first |
| `ptrace_stall_window` | 0 | the time the loss rate is measured over [s]; 0 = a tenth of the trace |
| `ptrace_pdf_n_sub` | 4 | `current_pdf_simple`: cells per grid element side |
| `ptrace_seed` | 1 | `current_pdf_simple`: same seed, same markers |

- **Names** are the tracer's `&ptrace` names, in any case. `[defaults]`
  seeds them like any key: `[defaults] ptrace_dt = 1e-10` is every case's.
- **Checked when `cases.toml` is loaded**, so a trace that cannot run is
  refused before it is staged or queued: a required key missing, a list
  whose length is not `n_markers`, a negative step.
- **Per-marker keys** (`R0`, `Z0`, `phi0`, `E_kin_eV`, `cos_pitch`,
  `charge`): under `"markers"`, one value is every marker's and a list is one
  value each. Under `current_pdf_simple` every marker shares one energy,
  pitch and charge, and `R0`/`Z0`/`phi0` are refused -- it places the
  markers itself.
- **Snapshots scale with the trace.** By default the tracer writes about
  `n_snapshots` of them: one every (traced time) / `n_snapshots`, rounded up
  to 1, 2 or 5 x 10^k s. A 123 us trace gets one every 2 us, 62 in all; a
  1 ms trace one every 10 us. So between 40 and 100, at round times, and
  the animation has the same length whatever the trace's. `ptrace.log` says
  which spacing it chose. Set `ptrace_snapshot_step` for the same physical
  spacing across cases, e.g. to compare frames at matching times.
- **Each trace records what it ran with.** ashen writes *every* setting,
  defaults included, to `ptrace_settings.nml` in the trace folder
  (below). That is the only settings file `ptrace_gc`
  reads, so it is exactly what the trace used, and it stays there with the
  outputs.
- **Traces at another energy or marker count are kept side by side.** A
  trace's folder is `<run>/ptrace/<executable>/E<energy in eV>eV_n<markers>/`,
  e.g. `ptrace/ptrace_gc/E10000000eV_n1000/`, so changing `ptrace_E_kin_eV`
  or `ptrace_n_markers` starts a new folder instead of overwriting, and
  changing back finds the old trace still cached. The energy is always in
  whole eV; markers of several energies give the range
  (`E1000000-10000000eV`). The plots read the folder that matches the case's
  current two keys, and `ptrace` with no flag lists the others. Any other
  setting (`cos_pitch`, the steps, ...) still retraces in the same folder.
- **Printed when a trace runs or is queued** (`ptrace --run_i`, `--run`),
  with the defaults marked and energies in MeV or keV (the file keeps eV);
  `--dry-run` shows the same.
- A changed setting, or a changed default, makes the trace out of date.
- Only `ptrace_gc` (under any filename) reads them. A case that sets none
  gets no file, as for JOREK's own programs.

```
==== qa2.1_g2.3/eta1e-3_RE (./exe/ptrace_gc) ====
  steps 3000..3400 (3 restart(s))
  settings (ptrace_settings.nml in the trace folder):
    field_mode      = evolving   (default)
    dt              = 1e-10   (default)
    snapshot_step   = from n_snapshots   (default)
    n_snapshots     = about 100, at round times   (default)
    initialiser     = current_pdf_simple
    n_markers       = 1000
    E_kin_eV        = 10 MeV
    ...
```

**Diagnostics files are repacked when a trace ends.** JOREK writes
`ptrace_diag.h5` about 50000/n_markers times bigger than its data (see
`util --func compress_traces`). Once the program has exited -- after
`--run_i`, or when `ptrace` concludes a queued job -- ashen repacks it to
the size of its data, losslessly, and says so in a `note:`. The file still
grows to its full size *while* the trace runs, so the quota needs that
room until then.

**Stopping a trace early.** Once the field perturbation has saturated and
the markers have stopped leaving, tracing on costs time and disk for
nothing. Two rules end a trace before its end step, with every output
written as usual and a `note:` from `ptrace` saying why:

- **Every marker is off the grid.** Nothing is left to push. Always on.
- **`ptrace_stop_when_stalled = true`**: the loss rate -- markers leaving
  per second, over the last `ptrace_stall_window` -- has fallen to
  `ptrace_stall_rate_fraction` (5 %) of the highest it has been.

The stall rule is only looked at once `ptrace_stall_min_lost` (10 %) of
the markers has left **or** `ptrace_stall_min_time` (50 %) of the trace
has passed, whichever comes first, and never while no marker has left at
all.

- **What "left" means.** Off the grid -- or, in a run prepared with
  `extend_bnd`, outside the plasma boundary (`original_bnd.dat`, which
  ashen writes into the trace folder as `ptrace_boundary.dat`). That is
  what the plots call escaped. Once out, a marker counts as gone for good.
- **It cannot see the field.** It cannot tell losses that are over from
  losses that have paused. A little early loss, a quiet gap, and the main
  loss after half-time: at half-time it finds the rate stalled and stops,
  missing the main loss. If a case's losses come late, raise
  `ptrace_stall_min_time` past where they start (1 = no time gate), or
  leave the rule off for that case.
- **A slow tail keeps it going.** A loss that carries on at a tenth of its
  peak is above the 5 % mark; the trace runs on until it drops below.
- **Off by default.** The rule changes how much of start..end a trace
  covers, so it is per case, like any key (`[defaults]` to share it).
- **It changes no marker's path.** The rules are looked at only where the
  trace stops anyway, every `diag_step` and snapshot.
- **The plots** label such a trace `stopped early, losses stalled: 62 % of
  the way to ptrace_end_step 3400` rather than unfinished.

A binary built before this change reads `ptrace_params.nml` and
`ptrace_overrides.nml` instead and stops at once, finding neither: rebuild
it from `fortran/ptrace_gc.f90`.

**Initialisers.** `initialiser` in `&ptrace` chooses how the markers are
placed:

| `initialiser` | markers |
|---|---|
| `'markers'` (default) | one at each listed `R0`, `Z0`, `phi0`, each with its own `E_kin_eV`, `cos_pitch`, `charge` |
| `'current_pdf_simple'` | `n_markers` drawn with the toroidal current density of step `ptrace_pdf_step` (default `ptrace_start_step`) as their pdf, all at `E_kin_eV(1)`, `cos_pitch(1)`, `charge(1)` |

`current_pdf_simple` samples the n = 0 (axisymmetric) current profile of
one restart: JOREK's `zj`, which is R·j_phi, so particles per unit R-Z area
follow the current in each volume. Which restart is `ptrace_pdf_step` in
`cases.toml` -- any step of the run, e.g. the current just before a
disruption while tracing from a later step; ashen links it into the ptrace
folder as `jorek_pdf.h5`, and `ptrace.log` names the step it used. Only the
current along the net plasma current counts; `ptrace.log` says what
fraction runs against it and gets no markers. Each grid element is split
into `pdf_n_sub` × `pdf_n_sub` cells (default 4), markers are drawn from that
table -- uniform in the element's (s, t) within a cell, uniform in phi -- so
it always finishes, unlike re_gc's rejection sampling. `seed` (default 1)
makes it repeatable. Up to 100000 markers.

It writes `ptrace_diag.h5` (energy, mu, psi_N, p_phi, lost, R, Z, phi every
`diag_step`), `part_restart_s<step>_t<time>.h5` every `snapshot_step` (the
JOREK step of the closest restart, and the time in seconds, e.g.
`part_restart_s003200_t2.500000E-03.h5`) and
`part_restart.h5` at the end -- so `plot --diag particles` shows the
distribution evolve. A marker that leaves the grid is flagged lost and the
rest carry on. With `hold_last_field = .false.`, a `t_span` > 0 that runs
past the last restart it sees (`ptrace_end_step`) stops at that restart's
time with every output written -- JOREK's reader on its own would abort
with nothing written -- and `bin/ptrace` prints a `note:` saying how much
of `t_span` was traced. Keep `restart_index = 0`: ashen links the restarts from
index 0, and `jorek_restart.h5` to the start restart for
`field_mode = 'static'`.

**It has never been compiled** -- this repository is developed without a
Fortran compiler -- so expect the first build to need small fixes. Build it
like the others: copy `fortran/ptrace_gc.f90` into a JOREK checkout's
`particles/examples/`, `make ptrace_gc` with the run's `MODEL`, and copy the
binary to where `ptrace_exe` points. JOREK itself is never modified by ashen.

**Where its time goes.** Almost all of it is spent in JOREK's RK4
pusher: four field evaluations and element searches per marker per `dt`.
Markers are shared round-robin between MPI ranks, and each rank's markers
are spread dynamically over its OpenMP threads, so lost markers leave no
thread idle. Neither split changes any marker's path. The next biggest
cost is every `diag_step`: `ptrace_diag.h5` gathers every marker to rank 0,
and JOREK's diagnostics writer searches the whole grid for the magnetic
axis and X-point, each time. The two settings that make a trace cheaper
also change its results, so ashen leaves them to you:
- a longer `diag_step` gives coarser exit times and positions;
- a longer `dt` gives less accurate orbits. Check convergence by halving it.

### Plotting particle positions

`plot --diag particles` draws the particle files in a case's ptrace folder
(`part_restart*.h5`, sorted by the time stored in each) on the R-Z plane.
`particles.png` is the last snapshot: where the particles ended up.
`--animate` adds `particles.gif`, with every snapshot as a frame, all on the
same R and Z limits:

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particles            # particles.png: the last snapshot
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particles --animate  # + particles.gif: all of them
```

Each panel or frame shows the particles at that time in red (`ptrace_particle_color`,
any matplotlib colour) over the first
snapshot's in light grey, so drift away from the start reads in any single
panel; lost particles (grid element <= 0) are black crosses where they left
the grid. Each panel's title gives the time and how many of all the
particles have escaped so far, as `XX/XX escaped` -- lost from the grid, or (with
`ptrace_original_boundary`) out of the plasma boundary. Particles at every
toroidal angle are projected onto the one R-Z plane. The PNG has a caption saying what the colours mean; the GIF
doesn't, and plays in about ten seconds however many frames it has (2 to
20 a second). Figures are written into the ptrace folder, next to the files
they draw.

**The view is framed on the plasma boundary**, not on the particles, so
a few particles far away don't shrink the plasma to a dot; anything outside
the view is simply not shown. The limits are the boundary's bounding box,
grown about its centre:

- by 25 % for a run prepared with `extend_bnd`. The boundary is then
  `original_bnd.dat`, and the grid reaches beyond it.
- by 10 % otherwise. The boundary is then `in_bnd`'s, or the namelist's if
  there is no `in_bnd`.

Without any of those files the plot fits everything drawn, and says so.

**How many frames you get is up to the program.**
`re_gc_current_density_initialisation` writes `part_restart<time>.h5`
every `write_step` (1e-4 s) and `part_restart.h5` at the end -- but its
run is only 1e-5 s, so out of the box that is two snapshots, start and
end. More needs a smaller `write_step` in the program itself.

**Poincare overlay.** With `ptrace_poincare = true`, each panel also shows
the Poincare punctures `analyse --diag poincare` cached, drawn a little
faint underneath the particles, from the traced restart closest in time to
the snapshot -- the step in a `ptrace_gc` snapshot's name when that step has
a cache, otherwise the nearest cached step by zeroD time. The step is in
each panel's title. So for evolving fields, gather Poincare at the steps you
traced through: put them in the case's `steps` (or a `[cases.NAME.poincare]`
`steps`) and run `analyse --case X --diag poincare`.
Two keys choose what to draw, and either turns the overlay on by itself:

```toml
ptrace_poincare_psi_n   = [0.5, 0.9]   # these lines only (psi_n_in units, list or {start, stop, n})
ptrace_poincare_n_turns = 200          # at most 200 punctures per line
```

The lines have to be in the cache already: a `ptrace_poincare_psi_n` value
that isn't is reported with the ones that are. `--point-size` (or
`poincare_point_size`) sets the puncture size. The punctures are one
toroidal plane (the case's `phi_start`); the particles are every phi.

**Original boundary.** For a run prepared with `extend_bnd`,
`ptrace_original_boundary = true` draws the plasma boundary from before the
extension (`original_bnd.dat`) as a magenta dashed line and treats it as
where the plasma ends: a particle that leaves it is **no longer tracked**.
From then on it is drawn where it first left, as a magenta cross, counted in
the panel title's `XX/XX escaped` -- even if it later wanders back in or
leaves the grid. When it left is taken from the program's diagnostics file
(`ptrace_diag.h5`, every `diag_step`) when there is one for the same
particles, else from the snapshots themselves, which is only as fine as
their spacing.

**Clipped to the traced steps.** Both particle plots (`particles` and
`particle_exits`) show only what happened between the times of
`ptrace_start_step` and `ptrace_end_step` -- a trace can run past the end
step (`t_span`, `hold_last_field`), and anything after it is left out, with
a note: later snapshots aren't drawn, and a particle that only exits after
the end step doesn't count. The times come from `ptrace_gc`'s restart table
in `ptrace.log`, else from an existing zeroD cache; without either, the
plots aren't clipped and say so.

A case without `ptrace_exe` is skipped silently in a default (no `--diag`)
run, and with a note under an explicit `--diag particles`.

### Where particles leave the plasma

`plot --diag particle_exits` is the particle counterpart of `theta_hist`:
histograms of the poloidal angle theta and the toroidal angle phi at which
each traced particle first goes past a chosen psi_n, side by side, as a
fraction of the particles that exit. Read from the program's diagnostics
file (`ptrace_diag.h5` for `ptrace_gc`), written to `particle_exits.png` in
the ptrace folder:

```toml
ptrace_exit_psi_n = 1.0    # the psi_n that counts as leaving (default 1)
ptrace_exit_bins  = 72     # bins over each of theta and phi
```

Both can be set for one run from the command line, under the key's own
name: `--ptrace-exit-psi-n` (the older `--exit-psi-n` still works) and
`--ptrace-exit-bins`, which override every selected case's value
(`--ptrace_exit_bins` with underscores works too).

**Several cases on one figure.** `--compare` draws the exit histograms of
every case it selects on the same theta and phi axes, one colour each, as
`figures/<name>_particle_exits.png`. Each case's angles are computed exactly
as its own figure computes them -- its own `ptrace_exit_psi_n`,
`ptrace_initial_psi_n_range`, trace window and boundary setting -- and each
is a fraction of that case's own exits. The legend gives each case's exits
out of its particles. A case without a trace is skipped with the reason.
The bins are `--ptrace-exit-bins`, else the cases' `ptrace_exit_bins` (the
first case's, with a note, if they differ); cases with different
thresholds are also noted, and `--ptrace-exit-psi-n` puts them all at one.

```bash
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta1e-3, qa2.1_g2.8/eta1e-4' --diag particle_exits
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta*' --diag particle_exits --ptrace-exit-bins 36
python ~/ashen/bin/plot --compare 'qa2.1_g2.8/eta1e-3, qa2.1_g2.8/eta1e-4' --diag particle_exits --color 'red, green'
```

`--color` (or `--colors`) picks the cases' colours, comma-separated, one
per case in the order the comparison lists them -- any matplotlib colour
(`red`, `tab:blue`, `#ff8800`). A case that is skipped takes its colour
with it, so the others keep theirs. A count that doesn't match the cases
is reported and the figure skipped; an invalid colour, or `--color`
without `--compare`, is an error. Unset, the colours are matplotlib's
tab10 (blue, orange, green, ...).

**Only the markers that started in a psi_n range.**
`ptrace_initial_psi_n_range = [min, max]` restricts both this plot and
`particle_wetted` to the markers whose psi_n at the first diagnostics time
was inside the range (ends included) -- where they started, whatever they
did afterwards. For example, to see where the markers from the edge go:

```toml
ptrace_initial_psi_n_range = [0.8, 1.0]
```

- psi_n is the tracer's own, as for `ptrace_exit_psi_n`: JOREK's
  (psi - psi_axis)/(psi_limit - psi_axis), not scaled by `real_psi_edge`.
  In a run with an extended boundary, psi_n = 1 is the edge of the extended
  grid, not the original plasma boundary.
- The caption, the printed line and the wetted JSON say how many markers
  the range kept (`markers starting at psi_n 0.8 to 1: 312 of 999`).
- A range's results are written beside the all-marker ones, under names
  that carry it: `particle_exits_psi0.8-1.png`, `particle_wetted_psi0.8-1.png`
  and `.json`. So several ranges can be kept and compared.
- A range no marker started in is skipped, with the psi_n the markers do
  start at.
- Unset, every marker counts, as before.

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_exits
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_exits --ptrace-exit-psi-n 0.95
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_exits --animate  # + particle_exits.gif
```

`--animate` (or the case's `animate = true`) also writes
`particle_exits.gif`: the histograms filling in over the trace, 40 frames
from its start to its end, each counting the exits up to that time. Bars
are fractions of all the exits, on the final histogram's scale -- drawn as
a grey outline -- so they grow into it.

- **Units.** The threshold is psi_n as JOREK's particle diagnostics compute it,
  `(psi - psi_axis)/(psi_limit - psi_axis)`, where `psi_limit` is the X-point's
  psi. It is **not** rescaled by `real_psi_edge` the way `theta_target_psi` is.
  With no X-point, `psi_limit` is 0 and JOREK logs a warning in `ptrace.log`.
- **With `ptrace_original_boundary = true`**, leaving that boundary is an exit
  too, and a particle exits at whichever of the boundary or the ψ_N
  threshold it reaches first. The caption counts how many exited each way;
  a large `--ptrace-exit-psi-n` makes the boundary the only criterion.
- **Leaving the grid first.** A particle that leaves the grid before any
  diagnostics time shows it past the threshold still counts as an exit. Its
  angles are taken from its last position on the grid, and the caption says
  how many exits did this.
- **Resolution.** Exits are only as fine as `diag_step`.
- **Excluded particles.** A particle that is off the grid from the start is
  not counted.
- **Theta.** A rebuilt `ptrace_gc` writes theta about the moving magnetic
  axis. Older `ptrace_diag.h5` files have no theta, so it is computed from R
  and Z about the axis the run's log gives first.
- **Which file.** Whichever particle diagnostics file is in the ptrace folder
  -- `ptrace_diag.h5`, `part_diag.h5` (re_gc) or `diag.h5` (ex6/ex7) -- is
  read, whatever `ptrace_exe` is called, so a `ptrace_gc` built as
  `ptrace_gc_refluid_fixed_T_rho` plots the same. It must hold psi_n, R, Z,
  phi and lost.

### Plotting a trace that has not finished

`particle_exits`, `particle_wetted` and `particle_loss` plot whatever a
trace has written, so one that is still running, ran out of time or was
killed can be looked at as far as it got. Nothing extra is needed: run the
plot as usual.

- The plot says how far the trace got, on the terminal and in the caption:
  `trace unfinished: 45 % of the way to ptrace_end_step 3400` (or to the
  last restart it was given, without a `ptrace_end_step`). The wetted JSON
  records it as `trace_fraction`, `null` for a trace that reached its end.
- A trace stopped *while writing* a diagnostics row leaves that row in
  some datasets only. It is left out, with a note; every earlier row is
  used. A file cut off so badly that it cannot be opened at all cannot be
  recovered: retrace.
- Numbers from an unfinished trace are not comparable with a finished
  one's: fewer particles have reached the wall. The duration in the
  caption says what they cover.

### Where the lost particles started

`plot --diag particle_loss` is the connection-length map with particle loss
as its colour: time along x, the psi_n each particle *started* at along y,
and the colour the fraction of the particles from that psi_n that have left
by that time. Written into the ptrace folder as `particle_loss.png`.

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_loss
```

- **Lost** means what `particle_exits` counts as exited: past
  `ptrace_exit_psi_n` (or `--ptrace-exit-psi-n`), outside the original boundary
  under `ptrace_original_boundary`, or off the grid. A particle off the
  grid from the start is not counted. The fraction is cumulative, so each
  row only ever rises.
- **Made to be read beside the connection-length map** (`LCTT_*.png`). The
  time axis is the same simulation time in microseconds, and the colours
  mean the same: green where field lines are short and particles leave, red
  where field lines are long and particles stay. Black is no data -- no
  particle started at that psi_n.
- **The y axes are not the same psi_n.** This one is the tracer's psi_n,
  as for `ptrace_exit_psi_n`; the connection-length map's is `psi_n_in`,
  scaled by `real_psi_edge`. In a run with an extended boundary the two
  differ by that factor.
- **The panel on the right** is how many particles started in each bin. A
  bin with a handful moves in big steps: 4 particles can only show 0, 25,
  50, 75 or 100 %.
- `ptrace_loss_bins` (default 40) sets the psi_n bins, from 0 to the
  outermost start. With `ptrace_initial_psi_n_range` they span that range
  instead, and the file is `particle_loss_psi<min>-<max>.png`.
- Long traces are thinned to 400 times across, evenly.

### How much wall the particles wet

`plot --diag particle_wetted` measures how widely the escaping particles
spread over the wall -- the plasma boundary before `extend_bnd`
(`original_bnd.dat`), so it needs a run prepared with it:

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_wetted
```

Each hit is placed on the wall by its arc length l (from the outboard
midplane, counter-clockwise) and phi -- not by geometric theta, whose equal
steps cover unequal lengths of wall. The crossing is interpolated between
the last diagnostics row inside and the first outside, so it is finer than
`diag_step`; a particle that leaves the grid first is put at the nearest
wall point. Four numbers, each with a bootstrap error bar:

| | what it is |
|---|---|
| `f_pol` | fraction of the wall's poloidal extent wetted, over all phi |
| `f_tor` | fraction of the torus wetted, over all l |
| `f_tot` | fraction of the wall's area wetted, over (l, phi) cells -- also in m² |
| `s` | `f_tot / (f_pol * f_tor)`: 1 for a separable footprint (same poloidal pattern at every phi), well below 1 for a helical stripe, which can reach every angle while wetting little |

Each fraction is a participation ratio, `(Σn)² / Σ(n²/A)` over the cells
(area A, hits n) divided by the wall's area: the area the hits would cover
spread evenly at their mean density -- total load over peak load, but
using every cell rather than the single peak, so steadier with few markers.
Areas are true wall areas, `R dl dphi`, so an outboard cell counts for more
than an inboard one.

**The peak.** The participation ratio averages the peak away; two more
measures keep it, in the JSON and as scan-map quantities with bootstrap
errors:

| | what it is |
|---|---|
| `peak_density` | the map's maximum: the densest cell's share of all hits per m² [1/m²] |
| `peaking` | `peak_density × area`: the peak over the hit-weighted mean density `1/area`. 1 when the hits spread evenly over the area they wet; larger as a few cells take more than their share -- a heat load's peaking factor |

Both are noisier than the fractions. With few hits the peak is set by one
or two hits in one cell -- an inboard cell first, as it is smaller -- so it
is **biased high**, the mirror of `f_tot` being biased low; even perfectly
even wetting gives `peaking` a little above 1 (about 3 standard deviations
of a cell's counting noise, `1/sqrt(hits per cell)`, for 36 x 36 cells).
And it depends on the bins: halving them roughly halves the peak of a
narrow stripe, so compare `peak_density` only at the same
`ptrace_wetted_bins`. `peaking` is steadier against both.

**Averaging the peak over the densest part of the wall.**
`peak_fraction = x` makes `peak_density` (and so `peaking`)
the mean hit density over the densest `x` of the wall's **area** rather
than the single densest cell: the cells are taken densest first until
that area is filled, the last one in part. It is a fraction of area, not
of cells, because cells differ in area (inboard ones are smaller), so it
means the same thing whatever the bins.

```toml
peak_fraction = 0.05    # the densest 5 % of the wall; 0 (default): the densest cell
```

`--peak-fraction X` overrides it for one run, for the
figure's JSON and the scan map alike. It averages most of the single
cell's noise and high bias away, and depends far less on the bins; pick
`x` well above one cell's share of the wall (1/(n_l·n_phi), 0.08 % for
36 x 36) and below the wetted fraction `f_tot`, or it averages in dry
wall. At 1 it is the wall's mean, `1/wall area`, and `peaking` is `f_tot`.
The value used is in the JSON, as `peak_fraction`.

**How many hits the peak rests on.** `peak_hits` is the number of hits in
the busiest cell -- or, with `peak_fraction` set, the mean hits per cell
over the busiest cells filling that share of the wall (each weighted by
the area it adds, the last in part). It is in the JSON and a scan-map
quantity, without an error bar. It is a statistics check, not a load: it
grows with the number of markers and ignores cell area (the busiest cell
need not be the densest), so compare it only between cases traced with the
same markers and bins. A `peak_hits` of a few means `peak_density` is
mostly noise.

The map's colour is a hit density in 1/m^2: the share of all hits in a
cell, divided by the cell's area. It integrates to 1 over the wall, so it
is not bounded by 1 -- a cell of 0.016 m^2 holding 2 % of the hits shows
1.3 -- and even wetting would be 1 / (wall area) everywhere.
`ptrace_wetted_density_range = [min, max]` fixes the colour scale (default:
the data's own range), e.g. to compare cases; cells above `max` take the
top colour.

**Counts instead of fractions.** `--ptrace-wetted-counts` (or the older
`--wetted-counts`) on the command line, or
`ptrace_wetted_counts = true` in the case, draws numbers of particles: the
map shows how many hit each cell, the profiles how many hit each bin. It is
written as `particle_wetted_counts.png`, beside the fraction version, and
the numbers in the JSON are the same either way. Counts per cell are not
divided by the cell's area, so for the same density a smaller inboard cell
shows fewer -- but they show directly how many hits each cell rests on.
Its colour scale is set apart from the density map's, by
`ptrace_wetted_count_range = [min, max]` in particles per cell (default:
the data's own range); `ptrace_wetted_density_range` doesn't touch it.

**Colour map.** `ptrace_wetted_cmap` sets the map's colour map, for the
density and the counts version alike: any matplotlib name (default
`"viridis"`; `"hot"` for the look of an IR camera image; `"_r"` reverses
one, `"inferno_r"`). `--ptrace-wetted-cmap NAME` overrides it for one run.
A name matplotlib doesn't know is an error, in cases.toml and on the
command line.

```bash
python ~/ashen/bin/plot --case "qa2.1_g2.3/eta1e-3_RE" --diag particle_wetted --ptrace-wetted-cmap hot
```

**The map alone.** `ptrace_wetted_profiles = false` leaves out the
toroidal and poloidal profiles above and beside the map, leaving the map
and its colourbar. `--no-ptrace-wetted-profiles` does the same for one
run, and `--ptrace-wetted-profiles` puts them back over a case's `false`.
The numbers and the JSON are the same either way.

**Cells no particle hit** are left white -- the background -- whatever the
colour map. `ptrace_wetted_empty_color` gives them a colour of their own,
any matplotlib colour (`"black"`, `"#202020"`, `"0.8"` for a grey):
black under `hot` makes the map look like a camera frame, while a colour
the map doesn't use keeps "no hits" apart from "few hits".
`--ptrace-wetted-empty-color COLOR` overrides it for one run.

**Part of a colour map.** `ptrace_wetted_cmap_range = [lo, hi]` uses only
that part of the colour map, fractions 0 to 1 of its length, stretched
over the whole colourbar. `hot` runs black, red, yellow, white; `[0, 0.9]`
of it ends in light yellow instead of white (`[0, 0.85]` a stronger
yellow, `[0, 0.75]` pure yellow). It only changes which colours are used:
the colourbar's numbers, and `ptrace_wetted_density_range`, are as before.
`--ptrace-wetted-cmap-range LO HI` overrides it for one run.

```toml
ptrace_wetted_cmap       = "hot"
ptrace_wetted_cmap_range = [0, 0.9]
ptrace_wetted_empty_color = "black"
```

**Replotting is cached.** Where each particle hit the wall is kept in
`particle_wetted_cache.npz` in the ptrace folder, so a second run of
`--diag particle_wetted` neither reads the diagnostics file nor finds the
hits again: changing the bins, colour ranges, counts or
`ptrace_initial_psi_n_range` just redraws. The cache is used only while
the diagnostics file (its name, size and modification time),
`original_bnd.dat` and the `ptrace_start_step..ptrace_end_step` (or
`ptrace_wetted_end_step`) times are what it was made from; otherwise -- a trace still running, retraced,
repacked -- it is recomputed and overwritten. Delete it to force that.

`ptrace_wetted_bins = [n_l, n_phi]` (default `[36, 36]`, or one number for
both) sets the cells. The 2D `f_tot` needs many more hits than cells to be
trusted -- use thousands of markers (`ptrace_initialiser = "current_pdf_simple"`)
-- while `f_pol` and `f_tor` settle with far fewer; halving the bins and
seeing the numbers barely move is a quick check. The figure,
`particle_wetted.png`, is the hit density on (phi, l) with the toroidal and
poloidal profiles alongside; the numbers also go to `particle_wetted.json`
in the ptrace folder. Like the other particle plots it is clipped to
`ptrace_start_step..ptrace_end_step`.

**Hits up to an earlier step.** `ptrace_wetted_end_step = STEP` counts
only the hits up to that restart step's time, instead of to
`ptrace_end_step`'s. It is plot-time only: it isn't part of the trace's
fingerprint, so setting or changing it never makes `ptrace --run` retrace
(changing `ptrace_end_step` would). The figure and numbers are written as
`particle_wetted_end<STEP>.png`/`.json`, beside the whole-trace ones, and
the caption says `hits up to step STEP, t = ... ms`. The scan-map wetted
quantities (`f_tot`, `area`, ...) use the same cut.
`--ptrace-wetted-end-step STEP` (or `--wetted-end-step`) overrides it for
one run, on every case plotted.

```toml
ptrace_wetted_end_step = 3400
```

- The step's time comes from `ptrace.log`'s restart table, else the zeroD
  cache. A step with neither is skipped with a note, not drawn over the
  whole trace: give it a restart the trace was given, or gather zeroD.
- It must be after `ptrace_start_step` and no later than `ptrace_end_step`
  (`cases.toml` refuses either; the flag skips the case with a note).
- The cut falls on a restart's time, so pick a step the run wrote.

The caption, the printed line and the JSON also say how much of the trace
the hits were collected over (`over 123 µs of trace`; in the JSON
`duration_microseconds`, with `t_start`, `t_end` and `duration` in
seconds). That is the span of the diagnostics times used, after the
clipping -- so for a trace still running, or cut short, it is how far the
data got, not how far it was meant to go. More particles reach the wall
the longer the trace, so compare numbers taken over like spans.

With `diag_step` much above the RK4
`dt`, the exit positions are still interpolated rather than exact -- a
10 MeV electron covers about 3 m per 10 ns, mostly toroidally.

## Housekeeping: `util`

`bin/util` runs one housekeeping function over the runs in `cases.toml`,
chosen with `--func`. Like `analyse` and `plot`, it runs from the folder
holding `cases.toml` and takes `--case` (names, patterns, folders).

```bash
python ~/ashen/bin/util --func trace_organize --dry-run   # what it would do
python ~/ashen/bin/util --func trace_organize             # do it
python ~/ashen/bin/util --func trace_organize --case 'qa2.1*'
```

**`trace_organize`** tidies every trace folder under each run:

- **Removes leftover restart links** (`jorek*.h5`) from trace folders.
  ashen links the restarts in while a trace runs and removes them after,
  but an interrupted trace, a failed staging or an unconcluded queued job
  leaves them behind. They are the program's input, never a result. A link
  frees no space; a *copy* frees its size, and the summary says how much.
  The run's own restarts are never touched.
- **Moves traces from older layouts** to where the plots look now,
  `<run>/ptrace/<exe>/E<eV>eV_n<markers>/`:
  - `<run>/trace/<exe>/`, from before "trace" became "ptrace". Its files
    take today's names: `trace.log` -> `ptrace.log`, `trace_meta.json` ->
    `ptrace_meta.json`, `trace_diag.h5` -> `ptrace_diag.h5`.
  - a trace loose in `<run>/ptrace/<exe>/`, from before traces got a folder
    per energy and marker count.

  The folder name comes from the trace's **own** settings files
  (`ptrace_settings.nml`; or `ptrace_overrides.nml` over
  `ptrace_params.nml`; or `trace_params.nml`), so it names what that trace
  ran with, whatever `cases.toml` says now. A program without settings
  (re_gc, ex6/ex7) goes to `<run>/ptrace/<exe>/` itself.

It leaves alone, saying why:

- a folder whose queued job may still be running (it asks SLURM, as
  `ptrace` does);
- a `ptrace_gc` trace whose settings files do not give its energy and
  marker count -- move that one by hand;
- a trace whose new place already holds another trace. Nothing is
  overwritten.

**`downsample_restarts`** deletes restart files to give back disk space:
it keeps the restarts whose step is a multiple of `--every`, so a run that
saved every 20 steps can be cut to every 40.

```bash
python ~/ashen/bin/util --func downsample_restarts --every 40           # what it would delete
python ~/ashen/bin/util --func downsample_restarts --every 40 --apply   # delete
```

- **Deleted restarts cannot be recovered**, so without `--apply` it only
  says what it would delete and how much space that frees.
- **Always kept**, multiple or not: every step the case uses in
  `cases.toml` (its `steps`, each diag's own steps, `ptrace_start_step`,
  `ptrace_end_step`, `ptrace_pdf_step`), the run's first restart and its
  last (the one to continue from). It lists what it kept and why.
- Only files named exactly `jorek<5 or 6 digits>.h5` are touched;
  `jorek_restart.h5` and everything else stay.
- A case whose `steps` asks for every restart (`steps = {}`, or `{ step =
  20 }` on a run saved every 20) keeps them all. Change `steps` first.
- Gathered caches (zeroD, Poincare, four) for deleted steps stay. A trace
  over the run's restarts changes when its restarts do, so it shows as
  out of date; its existing outputs still plot.

**`delete_figures`** deletes the figures `plot` drew for each run, to free
disk space. `plot` draws them again from the gathered data whenever you
want them back (`plot --case X`, or with `--diag` for just some).

```bash
python ~/ashen/bin/util --func delete_figures                  # what it would delete, and the space
python ~/ashen/bin/util --func delete_figures --apply          # delete
python ~/ashen/bin/util --func delete_figures --case 'qa2.1*' --apply
```

- **Deleted:** `.png` and `.gif` files where `plot` writes them --
  `poinc_dir/`, `four_dir/`, `profiles/` -- and in each trace folder the
  `particles`, `particle_exits*`, `particle_wetted*` and `particle_loss*`
  figures.
- **Kept:** every cache and trace output (`.h5`, `.dat`, `.json`, ...), any
  other image in a trace folder, and anything linked rather than a file.
- **Not touched:** comparison figures in the campaign's `figures/`, which
  belong to no one run.
- Like `downsample_restarts`, it only says what it would delete and how
  much space that frees until given `--apply`.

**`compress_traces`** repacks the particle diagnostics files of traces
made before ashen did this itself (below), to the size of their data:

```bash
python ~/ashen/bin/util --func compress_traces            # how much it would free
python ~/ashen/bin/util --func compress_traces --apply    # repack
```

JOREK's diagnostics writer chunks every dataset 50000 particles x 1 time,
uncompressed, and HDF5 stores each chunk at full size: every diagnostics
row takes the room of 50000 particles however many are traced. A
`ptrace_gc` trace writes 2.8 MB a row, so 120 us at `diag_step = 1e-8` is
about 34 GB -- with 1000 markers, ~50 times its data. Repacked, that file
is well under 1 GB.

- **Lossless.** The new file is written beside the old one, read back and
  checked against what was read from the original (a hash of every block
  of values), and only then put in its place; on any failure the original
  stays. The plots read the repacked file exactly as before.
- **Every layout:** `ptrace_diag.h5`, `part_diag.h5`, `diag.h5`, and the
  oldest `trace_diag.h5`.
- **Left alone:** a file already compressed, one whose queued job may be
  running, and one written to in the last ten minutes (its trace may still
  be running and appending to it).
- It reads the whole file to repack it -- once, padding included -- and
  compresses on up to 8 cores, so a 34 GB file takes a minute or two.

**`archive_logs`** files every JOREK job's log in each run folder:
`log`, and SLURM's `<jobname>.<jobid>.out` copies (each batch job's
stdout, the same text as its `log`). Each is kept once in `logs/`,
gzipped, named by its steps and ending (see "Where the history is kept").
Once a `.out` is kept it is deleted:

```bash
python ~/ashen/bin/util --func archive_logs            # what it would keep and free
python ~/ashen/bin/util --func archive_logs --apply
```

- `log` itself stays: ashen reads it, and the next launch replaces it.
- A `.out` written to in the last ten minutes is copied but not deleted,
  because its job may still be running. The same goes for `.err` files,
  `trace*.out`, and any `.out` that is not a JOREK main-run log.

**`tstep_harvest`** reads each run's kept logs into `tstep_history.json.gz`
(see "Choosing the time step") and prints one line per job: steps, time,
time step, iteration range and ending. It writes only that file.

```bash
python ~/ashen/bin/util --func tstep_harvest
```

## Simulation time at a restart step

`bin/timestep` is a one-off lookup, not a `cases.toml`-driven gather: run it
from inside a prepared run folder to see one or two restart steps' simulation
time, in both SI seconds and JOREK's own code units:

```bash
cd Columbia/NL_kinks/qa2.1_g2.3/eta1e-3_RE
python ~/ashen/bin/timestep 3000
# step 3000: t = 1.234500e-04 s (SI), t = 5.678900e+02 (JOREK units)

python ~/ashen/bin/timestep 3000 3200
# step 3000: t = 1.234500e-04 s (SI), t = 5.678900e+02 (JOREK units)
# step 3200: t = 1.334500e-04 s (SI), t = 6.123400e+02 (JOREK units)
# Δt (step 3000 -> 3200): 1.000000e-05 s (SI), 4.445000e+01 (JOREK units)
#   = 5.000000e-08 s/step (SI), 2.222500e-01 /step (JOREK units), over 200 steps
```

Always re-runs `jorek2_postproc`'s `zeroD_quantities` (once per unit system,
via `si-units`/`jorek-units`) rather than trusting an existing zeroD cache,
since that cache (from `analyse --diag zerod`) is SI-only and this tool's
whole point is the JOREK-unit side. `--namelist` picks which namelist to read
(default `in_main`).

## Layout

```
bin/            entry-point shims; the only place sys.path is touched
src/ashen/
  config.py     site.toml discovery and path resolution
  namelist.py   Fortran namelist reading and editing
  paths.py      run-folder conventions (derived filenames)
  padding.py    restart-step padding: every 5- vs 6-digit decision
  physics.py    constants used on the JOREK path
  castor_io.py  shared CASTOR3D two-column file parser
  boundary.py   plasma boundary geometry, psi-grid extension
  profiles.py   CASTOR3D -> JOREK profile translation
  current_profile.py  current density -> JOREK's FFprime, r/a -> psi_N; q0/l_i/q_edge profiles
  viewer.py     notebook views of a run folder
  case_notebook.py  the case_viewer.ipynb run_jorek puts in each run folder
  scan.py       scan files: several run folders from one base shotfile
  demo.py       a made-up campaign for trying the viewer (notebooks/case_viewer_demo.ipynb)
  shotfile.py   ShotParams dataclass + validating loader
  fs.py         copy/symlink helpers used when populating a run folder
  runner.py     prepare_run() + submit_*() -- what bin/run_jorek drives
  postproc.py   jorek2_postproc control scripts + output parsers
  jorek2.py     shared stage/run/collect runner for jorek2_* tools
  diagnostics/  poincare.py + poincare_cache.py, profiles.py,
                connection_length.py, timestep.py -- pure math, no matplotlib
  logfile.py    scalar extraction from a JOREK log (R_axis, etc.)
  plotting/     poincare.py, connection_length.py, colors.py, style
  cases.py      cases.toml loader for bin/analyse, bin/plot and bin/ptrace
  particle_programs.py  the JOREK particle programs bin/ptrace wraps
  tracing.py    stage and run a case's ptrace
  cli/          argument handling, importable for testing
tests/
  unit/         run anywhere, no JOREK needed
  golden/       reference run-folder outputs, captured from the real HPC script
  fixtures/     vendored CASTOR3D inputs
```

**`KNOWN_ISSUES.md`** tracks physics-affecting behaviour found during the port
and deliberately left unfixed pending George's judgement -- read it before
touching `profiles.py`.

## Status

Phases 1-4 are built. `run_jorek` prepares and submits runs end-to-end;
`analyse` gathers and caches zeroD/Poincare/profile/jorek2_four/q-profile data;
`plot` draws Poincare, connection-length, jorek2_four mode-amplitude, and
radial-profile figures from it. **Not yet ported:** the rest of the matplotlib
plotting layer (`plot_field_line_diffusion`, the derived q-profile/`dJ/dr`,
macroscopic-variable traces, stochastic factor -- see `KNOWN_ISSUES.md` #8).
Legacy `Columbia/NL_kinks/analysis.py` still works for those against
Ashen-gathered caches, except the Poincare cache itself, which moved to a new
per-line HDF5 format legacy plotting cannot read (`KNOWN_ISSUES.md` #5).

## Tests

```bash
.venv/Scripts/python.exe -m pytest tests/unit tests/golden -q    # Windows
python -m pytest tests/unit tests/golden -q                      # HPC
```

Unit tests must pass on both Windows and the HPC, so they never follow
symlinks or require JOREK. The golden suite compares `prepare_run`'s output
against a real HPC capture (`tests/golden/reference/`) and skips itself if
that reference hasn't been captured.

## Related code

`Columbia/jorek_RE/` is **vendored upstream** from the ITER JOREK repository
(`ssh://git@git.iter.org/stab/jorek.git`). Never modify it. It ships tooling
worth reaching for rather than reimplementing -- `util/setinput.sh`,
`util/continue_run.sh`, `util/select_restart_files.py`, `util/convert2vtk.sh`.
