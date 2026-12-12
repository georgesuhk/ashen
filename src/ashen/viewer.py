"""Looking at a case from a notebook: profiles, boundaries, equilibrium, diagnostics.

Every view is a ``*_figure`` function that returns a matplotlib Figure from
files already in the run folder, plus a thin ipywidgets wrapper around it
(``profile_tuner``, ``boundary_view``, ``equilibrium_view``, ``four_view``,
``profiles_view``). The figure functions need neither a notebook nor
ipywidgets; the wrappers import ipywidgets when called. ``case_viewer`` is
all the views on one page, and is the one call a run folder's notebook makes:
a view added to it reaches every notebook already written.

Drawing never runs a ``jorek2_*`` tool. Gathering is done only by the
views' own buttons: ``run_analyse`` (analyse for this run) and
``gather_step_caches`` (one step's q-profile and zeroD).

The equilibrium view contours psi on the grid nodes, not on JOREK's Bezier
elements: good for looking, not for measuring.
"""

from __future__ import annotations

import html
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen import current_profile as cur
from ashen.castor_io import load_two_col_data
from ashen.diagnostics import four_cache as fc
from ashen.diagnostics.equilibrium import AchievedQLi, achieved_q_li, li_series
from ashen.diagnostics.four_modes import max_amplitude_series, radial_amplitude_series
from ashen.diagnostics.profiles import read_profile_series
from ashen.diagnostics.qprofile import find_rational_surfaces, read_qprofile
from ashen.diagnostics.re_density import RE_FLUID_FIELDS, has_re_fluid, read_re_density
from ashen.namelist import NamelistError, read_boundary_points, read_field
from ashen.padding import PaddingError, restart_steps
from ashen.paths import RunPaths, read_float
from ashen.physics import ELEMENTARY_CHARGE, MU_0
from ashen.shotfile import ShotfileError, load_shotfile, set_shotfile_values

__all__ = [
    "analyse_command",
    "boundary_figure",
    "boundary_view",
    "case_boundaries",
    "case_viewer",
    "default_four_modes",
    "equilibrium_figure",
    "energies_figure",
    "energies_view",
    "equilibrium_view",
    "folder_name_mismatches",
    "four_figure",
    "four_steps",
    "four_view",
    "four_view_modes",
    "gather_step_caches",
    "grid_boundary",
    "input_profile",
    "plasma_geometry",
    "profile_tuner",
    "profiles_available",
    "profiles_figure",
    "poincare_figure",
    "poincare_steps",
    "poincare_view",
    "profiles_view",
    "re_current_figure",
    "re_current_ratio_figure",
    "re_current_view",
    "re_density_figure",
    "re_density_view",
    "restart_nodes",
    "steps_view",
    "run_analyse",
    "shotfile_qa",
    "starwall_wall",
    "temperature_figure",
    "temperature_inputs",
    "temperature_status",
    "temperature_tuner",
    "tuner_figure",
    "tuner_status",
    "FourData",
    "FourPlot",
    "load_four_data",
]

_FIGURE_DPI = 144   # 1.5 pixels per CSS pixel: sharp on a laptop screen
_BLUE, _GREY, _RED, _INK, _ORANGE = "#2a78d6", "#898781", "#c8442f", "#52514e", "#d98a1f"


# --- reading what is in a run folder -------------------------------------------


def _starwall_array(text: str, name: str) -> list[float]:
    match = re.search(rf"^\s*{name}\s*=\s*(.*)$", text, re.IGNORECASE | re.MULTILINE)
    if not match:
        return []
    values = match.group(1).split("!")[0]
    return [float(v.lower().replace("d", "e")) for v in values.replace(",", " ").split()]


def starwall_wall(path: Path | str, n_points: int = 240) -> np.ndarray | None:
    """(R, Z) of the axisymmetric part of STARWALL's Fourier wall
    (``iwall = 1``: rc_w/rs_w/zc_w/zs_w against m_w, for n_w = 0), or None if
    the file does not describe one."""
    path = Path(path)
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8", errors="replace")
    m_w, n_w = _starwall_array(text, "m_w"), _starwall_array(text, "n_w")
    terms = {k: _starwall_array(text, k) for k in ("rc_w", "rs_w", "zc_w", "zs_w")}
    if not m_w or not terms["rc_w"]:
        return None
    theta = np.linspace(0.0, 2.0 * np.pi, n_points, endpoint=False)
    R, Z = np.zeros_like(theta), np.zeros_like(theta)
    for i, m in enumerate(m_w):
        if i < len(n_w) and n_w[i] != 0:
            continue

        def term(key: str) -> float:
            return terms[key][i] if i < len(terms[key]) else 0.0

        R += term("rc_w") * np.cos(m * theta) + term("rs_w") * np.sin(m * theta)
        Z += term("zc_w") * np.cos(m * theta) + term("zs_w") * np.sin(m * theta)
    return np.column_stack((R, Z))


def grid_boundary(path: Path | str) -> np.ndarray | None:
    """(R, Z) of the boundary nodes of JOREK's grid, from ``boundary.txt``."""
    path = Path(path)
    if not path.is_file():
        return None
    points = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 5 and "." in fields[3]:
            points.append((float(fields[3]), float(fields[4])))
    return np.array(points) if points else None


def case_boundaries(run_dir: Path | str) -> dict[str, np.ndarray]:
    """Every boundary the run folder holds, by name. Missing ones are left out."""
    run_dir = Path(run_dir)
    found: dict[str, np.ndarray] = {}
    if (run_dir / "original_bnd.dat").is_file():
        found["plasma"] = load_two_col_data(run_dir / "original_bnd.dat")
    if (run_dir / "in_bnd").is_file():
        points = read_boundary_points(run_dir / "in_bnd")
        if points:
            found["domain (in_bnd)"] = np.array(points)
    grid = grid_boundary(run_dir / "boundary.txt")
    if grid is not None:
        found["JOREK grid"] = grid
    wall = starwall_wall(run_dir / "input_starwall")
    if wall is not None:
        found["STARWALL wall"] = wall
    return found


def restart_nodes(path: Path | str) -> dict[str, np.ndarray]:
    """R, Z and the axisymmetric node values of psi and zj from a restart."""
    import h5py  # lazy, as elsewhere: the package imports without it

    with h5py.File(path, "r") as f:
        values, x = f["values"][()], f["x"][()]
    return {
        "R": x[0, 0, 0, :], "Z": x[1, 0, 0, :],
        "psi": values[0, 0, 0, :], "zj": values[2, 0, 0, :],
    }


def _paths(run_dir: Path | str) -> RunPaths:
    """RunPaths for a folder that may not have a restart yet (a new run)."""
    try:
        return RunPaths.detect(Path(run_dir))
    except PaddingError:
        return RunPaths(Path(run_dir))


def _real_psi_edge(paths: RunPaths) -> float:
    try:
        return read_float(paths.real_psi_edge)
    except (OSError, ValueError):
        return 1.0


def _step_time_axis(ax, run_dir: Path | str, x_is: str) -> None:
    """The other of step / time along the top of ``ax`` (plotting.step_axis),
    from the run's macroscopic_vars.dat. A run without one keeps its single
    axis: the figure is still worth showing."""
    from ashen.diagnostics.live_data import LIVE_DATA_FILE, read_step_times
    from ashen.plotting.step_axis import add_step_time_axis

    try:
        step_times = read_step_times(Path(run_dir) / LIVE_DATA_FILE)
    except (OSError, ValueError):
        return
    add_step_time_axis(ax, step_times, x_is=x_is)


def _f0(run_dir: Path, site=None) -> float:
    """F0 from the run's own in_eq, else the campaign template's."""
    candidates = [run_dir / "in_eq", run_dir / "in_main"]
    if site is not None:
        candidates.append(site.template / "copy" / "in_eq")
    for path in candidates:
        try:
            return float(read_field(path, "F0", float))
        except (NamelistError, OSError, ValueError, TypeError):
            continue
    raise ShotfileError(
        f"F0 not found in {' or '.join(str(p) for p in candidates)}"
    )


def input_profile(run_dir: Path | str, geometry: cur.PlasmaGeometry) -> cur.QLiProfile | None:
    """The cylinder picture (j, q, l_i) of the FF' profile the run folder
    holds now, ``ffprime_prof.dat``, whatever made it: CASTOR3D, a current
    file or q0/l_i/qa. None if there is no such file, or it carries no
    current. See current_profile.profile_from_ffprime for what the picture
    leaves out."""
    run_dir = Path(run_dir)
    path = run_dir / "ffprime_prof.dat"
    if not path.is_file():
        return None
    try:
        data = np.loadtxt(path)
        edge = _real_psi_edge(_paths(run_dir))
        plasma = data[:, 0] <= edge * (1.0 + 1e-9)
        return cur.profile_from_ffprime(data[plasma, 0] / edge, data[plasma, 1], geometry)
    except (ValueError, IndexError, OSError):
        return None


def _find_site(run_dir: Path):
    """The campaign's site: the nearest site.toml above the run folder (a
    notebook's own folder is rarely inside the campaign), else whatever
    load_site finds from here. None if there is none."""
    from ashen.config import load_site

    for folder in (run_dir, *run_dir.parents):
        if (folder / "site.toml").is_file():
            try:
                return load_site(folder / "site.toml")
            except Exception:
                return None
    try:
        return load_site(None)
    except Exception:
        return None


def plasma_geometry(run_dir: Path | str, site=None, params=None) -> cur.PlasmaGeometry:
    """R0, a, kappa, B0 of the case's plasma: from ``original_bnd.dat``, or
    the shotfile's plasma boundary file before the run folder is prepared."""
    run_dir = Path(run_dir)
    if (run_dir / "original_bnd.dat").is_file():
        bnd = load_two_col_data(run_dir / "original_bnd.dat")
    elif params is not None and params.bnd_method == "file" and params.bnd_file_is_plasma:
        bnd = load_two_col_data(run_dir / params.bnd_file)
    elif params is not None and params.bnd_method == "template" and (
        (run_dir / params.bnd_file).is_file() or site is not None
    ):
        linked = run_dir / params.bnd_file          # the symlink, once prepared
        if linked.is_file():
            bnd = load_two_col_data(linked)
        else:
            from ashen.runner import boundary_template

            bnd = load_two_col_data(boundary_template(site, params.bnd_file))
    else:
        raise ShotfileError(
            f"{run_dir}: no plasma boundary to take R0, a and kappa from "
            "(no original_bnd.dat, and the shotfile names no plasma boundary file); "
            "run run_jorek on the shotfile once first"
        )
    return cur.boundary_geometry(bnd, _f0(run_dir, site))


_REQUESTED = re.compile(
    r"requested:\s*q0\s*=\s*([-\d.eE+]+),\s*l_i\s*=\s*([-\d.eE+]+),\s*(?:qa|q_edge)\s*=\s*([-\d.eE+]+)"
)


def _same(a, b) -> bool:
    return all(abs(x - y) <= 5e-5 * max(1.0, abs(y)) for x, y in zip(a, b))


#: A value written into a folder name: qa2.1, li1.25, q01.0, between "_" or
#: at either end of a name ("qa2.1_li1.0_q01.0").
_NAME_TOKEN = re.compile(r"(?:^|[_\-])(qa|li|q0)(\d+(?:\.\d+)?)(?=$|[_\-])")
_NAME_LABELS = {"qa": "qa", "li": "l_i", "q0": "q0"}


def folder_name_mismatches(run_dir: Path | str, q0: float, li: float, qa: float) -> list[str]:
    """Where the run folder's name says one thing and the profile another.

    Looks for qa<x>, li<x> and q0<x> in the run folder's name and its
    parent's (``qa2.1_li1.0_q01.0/eta1e-3``). A value agrees with the name
    if it rounds to what is written, to the digits written: li1.0 agrees
    with 1.04, not with 1.06. A name with none of these says nothing.

    The names are only ever checked here, never used: nothing in ashen
    takes a run's settings from its folder name.
    """
    run_dir = Path(run_dir).resolve()
    values = {"qa": qa, "li": li, "q0": q0}
    notes = []
    for folder in (run_dir.parent.name, run_dir.name):
        for key, written in _NAME_TOKEN.findall(folder):
            decimals = len(written.split(".")[1]) if "." in written else 0
            if abs(values[key] - float(written)) > 0.5 * 10.0**-decimals + 1e-9:
                notes.append(
                    f"Folder name says {_NAME_LABELS[key]} = {written} ('{folder}'), "
                    f"but the profile has {_NAME_LABELS[key]} = {values[key]:g}."
                )
    return notes


def tuner_status(run_dir: Path | str, q0: float, li: float, q_edge: float) -> list[str]:
    """What is out of step between the sliders, the shotfile and the run
    folder's input files. Empty when all three agree.

    The input files are judged by the ``requested:`` line run_jorek writes at
    the top of ``j_prof.dat``.
    """
    run_dir = Path(run_dir)
    warnings: list[str] = []
    try:
        params = load_shotfile(run_dir / "shotfile.py")
    except (ShotfileError, OSError) as exc:
        return [f"shotfile.py could not be read: {exc}"]
    saved = (params.current_q0, params.current_li, params.current_qa)
    is_q_li = params.ffprime_method == "q_li" and None not in saved

    if not is_q_li:
        warnings.append(
            f"shotfile.py has ffprime_method = {params.ffprime_method!r}, so these "
            "values are not what the run uses. Save to shotfile switches it to \"q_li\"."
        )
    elif not _same((q0, li, q_edge), saved):
        warnings.append(
            "Sliders differ from shotfile.py "
            f"(q0 = {saved[0]:g}, l_i = {saved[1]:g}, qa = {saved[2]:g}): not saved."
        )

    if is_q_li:
        j_prof = run_dir / "j_prof.dat"
        match = None
        if j_prof.is_file():
            with open(j_prof, encoding="utf-8", errors="replace") as f:
                match = _REQUESTED.search("".join(f.readline() for _ in range(8)))
        if match is None:
            warnings.append(
                "The input files have not been made from this shotfile yet "
                "(no j_prof.dat from \"q_li\"). Regenerate inputs."
            )
        else:
            generated = tuple(float(v) for v in match.groups())
            if not _same(generated, saved):
                warnings.append(
                    "Input files are out of date: j_prof.dat and ffprime_prof.dat were "
                    f"made for q0 = {generated[0]:g}, l_i = {generated[1]:g}, "
                    f"qa = {generated[2]:g}, but shotfile.py now has "
                    f"q0 = {saved[0]:g}, l_i = {saved[1]:g}, qa = {saved[2]:g}. "
                    "Regenerate inputs before running JOREK."
                )
    return warnings


def temperature_inputs(run_dir: Path | str, rho_const: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(the plasma's psi_N, Te + Ti [eV]) of the temperature profile the run
    folder holds now, ``T_prof.dat``, whatever made it. psi_N runs past 1
    into the vacuum of an extended boundary. None if there is no such file.

    JOREK's T is turned back into eV with n_0 = ``rho_const``, the density
    the shotfile gives; a file made for another density reads wrong by
    that factor.
    """
    run_dir = Path(run_dir)
    path = run_dir / "T_prof.dat"
    if not path.is_file():
        return None
    try:
        data = np.loadtxt(path)
        psi_n = data[:, 0] / _real_psi_edge(_paths(run_dir))
        return psi_n, data[:, 1] / (ELEMENTARY_CHARGE * MU_0 * rho_const)
    except (ValueError, IndexError, OSError):
        return None


def temperature_status(
    run_dir: Path | str, core: float, edge: float, alpha: float, beta: float
) -> list[str]:
    """What is out of step between the temperature sliders, the shotfile and
    the folder's ``T_prof.dat``. Empty when all three agree."""
    run_dir = Path(run_dir)
    try:
        params = load_shotfile(run_dir / "shotfile.py")
    except (ShotfileError, OSError) as exc:
        return [f"shotfile.py could not be read: {exc}"]
    saved = (params.T_core, params.T_edge, params.T_alpha, params.T_beta)
    if params.T_method != "parametric":
        return [
            f"shotfile.py has T_method = {params.T_method!r}, so these values are not what "
            "the run uses. Save to shotfile switches it to \"parametric\"."
        ]
    notes = []
    if not _same((core, edge, alpha, beta), saved):
        notes.append(
            f"Sliders differ from shotfile.py (T_core = {saved[0]:g}, T_edge = {saved[1]:g}, "
            f"T_alpha = {saved[2]:g}, T_beta = {saved[3]:g}): not saved."
        )
    have = temperature_inputs(run_dir, params.rho_const)
    if have is None:
        notes.append("There is no T_prof.dat from this shotfile yet. Regenerate inputs.")
    else:
        psi_n, t_eV = have
        wanted = cur.parametric_temperature(psi_n, *saved)
        if not np.allclose(t_eV, wanted, rtol=2e-2, atol=0.0):
            notes.append(
                "T_prof.dat is out of date: it was not made from the temperature "
                "shotfile.py now has. Regenerate inputs before running JOREK."
            )
    return notes


# --- gathering what a view needs -------------------------------------------------


def _campaign(run_dir: Path | str) -> tuple[Path, str]:
    """(campaign folder, case name) of a run folder: the nearest folder
    above it holding a cases.toml, and the run's path below that."""
    run_dir = Path(run_dir).resolve()
    root = next((f for f in run_dir.parents if (f / "cases.toml").is_file()), None)
    if root is None:
        raise ShotfileError(
            f"no cases.toml above {run_dir}: analyse needs one in the campaign folder"
        )
    return root, run_dir.relative_to(root).as_posix()


def analyse_command(run_dir: Path | str, diags: list[str]) -> tuple[list[str], Path]:
    """(command, folder to run it in) for ``analyse --case <this run> --diag ...``.

    The campaign's cases.toml is the nearest one above the run folder, and
    the case is the run folder's path below it. Raises ShotfileError, with
    the lines to add, if there is no cases.toml or the run is not in it.
    """
    root, name = _campaign(run_dir)
    import tomllib

    try:
        listed = tomllib.loads((root / "cases.toml").read_text(encoding="utf-8")).get("cases", {})
    except tomllib.TOMLDecodeError as exc:
        raise ShotfileError(f"{root / 'cases.toml'}: not valid TOML ({exc})") from exc
    if name not in listed:
        raise ShotfileError(
            f"{root / 'cases.toml'} has no entry for this run. Add:\n\n"
            f'[cases."{name}"]\nsteps = {{ first_last = true }}\n'
        )
    command = [
        sys.executable, "-c",
        "import sys; from ashen.cli.analyse import main; sys.exit(main())",
        "--cases", str(root / "cases.toml"), "--case", name,
    ]
    for diag in diags:
        command += ["--diag", diag]
    return command, root


def run_analyse(run_dir: Path | str, diags: list[str]) -> int:
    """Run ``analyse`` for this run and print its output as it comes.

    This is the one place the viewer starts JOREK's tools: it runs in the
    notebook's process until analyse is done, which for ``four`` or
    ``poincare`` over many steps is long. Returns analyse's exit status.
    """
    import os
    import subprocess

    command, root = analyse_command(run_dir, diags)
    env = dict(os.environ)
    src = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = src + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else src
    print(f"in {root}:  analyse --case {command[command.index('--case') + 1]} "
          + " ".join(f"--diag {d}" for d in diags), flush=True)
    process = subprocess.Popen(
        command, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    for line in process.stdout:
        print(line, end="", flush=True)
    return process.wait()


def gather_step_caches(run_dir: Path | str, step: int) -> list[str]:
    """Gather the q-profile and zeroD of one step with jorek2_postproc, if
    missing: what the tuner's "JOREK:" line and the equilibrium view's q
    need. Two short calls; no cases.toml entry needed. Returns notes on what
    was done."""
    from ashen.diagnostics.qprofile import run_qprofile_step
    from ashen.jorek2 import Jorek2Run, run_zero_d
    from ashen.postproc import zero_d_is_usable

    paths = _paths(run_dir)
    run = Jorek2Run(run_dir=paths.run_dir, exe_dir=paths.run_dir,
                    namelist=paths.run_dir / "in_main", pad_width=paths.pad_width)
    notes = []
    for label, have, gather in (
        ("q-profile", paths.qprofile(step).is_file(), lambda: run_qprofile_step(run, step, paths)),
        ("zeroD", zero_d_is_usable(paths.zero_d(step)), lambda: run_zero_d(run, step, paths)),
    ):
        if have:
            notes.append(f"{label} of step {step}: already there")
            continue
        try:
            gather()
            notes.append(f"{label} of step {step}: gathered")
        except Exception as exc:  # report, and still try the other
            notes.append(f"{label} of step {step}: failed ({type(exc).__name__}: {exc})")
    return notes


# --- figures -------------------------------------------------------------------


def _plt():
    import matplotlib.pyplot as plt

    return plt


def _style(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.grid(True, color="#e1e0d9", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")


def tuner_figure(
    q0: float,
    li: float,
    q_edge: float,
    geometry: cur.PlasmaGeometry,
    *,
    achieved: AchievedQLi | None = None,
    inputs: cur.QLiProfile | None = None,
    inputs_label: str = "ffprime_prof.dat",
):
    """j, q and FF' of the q0/l_i/q_edge profile; JOREK's q overlaid if given.

    ``inputs`` is the profile the run folder's ffprime_prof.dat holds now
    (input_profile), drawn in dark grey on all three panels: with
    ffprime_method="castor" that is the CASTOR3D profile, and it is what the
    sliders' profile can be laid over. Outside the family's q0 window the
    sliders' profile is not drawn, only the message.
    """
    plt = _plt()
    fig, (ax_j, ax_q, ax_f) = plt.subplots(1, 3, figsize=(14, 4.2))
    try:
        made = cur.current_from_q_li(q0, li, q_edge, geometry)
        message = (
            f"q0 = {made.q[0]:.3f}   l_i = {made.li:.3f}   qa = {made.q[-1]:.3f}   |   "
            f"j0 = {made.j0 / 1e6:.2f} MA/m²   Ip = {made.Ip / 1e3:.0f} kA   "
            f"alpha = {made.alpha:.2f}   nu = {made.nu:.3g}"
        )
    except ValueError as exc:
        made, message = None, str(exc)

    if made is not None:
        ax_j.plot(made.rho, made.j / 1e6, color=_BLUE, lw=2)
        ax_q.plot(made.rho, made.q, color=_BLUE, lw=2, label="requested (cylinder)")
        ax_f.plot(made.psi_n, cur.ffprime_from_current(made.j, geometry.R0), color=_BLUE, lw=2)
    if inputs is not None:
        # a broad grey line underneath, so the sliders' profile shows on top of it
        under = dict(color=_GREY, lw=4.5, alpha=0.75, zorder=1, solid_capstyle="round")
        ax_j.plot(inputs.rho, inputs.j / 1e6, label=inputs_label, **under)
        ax_q.plot(inputs.rho, inputs.q, label=f"{inputs_label} (cylinder)", **under)
        ax_f.plot(inputs.psi_n, cur.ffprime_from_current(inputs.j, geometry.R0),
                  label=inputs_label, **under)
        ax_j.legend(frameon=False, labelcolor=_INK, loc="upper right")
        message += (
            f"\n{inputs_label}:  q0 = {inputs.q[0]:.3f}   l_i = {inputs.li:.3f}   "
            f"qa = {inputs.q[-1]:.3f}   |   j0 = {inputs.j0 / 1e6:.2f} MA/m²   "
            f"Ip = {inputs.Ip / 1e3:.0f} kA   (cylinder estimate)"
        )
    if achieved is not None:
        inside = achieved.r <= achieved.a * 1.0001
        ax_q.plot(
            achieved.r[inside] / achieved.a, achieved.q[inside], color=_RED, lw=1.6, ls="--",
            label="JOREK equilibrium",
        )
        message += (
            f"\nJOREK:  q0 = {achieved.q0:.3f}   l_i = {achieved.li:.3f}   "
            f"qa = {achieved.q_edge:.3f}   (plasma only; a = {achieved.a:.3f} m)"
        )
        whole = [f"{k} = {achieved.zero_d[k]:.3f}" for k in ("li3", "q95") if k in achieved.zero_d]
        if whole:
            message += "   |   whole domain: " + ", ".join(whole)
    if made is not None or achieved is not None or inputs is not None:
        ax_q.legend(frameon=False, labelcolor=_INK, loc="upper left")

    _style(ax_j, "r / a", "j [MA/m²]", "Current density at R0")
    _style(ax_q, "r / a", "q", "Safety factor")
    _style(ax_f, r"$\psi_N$ (plasma)", "FF' [T]", "FF' as JOREK reads it")
    for ax in (ax_j, ax_q):
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
    ax_f.set_xlim(0, 1)
    fig.suptitle(message, x=0.01, ha="left", fontsize=10.5)
    lines = message.count("\n") + 1
    fig.tight_layout(rect=(0, 0, 1, 0.99 - 0.05 * lines))
    return fig


_BOUNDARY_STYLE = {
    "plasma": dict(color=_BLUE, lw=2),
    "domain (in_bnd)": dict(color=_RED, lw=1.2, marker="o", ms=3),
    "JOREK grid": dict(color=_INK, lw=1, ls="--"),
    "STARWALL wall": dict(color=_GREY, lw=2),
}


def _draw_boundaries(ax, boundaries: dict[str, np.ndarray], only=None) -> None:
    for name, points in boundaries.items():
        if only is not None and name not in only:
            continue
        closed = np.vstack([points, points[:1]])
        ax.plot(closed[:, 0], closed[:, 1], label=name, **_BOUNDARY_STYLE.get(name, {}))


def boundary_figure(run_dir: Path | str):
    """The run's boundaries on one R-Z plot."""
    plt = _plt()
    boundaries = case_boundaries(run_dir)
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    _draw_boundaries(ax, boundaries)
    ax.set_aspect("equal")
    _style(ax, "R [m]", "Z [m]", "Boundaries")
    if boundaries:
        ax.legend(frameon=False, labelcolor=_INK, loc="upper right")
    else:
        ax.text(0.5, 0.5, "no boundary files in this folder", ha="center", transform=ax.transAxes)
    fig.tight_layout()
    return fig


def _node_psi_n(psi: np.ndarray, zj: np.ndarray) -> tuple[int, np.ndarray]:
    """(axis node, psi_N on the nodes) from the axisymmetric psi and zj: the
    axis is the node of largest |zj|, the boundary the node whose psi is
    furthest from the axis's."""
    axis = int(np.argmax(np.abs(zj)))
    bnd_psi = psi[np.argmax(np.abs(psi - psi[axis]))]
    return axis, (psi - psi[axis]) / (bnd_psi - psi[axis])


def equilibrium_figure(run_dir: Path | str, step: int = 0, *, levels: int = 14):
    """psi_N contours of one restart with the plasma edge marked, the
    q-profile, and the toroidal current density on the nodes."""
    plt = _plt()
    paths = _paths(run_dir)
    nodes = restart_nodes(paths.restart(step))
    R, Z, psi, zj = nodes["R"], nodes["Z"], nodes["psi"], nodes["zj"]
    axis, psi_n = _node_psi_n(psi, zj)
    edge = _real_psi_edge(paths)

    fig = plt.figure(figsize=(14, 6))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.15))
    ax_map = fig.add_subplot(grid[:, 0])
    ax_q = fig.add_subplot(grid[0, 1])
    ax_j = fig.add_subplot(grid[1, 1])

    contours = ax_map.tricontour(R, Z, psi_n, levels=np.linspace(0.0, 1.0, levels + 1)[1:-1],
                                 colors=_GREY, linewidths=0.7)
    del contours
    if edge < 1.0:
        ax_map.tricontour(R, Z, psi_n, levels=[edge], colors=_ORANGE, linewidths=2)
        ax_map.plot([], [], color=_ORANGE, lw=2, label=rf"$\psi_N$ = {edge:.3f} (JOREK's plasma edge)")
    ax_map.plot(R[axis], Z[axis], "+", color=_RED, ms=10, mew=2, label="axis (node)")
    _draw_boundaries(ax_map, case_boundaries(run_dir), only=("plasma", "JOREK grid"))
    ax_map.set_aspect("equal")
    _style(ax_map, "R [m]", "Z [m]", rf"$\psi_N$, step {step}")
    ax_map.legend(frameon=False, labelcolor=_INK, loc="upper right", fontsize=8)

    q_path = paths.qprofile(step)
    if q_path.is_file():
        psi_n_q, q = read_qprofile(q_path)
        ax_q.plot(psi_n_q, np.abs(q), color=_BLUE, lw=2)
    else:
        ax_q.text(0.5, 0.5, f"no q-profile cache for step {step}\n"
                  "(analyse --diag four gathers it)", ha="center", va="center",
                  transform=ax_q.transAxes, color=_INK)
    _style(ax_q, r"$\psi_N$ (JOREK grid)", "q", "Safety factor")

    j_phi = -zj / (MU_0 * R) / 1e6
    ax_j.scatter(psi_n, j_phi, s=3, color=_BLUE, alpha=0.5, linewidths=0)
    _style(ax_j, r"$\psi_N$ (JOREK grid)", r"$j_\phi$ [MA/m²]", "Toroidal current density on the nodes")
    for ax in (ax_q, ax_j):
        ax.set_xlim(0, 1)
        if edge < 1.0:
            ax.axvline(edge, color=_GREY, lw=1, ls="--")
    fig.tight_layout()
    return fig


_RE_FLUID_FIELDS = RE_FLUID_FIELDS


def _has_re_fluid(paths: RunPaths) -> bool:
    """Whether in_main sets any RE-fluid field (re_density.has_re_fluid)."""
    return has_re_fluid(paths.in_main)


def _change_line(now, ref, label: str) -> str:
    """One title line: how much ``now``'s n_RE differs from ``ref``'s
    (diagnostics.re_density.density_change), or why it cannot say."""
    from ashen.diagnostics.re_density import density_change

    try:
        c = density_change(now, ref)
    except ValueError as exc:
        return f"Change against the {label}: {exc}"
    if c.identical:
        return f"Change against the {label}: none, identical on every node and harmonic"
    return (f"Change against the {label}: RMS {c.rms:.2e}, peak {c.peak:.2e} (fractions of that step's)"
            f";  n = 0 alone: RMS {c.rms_n0:.2e}, peak {c.peak_n0:.2e}")


#: re_density_figure's ``flow`` choices: which toroidal harmonics of u the
#: E x B streamlines are drawn from.
FLOW_CHOICES = {"kink": "n > 0 part (the kink)", "all": "every n (with the n = 0 rotation)"}


def _draw_exb_flow(ax, restart: Path, phi: float, which: str) -> str:
    """E x B streamlines (diagnostics.re_flow) over ``ax``, line width
    following the speed. Returns a caption with the largest speed."""
    from ashen.diagnostics.re_flow import read_exb_flow

    flow = read_exb_flow(restart)
    R, Z, v_R, v_Z = flow.velocity_on_grid(np.deg2rad(phi), perturbation=(which == "kink"))
    speed = np.ma.hypot(v_R, v_Z)
    top = float(speed.max()) if speed.count() else 0.0
    what = "n > 0" if which == "kink" else "all n"
    if not top > 0.0:
        return f"E×B flow ({what}): none in this restart"
    width = 0.3 + 2.2 * (speed / top).filled(0.0)
    ax.streamplot(R, Z, v_R.filled(np.nan), v_Z.filled(np.nan), color=_INK,
                  linewidth=width, density=1.3, arrowsize=0.8)
    return f"lines: E×B flow ({what}), width ∝ speed, max {top:.3g} m/s"


def re_density_figure(
    run_dir: Path | str, step: int, *, phi: float = 0.0, perturbation: bool = False,
    reference_step: int | None = None, levels: int = 24, flow: str | None = None,
):
    """The runaway density of the RE fluid at one restart, read from the
    restart file itself (diagnostics.re_density).

    Left: n_RE in the poloidal plane at toroidal angle ``phi`` (degrees),
    every toroidal harmonic summed, over the axisymmetric psi_N contours;
    ``perturbation`` shows the n > 0 part alone. Right, top: the
    axisymmetric density on the nodes against psi_N, with
    ``reference_step``'s (default: the first restart) in grey. Right,
    bottom: the largest amplitude of each toroidal mode. The title gives
    e c times the density's integral next to JOREK's own Ipre_tot, then how
    much the density has changed (density_change: relative RMS and peak of
    the difference, all harmonics and n = 0 alone) since the first restart
    and since the previous one.

    ``flow`` ("kink" or "all", see :data:`FLOW_CHOICES`) draws the poloidal
    E x B flow at the same ``phi`` as streamlines over the map
    (diagnostics.re_flow): the flow that carries n_RE.

    Drawn on the grid nodes: good for looking, not for measuring.
    """
    if flow is not None and flow not in FLOW_CHOICES:
        raise ValueError(f"flow must be one of {list(FLOW_CHOICES)} or None, got {flow!r}")
    from matplotlib.tri import Triangulation

    from ashen.diagnostics.re_density import read_re_density, sample_nodes

    plt = _plt()
    paths = _paths(run_dir)
    if not _has_re_fluid(paths):
        raise ValueError(
            f"{paths.in_main.name} sets none of {', '.join(_RE_FLUID_FIELDS)}: not a run with "
            "the RE fluid, so its restarts hold no runaway density"
        )
    now = read_re_density(paths.restart(step))
    if reference_step is None:
        reference_step = restart_steps(paths.run_dir)[0]
    ref = now if reference_step == step else read_re_density(paths.restart(reference_step))
    edge = _real_psi_edge(paths)
    axis, psi_n = _node_psi_n(now.psi, now.zj)
    peak = float(ref.n0.max())
    if peak <= 0.0:
        raise ValueError(f"step {reference_step} holds no runaway density")
    scale = 10.0 ** np.floor(np.log10(peak))
    unit = rf"$10^{{{int(np.log10(scale))}}}$ m$^{{-3}}$"

    fig = plt.figure(figsize=(14, 6))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.15))
    ax_map = fig.add_subplot(grid[:, 0])
    ax_n = fig.add_subplot(grid[0, 1])
    ax_modes = fig.add_subplot(grid[1, 1])

    mesh = Triangulation(now.R, now.Z, now.triangles)
    field = now.at(np.deg2rad(phi), perturbation=perturbation)
    if perturbation:
        # its own power of ten: the n > 0 part can be many orders below the n = 0 one
        top = max(float(np.abs(field).max()), 1e-300)
        own = 10.0 ** np.floor(np.log10(top))
        filled = ax_map.tricontourf(mesh, field / own,
                                    levels=np.linspace(-top / own, top / own, levels + 1),
                                    cmap="RdBu_r")
        label = rf"$n_{{RE}}$, n > 0 part [$10^{{{int(np.log10(own))}}}$ m$^{{-3}}$]"
    else:
        # one scale for every step, the reference step's: runaways lost show as a dimmer map
        filled = ax_map.tricontourf(mesh, field / scale,
                                    levels=np.linspace(0.0, peak / scale, levels + 1),
                                    cmap="YlOrRd", extend="both")
        label = rf"$n_{{RE}}$ [{unit}]"
    fig.colorbar(filled, ax=ax_map, label=label, fraction=0.046, pad=0.02)
    ax_map.tricontour(mesh, psi_n, levels=np.linspace(0.0, 1.0, 11)[1:-1], colors=_GREY,
                      linewidths=0.5)
    if edge < 1.0:
        ax_map.tricontour(mesh, psi_n, levels=[edge], colors=_INK, linewidths=1.2)
    ax_map.plot(now.R[axis], now.Z[axis], "+", color=_INK, ms=9, mew=1.5)
    caption = _draw_exb_flow(ax_map, paths.restart(step), phi, flow) if flow else ""
    ax_map.set_aspect("equal")
    when = "" if not np.isfinite(now.time) else f", t = {now.time * 1e3:.4g} ms"
    _style(ax_map, "R [m]" + (f"\n{caption}" if caption else ""), "Z [m]",
           rf"Runaway density at $\phi$ = {phi:g}°, step {step}{when}")

    # the map's field along the horizontal line through the magnetic axis
    z_cut = float(now.Z[axis])
    r_cut = np.linspace(float(now.R.min()), float(now.R.max()), 400)
    own = scale if not perturbation else own
    if ref is not now:
        ref_field = ref.at(np.deg2rad(phi), perturbation=perturbation)
        ax_n.plot(r_cut, sample_nodes(ref.R, ref.Z, ref.triangles, ref_field, r_cut, np.full_like(r_cut, z_cut))
                  / own, color=_GREY, lw=1.2, label=f"step {reference_step}")
    ax_n.plot(r_cut, sample_nodes(now.R, now.Z, now.triangles, field, r_cut, np.full_like(r_cut, z_cut)) / own,
              color=_RED, lw=1.6, label=f"step {step}")
    ax_n.axvline(float(now.R[axis]), color=_INK, lw=0.8, ls=":")
    if edge < 1.0:
        psi_cut = sample_nodes(now.R, now.Z, now.triangles, psi_n, r_cut, np.full_like(r_cut, z_cut))
        side = np.sign(psi_cut - edge)
        crossing = np.flatnonzero((side[:-1] * side[1:] < 0) & np.isfinite(side[:-1] * side[1:]))
        for i in crossing:
            ax_n.axvline(r_cut[i], color=_GREY, lw=1, ls="--")
    if perturbation:
        ax_n.axhline(0.0, color=_GREY, lw=0.6)
    ax_n.legend(frameon=False, labelcolor=_INK, fontsize=8)
    _style(ax_n, "R [m]", label, rf"Through the axis: Z = {z_cut:.3f} m, $\phi$ = {phi:g}°")

    modes = now.mode_amplitudes()
    shown = {n: a for n, a in modes.items() if a > 0.0}
    if len(shown) > 1:
        ax_modes.bar([str(n) for n in shown], [a / modes[0] for a in shown.values()], color=_RED)
        ax_modes.set_yscale("log")
    else:
        ax_modes.text(0.5, 0.5, "axisymmetric: no n > 0 runaway density in this restart",
                      ha="center", va="center", transform=ax_modes.transAxes, color=_INK)
    _style(ax_modes, "toroidal mode number n", "largest amplitude / n = 0 peak",
           "How three-dimensional the runaway density is")

    held, first = now.current(), ref.current()
    line = f"e c ∫ n_RE dA = {held / 1e3:.2f} kA"
    if ref is not now and first > 0.0:
        line += f" ({100 * (held - first) / first:+.2f}% against step {reference_step})"
    if np.isfinite(now.ipre_tot):
        line += f";  JOREK's Ipre_tot at this step: {now.ipre_tot / 1e3:.2f} kA"
    lines = [line]
    steps = restart_steps(paths.run_dir)
    first_step = steps[0] if steps else step
    previous = [s for s in steps if s < step]
    if step == first_step:
        lines.append("Change in n_RE: this is the first restart, nothing to compare with")
    else:
        lines.append(_change_line(now, read_re_density(paths.restart(first_step)), f"first restart, step {first_step}"))
        if previous and previous[-1] != first_step:
            lines.append(_change_line(now, read_re_density(paths.restart(previous[-1])),
                                      f"previous restart, step {previous[-1]}"))
        elif previous:
            lines.append(f"(the previous restart is the first one, step {first_step})")
    fig.suptitle("\n".join(lines), x=0.01, ha="left", fontsize=10, color=_INK)
    fig.tight_layout()
    return fig


_TERM_TITLES = {"exb": "E×B term", "streaming": "Parallel streaming term"}


def re_balance_figure(
    run_dir: Path | str, step: int, *, phi: float = 0.0, flow: str = "kink",
    toroidal_average: bool = False,
):
    """Where n_RE is changing at ``step``, against where each term of its
    equation says it should (diagnostics.re_balance), compared by position.

    Top left: the actual rate of change, from the restarts either side.
    Top right and bottom left: the E x B term (from u's n > 0 part with
    ``flow="kink"``, every n with "all") and the parallel-streaming term,
    as written in JOREK's n_RE equation. Each map is scaled to its own peak;
    each term's title gives its signed pattern correlation r with the
    actual change. Bottom right: n_RE with the E x B flow over it. At
    toroidal angle ``phi`` (degrees), or averaged over it with
    ``toroidal_average`` (the n = 0 balance).
    """
    from matplotlib.tri import Triangulation

    from ashen.diagnostics.re_balance import TERMS, streaming_parameters, term_balance

    plt = _plt()
    paths = _paths(run_dir)
    if not _has_re_fluid(paths):
        raise ValueError(
            f"{paths.in_main.name} sets none of {', '.join(_RE_FLUID_FIELDS)}: not a run with "
            "the RE fluid, so its restarts hold no runaway density"
        )
    steps = restart_steps(paths.run_dir)
    if step not in steps:
        raise ValueError(f"no restart for step {step}")
    i = steps.index(step)
    previous = steps[i - 1] if i > 0 else step
    following = steps[i + 1] if i + 1 < len(steps) else step
    if previous == following:
        raise ValueError("a rate of change needs at least two restarts")
    params = streaming_parameters(paths.log, paths.in_main)
    b = term_balance(paths.restart(previous), paths.restart(step), paths.restart(following),
                     params, phi=np.deg2rad(phi), toroidal_average=toroidal_average, flow=flow)
    r = b.correlations()
    strength = b.fit()
    baseline = b.rigid_shift()

    now = read_re_density(paths.restart(step))
    mesh = Triangulation(now.R, now.Z, now.triangles)
    _, psi_n = _node_psi_n(now.psi, now.zj)
    edge = _real_psi_edge(paths)
    where = "averaged over φ" if toroidal_average else f"at φ = {phi:g}°"
    flow_name = "kink flow, n > 0" if flow == "kink" else "every n"

    fig, axes = plt.subplots(2, 2, figsize=(12, 11.5))
    panels = [
        (axes[0, 0], b.dn_dt, f"Actual ∂n_RE/∂t, restarts {previous} → {following}"),
        (axes[0, 1], b.terms["exb"],
         f"{_TERM_TITLES['exb']} ({flow_name}):  r = {r['exb']:+.2f}"),
        (axes[1, 0], b.terms["streaming"],
         f"{_TERM_TITLES['streaming']}:  r = {r['streaming']:+.2f}"),
    ]
    for ax, field, title in panels:
        peak = float(np.ma.max(np.ma.abs(field))) if field.count() else 0.0
        shown = field / peak if peak > 0 else field
        image = ax.pcolormesh(b.R, b.Z, shown, cmap="RdBu_r", vmin=-1, vmax=1, shading="auto")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.02,
                     label=f"/ its peak, {peak:.2e} m$^{{-3}}$ s$^{{-1}}$")
        _style(ax, "R [m]", "Z [m]", title)

    ax = axes[1, 1]
    dens = b.density
    filled = ax.pcolormesh(b.R, b.Z, dens, cmap="YlOrRd", shading="auto",
                           vmin=0.0, vmax=float(np.ma.max(dens)) if dens.count() else 1.0)
    fig.colorbar(filled, ax=ax, fraction=0.046, pad=0.02, label=r"$n_{RE}$ [m$^{-3}$]")
    if toroidal_average:
        _style(ax, "R [m]", "Z [m]", "n_RE, n = 0 part")
    else:
        caption = _draw_exb_flow(ax, paths.restart(step), phi, flow)
        _style(ax, "R [m]\n" + caption, "Z [m]", f"n_RE with the E×B flow ({flow_name})")

    for ax in axes.flat:
        ax.tricontour(mesh, psi_n, levels=np.linspace(0.0, 1.0, 6)[1:-1], colors=_GREY,
                      linewidths=0.4)
        if edge < 1.0:
            ax.tricontour(mesh, psi_n, levels=[edge], colors=_INK, linewidths=1.0)
        ax.set_aspect("equal")

    when = "" if not np.isfinite(now.time) else f", t = {now.time * 1e3:.4g} ms"
    shift = b.max_shift
    lines = [
        f"Step {step}{when}, {where}.  ∂n_RE/∂t from restarts {previous} and {following} "
        f"(Δt = {b.dt:.3g} s); the fastest flow moves {shift * 100:.2g} cm in Δt/2"
        + ("  ← coarse: structures move between the restarts" if shift > 0.02 else ""),
        "Compared by position: each map is scaled to its own peak, r is the signed pattern "
        "correlation with ∂n_RE/∂t (+1 same places, same sign; −1 same places, opposite sign; ~0 no match).",
        f"Baseline: the n_RE profile sliding rigidly (v_R = {baseline['v_R']:.3g}, "
        f"v_Z = {baseline['v_Z']:.3g} m/s) gives |r| = {abs(baseline['r']):.2f}. "
        "A term's r says something only if it clearly beats this: smooth dipoles all look alike.",
        "Strengths, by least squares ∂n/∂t ≈ a·E×B + b·streaming: "
        f"a = {strength['exb']:.3g}, b = {strength['streaming']:.3g} (1 = acting as written), "
        f"explaining {100 * strength['explained']:.0f}% of ∂n/∂t.",
        "Streaming term from " + ", ".join(
            f"{k} = {getattr(params, k):g} ({params.sources[k]})"
            for k in ("re_adv_fact", "vpar_re_sign", "F0", "gamma_rel")
        ) + ".  Diffusion and sources are not drawn.",
    ]
    fig.suptitle("\n".join(lines), x=0.01, ha="left", fontsize=9, color=_INK)
    fig.tight_layout()
    return fig


def re_balance_view(run_dir: Path | str = "."):
    """re_balance_figure with a step selector, a toroidal angle, the flow
    to compare with, and the toroidal average."""
    w = _widgets()
    steps = restart_steps(Path(run_dir))
    if len(steps) < 2:
        return w.HTML(f"needs at least two restart files in {Path(run_dir).resolve()}")
    if not _has_re_fluid(_paths(run_dir)):
        return w.HTML("in_main sets no RE-fluid field (" + ", ".join(_RE_FLUID_FIELDS)
                      + "): not a run with the RE fluid")
    step = w.SelectionSlider(options=steps, value=steps[-1], description="step",
                             continuous_update=False)
    phi = w.IntSlider(value=0, min=0, max=355, step=5, description="φ [°]",
                      continuous_update=False)
    flow = w.Dropdown(options=[(label, key) for key, label in FLOW_CHOICES.items()],
                      value="kink", description="E×B flow", layout=w.Layout(width="auto"))
    average = w.Checkbox(value=False, description="average over φ (n = 0)", indent=False,
                         layout=w.Layout(width="auto"))
    out = _canvas(w)

    def redraw(*_):
        phi.disabled = average.value
        _show(out, lambda: re_balance_figure(run_dir, step.value, phi=phi.value,
                                             flow=flow.value, toroidal_average=average.value))

    for control in (step, phi, flow, average):
        control.observe(redraw, names="value")
    redraw()
    return w.VBox([w.HBox([step, phi, flow, average]), out])


def four_steps(run_dir: Path | str) -> list[int]:
    """Steps that have a jorek2_four cache."""
    paths = _paths(run_dir)
    found = []
    for path in paths.four_dir.glob("four_s*.h5"):
        match = re.fullmatch(r"four_s(\d+)\.h5", path.name)
        if match:
            found.append(int(match.group(1)))
    return sorted(found)


def default_four_modes(qa: float, n_values=(1, 2)) -> list[tuple[int, int]]:
    """The (n, m) modes worth looking at for an edge safety factor ``qa``.

    For each n, m runs up to one past the highest rational surface m/n
    inside the plasma: ``floor(n qa) + 1``. It starts at 1/1 for n = 1 and at
    m = n + 1 for higher n, whose m = n mode sits on the q = 1 surface that
    1/1 already stands for. qa = 2.8 gives 1/1 2/1 3/1 and 3/2 4/2 5/2 6/2.
    """
    modes = []
    for n in n_values:
        first = 1 if n == 1 else n + 1
        last = math.floor(n * qa + 1e-9) + 1
        modes += [(n, m) for m in range(first, last + 1)]
    return modes


def shotfile_qa(run_dir: Path | str) -> float | None:
    """The edge safety factor the shotfile asks for: ``current_qa`` for a
    q0/l_i/qa profile, else ``qa``. None if the shotfile gives neither or
    cannot be read."""
    try:
        params = load_shotfile(Path(run_dir) / "shotfile.py")
    except Exception:
        return None
    if params.ffprime_method == "q_li" and params.current_qa is not None:
        return float(params.current_qa)
    return None if params.qa is None else float(params.qa)


def four_view_modes(run_dir: Path | str, variable: str, n_fallback: int = 6) -> list[tuple[int, int]]:
    """The modes four_view offers for a variable: default_four_modes for the
    shotfile's qa, those of them the cache holds. Without a qa, or if the
    cache holds none of them, the ``n_fallback`` largest."""
    paths, steps = _paths(run_dir), four_steps(run_dir)
    if not steps:
        return []
    cached = {(n, m) for var, n, m in fc.list_keys(paths.four_cache(steps[-1])) if var == variable}
    qa = shotfile_qa(run_dir)
    wanted = [mode for mode in default_four_modes(qa) if mode in cached] if qa else []
    if wanted:
        return wanted
    series = max_amplitude_series(paths, steps, variables=[variable])
    biggest = sorted(series, key=lambda k: -np.nanmax(series[k]))[:n_fallback]
    return sorted((n, m) for _, n, m in biggest)


@dataclass(frozen=True)
class FourData:
    """One variable's chosen modes at every cached step, in memory, so a
    view can change step or modes without going back to the files."""

    variable: str
    steps: list[int]
    #: {(n, m): max |c| over the radius, one value per step (nan if missing)}
    amplitude: dict[tuple[int, int], np.ndarray]
    #: {(n, m): {step: (psi_n, |c|)}}
    radial: dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray]]]
    #: {(n, m): the largest |c| on a q = m/n surface, per step (nan if the
    #: step has no q-profile cache or q never reaches m/n)}: the numbers
    #: four_modes.rational_surface_series gives
    rational: dict[tuple[int, int], np.ndarray]
    #: {(n, m): {step: (psi_n of its q = m/n surfaces, |c| there)}}
    surfaces: dict[tuple[int, int], dict[int, tuple[np.ndarray, np.ndarray]]]


def load_four_data(run_dir: Path | str, variable: str, modes) -> FourData:
    """Read ``modes`` ((n, m) pairs) of ``variable`` from every four cache.
    Only those records are read, not the whole of each file."""
    paths, steps = _paths(run_dir), four_steps(run_dir)
    modes = [(int(n), int(m)) for n, m in modes]
    amplitude = {mode: np.full(len(steps), np.nan) for mode in modes}
    rational = {mode: np.full(len(steps), np.nan) for mode in modes}
    radial: dict = {mode: {} for mode in modes}
    surfaces: dict = {mode: {} for mode in modes}
    for i, step in enumerate(steps):
        q_path = paths.qprofile(step)
        q_profile = read_qprofile(q_path) if q_path.is_file() else None
        for (_, n, m), record in fc.read_records(paths.four_cache(step), variable, modes).items():
            values = record.abs
            if not values.size:
                continue
            amplitude[(n, m)][i] = float(np.max(values))
            radial[(n, m)][step] = (record.psi_n, values)
            if q_profile is None or n == 0:
                continue
            crossings = find_rational_surfaces(*q_profile, m / n)
            if crossings:
                there = np.interp(crossings, record.psi_n, values)
                rational[(n, m)][i] = float(np.max(there))
                surfaces[(n, m)][step] = (np.asarray(crossings), there)
    return FourData(variable, steps, amplitude, radial, rational, surfaces)


def _mode_label(mode: tuple[int, int]) -> str:
    return f"n={mode[0]}, m={mode[1]}"


class FourPlot:
    """The two four panels drawn once on ``fig``; after that a change of
    step, visible modes or scale only updates the lines already there."""

    def __init__(self, fig, data: FourData, *, step: int | None = None, colors=None,
                 log: bool = True, log_radial: bool = False, real_psi_edge: float = 1.0,
                 rational: bool = False):
        from ashen.plotting.four_modes import draw_mode_amplitudes

        self.fig, self.data = fig, data
        self.ax_t, self.ax_r = fig.subplots(1, 2)
        variable = data.variable
        series = {(variable, n, m): values for (n, m), values in data.amplitude.items()}
        draw_mode_amplitudes(self.ax_t, data.steps, series, variable=variable, log=log,
                             xlabel="Time step", colors=colors)
        by_label = {line.get_label(): line for line in self.ax_t.get_lines()}
        self.amplitude_lines = {mode: by_label[_mode_label(mode)] for mode in data.amplitude}
        self.marker = self.ax_t.axvline(data.steps[-1] if data.steps else 0, color=_GREY, lw=1, ls="--")
        self.ax_t.set_title(f"max |{variable}| per mode", loc="left", fontsize=11, fontweight="bold")

        # same colour per mode as the left panel
        self.radial_lines = {
            mode: self.ax_r.plot([], [], lw=1.6, label=_mode_label(mode),
                                 color=self.amplitude_lines[mode].get_color())[0]
            for mode in sorted(data.amplitude)
        }
        # where each mode's q = m/n surfaces are, shown with the rational amplitude
        self.surface_marks = {
            mode: self.ax_r.plot([], [], ls="", marker="o", ms=6, mec="white",
                                 color=line.get_color(), label="_nolegend_")[0]
            for mode, line in self.radial_lines.items()
        }
        self.rational = False
        _style(self.ax_r, r"$\psi_N$ (JOREK grid)", f"|{variable}|", "")
        if real_psi_edge < 1.0:
            self.ax_r.axvline(real_psi_edge, color=_GREY, lw=1, ls="--")
        if log_radial:
            self.ax_r.set_yscale("log")
        self.step = None
        self.set_step(data.steps[-1] if step is None and data.steps else step)
        if rational:
            self.set_rational(True)
        self._legends()

    def _rescale(self, ax) -> None:
        # Follows the data unless the axis was zoomed or panned by hand:
        # matplotlib turns autoscaling off for an axis whose limits were set.
        ax.relim(visible_only=True)
        ax.autoscale_view()

    def _legends(self) -> None:
        for ax, lines in ((self.ax_t, self.amplitude_lines), (self.ax_r, self.radial_lines)):
            shown = [lines[mode] for mode in sorted(lines) if lines[mode].get_visible()]
            if shown:
                ax.legend(handles=shown, frameon=False, labelcolor=_INK, fontsize=8)
            elif ax.get_legend() is not None:
                ax.get_legend().remove()

    def set_step(self, step: int | None) -> None:
        self.step = step
        for mode, line in self.radial_lines.items():
            psi_n, values = self.data.radial[mode].get(step, ((), ()))
            line.set_data(psi_n, values)
        self._mark_surfaces()
        if step is not None:
            self.marker.set_xdata([step, step])
        self.ax_r.set_title(f"Radial structure, step {step}", loc="left", fontsize=11,
                            fontweight="bold")
        self._rescale(self.ax_r)

    def _mark_surfaces(self) -> None:
        for mode, marks in self.surface_marks.items():
            at = self.data.surfaces[mode].get(self.step) if self.rational else None
            marks.set_data(*(at if at is not None else ((), ())))

    def set_rational(self, rational: bool) -> None:
        """The left panel's amplitude: each mode's largest value on its own
        q = m/n surface (True), or its maximum over the radius (False)."""
        self.rational = bool(rational)
        source = self.data.rational if self.rational else self.data.amplitude
        for mode, line in self.amplitude_lines.items():
            line.set_ydata(source[mode])
        variable = self.data.variable
        what = f"|{variable}| at q = m/n" if self.rational else f"max |{variable}|"
        self.ax_t.set_ylabel(what)
        self.ax_t.set_title(f"{what} per mode", loc="left", fontsize=11, fontweight="bold")
        self._mark_surfaces()
        self._rescale(self.ax_t)

    def set_visible(self, modes) -> None:
        modes = {(int(n), int(m)) for n, m in modes}
        for lines in (self.amplitude_lines, self.radial_lines, self.surface_marks):
            for mode, line in lines.items():
                line.set_visible(mode in modes)
        self._legends()
        self._rescale(self.ax_t)
        self._rescale(self.ax_r)

    def set_log(self, log: bool, log_radial: bool) -> None:
        self.ax_t.set_yscale("log" if log else "linear")
        self.ax_r.set_yscale("log" if log_radial else "linear")
        self._rescale(self.ax_t)
        self._rescale(self.ax_r)

    def reset_view(self) -> None:
        """Back to limits that follow the data, after zooming or panning."""
        for ax in (self.ax_t, self.ax_r):
            ax.set_autoscale_on(True)
            self._rescale(ax)


_FOUR_FIGSIZE = (14, 4.6)


def four_figure(
    run_dir: Path | str,
    variable: str = "Psi",
    *,
    step: int | None = None,
    modes: list[tuple[int, int]] | None = None,
    n_modes: int = 6,
    log: bool = True,
    log_radial: bool = False,
    colors: dict[tuple[int, int], str] | None = None,
    rational: bool = False,
):
    """Mode amplitudes against step, and the radial eigenfunctions at one step.

    ``modes`` is a list of (n, m); None draws the ``n_modes`` largest.
    ``rational`` draws each mode's amplitude on its q = m/n surface instead
    of its maximum over the radius, and marks those surfaces on the right.
    ``log`` is the amplitude axis against step, ``log_radial`` the radial
    one. ``colors`` maps (n, m) to a colour, so a mode keeps its colour
    when others are left out.
    """
    from matplotlib.figure import Figure

    paths = _paths(run_dir)
    steps = four_steps(run_dir)
    fig = Figure(figsize=_FOUR_FIGSIZE, layout="constrained")
    if not steps:
        ax = fig.subplots(1, 2)[0]
        ax.text(0.5, 0.5, "no jorek2_four cache (analyse --diag four)", ha="center",
                transform=ax.transAxes)
        return fig
    if modes is None:
        series = max_amplitude_series(paths, steps, variables=[variable])
        biggest = sorted(series, key=lambda k: -np.nanmax(series[k]))[:n_modes]
        modes = [(n, m) for _, n, m in biggest]
    plot = FourPlot(fig, load_four_data(run_dir, variable, modes), step=step, colors=colors,
                    log=log, log_radial=log_radial, real_psi_edge=_real_psi_edge(paths),
                    rational=rational)
    _step_time_axis(plot.ax_t, run_dir, "step")
    return fig


@dataclass(frozen=True)
class ProfileKey:
    coords_var: str
    var: str
    tor_mode: str


def profiles_available(run_dir: Path | str) -> dict[ProfileKey, list[int]]:
    """The cached radial profiles in ``postproc/``, with their steps."""
    paths = _paths(run_dir)
    modes = {"midplane-outer": "midplane outer", "midplane-inner": "midplane inner",
             "average": "average"}
    found: dict[ProfileKey, list[int]] = {}
    for path in sorted(paths.postproc_dir.glob("*.npz")):
        match = re.fullmatch(r"(.+)_(\d+)", path.stem)
        if not match:
            continue
        stem, step = match.group(1), int(match.group(2))
        tor_mode = "midplane"
        for slug, name in modes.items():
            if stem.endswith("_" + slug):
                stem, tor_mode = stem[: -len(slug) - 1], name
                break
        for coords_var in ("Psi_N", "R"):
            if stem.startswith(coords_var + "_"):
                key = ProfileKey(coords_var, stem[len(coords_var) + 1:], tor_mode)
                found.setdefault(key, []).append(step)
                break
    return {key: sorted(steps) for key, steps in found.items()}


def profiles_figure(run_dir: Path | str, key: ProfileKey, *, step: int | None = None):
    """One cached profile variable at every gathered step, coloured by step;
    ``step`` picks one to draw in bold."""
    from ashen.plotting.profiles import draw_profile_family

    plt = _plt()
    paths = _paths(run_dir)
    steps = profiles_available(run_dir).get(key, [])
    fig, ax = plt.subplots(figsize=(8, 4.6))
    series = read_profile_series(paths, steps, key.coords_var, key.var, key.tor_mode)
    if not series:
        ax.text(0.5, 0.5, "no cached profile (analyse --diag profiles)", ha="center",
                transform=ax.transAxes)
        return fig
    colourer = draw_profile_family(
        ax, series, xlabel=key.coords_var, ylabel=key.var, title=f"{key.var} ({key.tor_mode})"
    )
    del colourer
    if step in series:
        x, y = series[step]
        ax.plot(x, y, color="black", lw=2.2, label=f"step {step}")
        ax.legend(frameon=False, labelcolor=_INK)
    fig.tight_layout()
    return fig


def re_current_steps(run_dir: Path | str, coords_var: str = "Psi_N") -> list[int]:
    """Steps with both current-density profiles cached against
    ``coords_var`` ("Psi_N" or "R"; analyse --diag re_current)."""
    from ashen.diagnostics import re_current as rc

    paths = _paths(run_dir)
    found = []
    for path in paths.postproc_dir.glob("*.npz"):
        match = re.fullmatch(rf"{re.escape(coords_var)}_recurrdens_midplane-outer_(\d+)", path.stem)
        if match:
            found.append(int(match.group(1)))
    return sorted(rc.current_density_series(paths, sorted(found), coords_var))


def re_current_figure(
    run_dir: Path | str, step: int | None = None, *, show=None, coords_var: str = "Psi_N",
    region: str = "domain",
):
    """Total, runaway and thermal current against time, and their densities
    against ``coords_var`` (psi_N or R) on the outer midplane at ``step``
    (default: the last one gathered). ``show``: which of "total", "re",
    "thermal" to draw (default: all three). ``region``: the totals over the
    whole grid ("domain", JOREK's Ip_tot/Ipre_tot) or inside the real
    plasma edge only ("plasma", re_current.plasma_share). See
    diagnostics.re_current for what the split means."""
    from matplotlib.figure import Figure

    from ashen.diagnostics import re_current as rc
    from ashen.plotting.re_current import SPECIES
    from ashen.plotting.re_current import re_current_figure as build

    paths = _paths(run_dir)
    steps = re_current_steps(run_dir, coords_var)
    fig = Figure(figsize=(14, 4.6), layout="constrained")
    edge = _real_psi_edge(paths)
    try:
        f0 = _f0(Path(run_dir))
    except Exception:
        f0 = None                        # then F0/(|B| R) is taken as 1 in the RE share
    totals = rc.current_totals(paths, steps, rc.vpar_re_sign(paths), region=region,
                               real_psi_edge=edge, F0=f0)
    title = ("Current through the poloidal plane" if region == "domain"
             else f"Current inside the plasma edge (ψ_N ≤ {edge:.3g})")
    build(fig, totals, rc.current_density_series(paths, steps, coords_var), step=step,
          real_psi_edge=edge, show=SPECIES if show is None else show, totals_title=title)
    if np.isfinite(totals.total).any():   # the left panel drew the totals
        by_time = bool(np.isfinite(totals.time).all()) and len(totals.steps) > 0
        _step_time_axis(fig.axes[0], run_dir, "time" if by_time else "step")
    return fig


def re_current_ratio_figure(run_dir: Path | str, *, coords_var: str = "Psi_N"):
    """thermal / runaway current density against time and ``coords_var``
    (psi_N or R), as a colour map over every gathered step, with l_i
    against time underneath and the edge q under that (plotting.re_current)."""
    from matplotlib.figure import Figure

    from ashen.diagnostics import re_current as rc
    from ashen.plotting.re_current import has_q_edge, ratio_map_figure

    paths = _paths(run_dir)
    steps = re_current_steps(run_dir, coords_var)
    ratio_map = rc.current_ratio_map(rc.current_density_series(paths, steps, coords_var))
    totals = rc.current_totals(paths, ratio_map.steps, None)
    try:
        f0 = _f0(Path(run_dir))
    except Exception:
        f0 = None                        # then only JOREK's own li3 is drawn
    li = li_series(paths, ratio_map.steps, f0=f0)
    fig = Figure(figsize=(9, 7.6 if has_q_edge(li) else 6.2), layout="constrained")
    ratio_map_figure(fig, ratio_map, totals.time, real_psi_edge=_real_psi_edge(paths), li=li)
    if len(ratio_map.steps) >= 2:          # else the figure holds only a message
        by_time = bool(np.isfinite(np.asarray(totals.time, dtype=float)).all())
        _step_time_axis(fig.axes[0], run_dir, "time" if by_time else "step")
    return fig


def temperature_figure(
    core: float, edge: float, alpha: float, beta: float, rho_const: float, *,
    inputs: tuple[np.ndarray, np.ndarray] | None = None, inputs_label: str = "T_prof.dat",
):
    """The parametric temperature profile and, with the density held at
    ``rho_const``, the pressure it makes. ``inputs`` (temperature_inputs)
    draws the folder's own profile underneath in grey."""
    from matplotlib.figure import Figure

    far = 1.0 if inputs is None else max(1.0, float(inputs[0].max()))
    psi_n = np.linspace(0.0, far, 300)
    t_eV = cur.parametric_temperature(psi_n, core, edge, alpha, beta)
    to_pa = rho_const * ELEMENTARY_CHARGE              # p = n (Te + Ti)

    fig = Figure(figsize=(12, 4.2), layout="constrained")
    ax_t, ax_p = fig.subplots(1, 2)
    for ax, scale, ylabel, title in (
        (ax_t, 1.0, r"$T_e + T_i$ [eV]", "Temperature"),
        (ax_p, to_pa, "p [Pa]", f"Pressure at n = {rho_const:.3g} m$^{{-3}}$"),
    ):
        if inputs is not None:
            ax.plot(inputs[0], inputs[1] * scale, color=_GREY, lw=3, alpha=0.6, label=inputs_label)
        ax.plot(psi_n, t_eV * scale, color=_BLUE, lw=2, label="these values")
        if far > 1.0:
            ax.axvline(1.0, color=_GREY, lw=1, ls="--")
        ax.set_ylim(bottom=0.0)
        _style(ax, r"$\psi_N$ (plasma)", ylabel, title)
        ax.legend(frameon=False, labelcolor=_INK, fontsize=8)
    return fig


def draw_energies(ax, live, *, log: bool | None = None) -> None:
    """One live-data quantity (diagnostics.live_data.LiveData) against time,
    a line per toroidal harmonic, as util/plot_live_data.sh draws it."""
    log = live.logy if log is None else log
    for i, label in enumerate(live.labels):
        y = live.values[:, i]
        if log:
            y = np.where(y > 0, y, np.nan)       # a log axis has no zero
        ax.plot(live.x, y, lw=1.5, label=f"${label}$" if "{" in label else label)
    if log:
        ax.set_yscale("log")
    _style(ax, live.xlabel, live.ylabel, live.quantity.replace("_", " "))
    ax.legend(frameon=False, labelcolor=_INK, fontsize=8)


def energies_figure(run_dir: Path | str, quantity: str = "magnetic_energies", *,
                    log: bool | None = None):
    """A quantity of the run's ``macroscopic_vars.dat`` against time: by
    default the magnetic energy of each toroidal harmonic, what
    ``plot_live_data.sh -q magnetic_energies`` shows. ``log`` None follows
    the file's own choice of axis."""
    from matplotlib.figure import Figure

    from ashen.diagnostics.live_data import LIVE_DATA_FILE, read_live_data

    fig = Figure(figsize=(9, 4.6), layout="constrained")
    ax = fig.subplots()
    try:
        draw_energies(ax, read_live_data(Path(run_dir) / LIVE_DATA_FILE, quantity), log=log)
        _step_time_axis(ax, run_dir, "time")
    except (OSError, ValueError) as exc:
        ax.text(0.5, 0.5, str(exc), ha="center", transform=ax.transAxes, wrap=True, fontsize=9)
    return fig


# --- notebook wrappers ----------------------------------------------------------


def _widgets():
    try:
        import ipywidgets
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "the viewer's interactive views need ipywidgets "
            "(pip install --user ipywidgets ipykernel)"
        ) from exc
    return ipywidgets


def _canvas(w):
    """Where _show puts a figure."""
    return w.VBox([])


def _show(canvas, make_figure) -> None:
    """Draw ``make_figure()`` into a _canvas, replacing what was there.

    The figure goes in as a PNG Image widget, not through an Output widget:
    VS Code shows what an Output widget captures while its cell runs a second
    time, below the widgets.
    """
    import io

    w = _widgets()
    plt = _plt()
    try:
        fig = make_figure()
    except Exception as exc:  # a view should say what is missing, not die
        canvas.children = (w.HTML(
            f"<pre>{html.escape(type(exc).__name__)}: {html.escape(str(exc))}</pre>"
        ),)
        return
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=_FIGURE_DPI)
    plt.close(fig)
    width = f"{fig.get_figwidth() * 96:.0f}px"   # the size an inline figure has
    canvas.children = (w.Image(value=buffer.getvalue(), format="png",
                               layout=w.Layout(width=width, max_width="100%")),)


class _Log:
    """Where a button's messages go: ``with log:`` empties it and then shows
    what is printed, line by line as it comes.

    An HTML widget whose text is set, not an Output widget: in VS Code an
    Output widget can keep what it should have cleared and show a message
    several times.
    """

    def __init__(self, w):
        self.widget = w.HTML()
        self.text = ""

    def write(self, text: str) -> int:
        self.text += text
        self.widget.value = (
            f"<pre style='margin:2px 0;white-space:pre-wrap'>{html.escape(self.text)}</pre>"
        )
        return len(text)

    def flush(self) -> None:
        pass

    def __enter__(self):
        import contextlib

        self.text, self.widget.value = "", ""
        self._redirect = contextlib.redirect_stdout(self)
        self._redirect.__enter__()
        return self

    def __exit__(self, *exc):
        return self._redirect.__exit__(*exc)


def _live_figure(w, figsize):
    """(figure, widget showing it, draw()) for a figure that is updated in
    place. With ipympl installed the widget holds its canvas: zoom and pan
    with the mouse from the toolbar, and a draw sends only the new image.
    Without it the widget holds a PNG that draw() renders again, with a note
    saying so. Either way the figure is the widget's first child.
    """
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, layout="constrained")
    try:
        from ipympl.backend_nbagg import Canvas, FigureManager
    except ImportError:
        image = w.Image(format="png", layout=w.Layout(width=f"{figsize[0] * 96:.0f}px",
                                                      max_width="100%"))
        note = w.HTML("<small>For zoom and pan: <code>pip install --user ipympl</code>, "
                      "then restart the kernel.</small>")

        def draw():
            import io

            buffer = io.BytesIO()
            fig.savefig(buffer, format="png", dpi=_FIGURE_DPI)
            image.value = buffer.getvalue()

        return fig, w.VBox([image, note]), draw

    canvas = Canvas(fig)
    manager = FigureManager(canvas, 0)
    canvas.header_visible = False
    canvas.footer_visible = True       # the cursor's x, y
    canvas.toolbar_position = "top"

    # A failure while handling the mouse or the toolbar is otherwise silent:
    # the figure just does not respond. Say what failed, under the figure.
    problem, handle = w.HTML(), manager.handle_json

    def handle_json(content):
        try:
            return handle(content)
        except Exception as exc:
            import ipympl
            import matplotlib

            problem.value = (
                "<small style='color:#c8442f'>The figure could not handle "
                f"<code>{html.escape(str(content.get('type')))}</code>: "
                f"{html.escape(type(exc).__name__)}: {html.escape(str(exc))} "
                f"(matplotlib {matplotlib.__version__}, ipympl {ipympl.__version__}). If the two "
                "do not go together: <code>pip install --user -U ipympl matplotlib</code>, "
                "then restart the kernel.</small>")
            raise

    manager.handle_json = handle_json
    return fig, w.VBox([canvas, problem]), canvas.draw_idle


def _gathering(w, label: str, action, build):
    """``build()``'s view under a button that runs ``action()`` (printing
    into a log) and then builds the view again from what is now on disk."""
    button = w.Button(description=label, layout=w.Layout(width="auto"),
                      tooltip="Runs in this notebook until it is done")
    log, holder = _Log(w), w.VBox([build()])

    def on_click(_):
        button.disabled = True
        try:
            with log:
                try:
                    action()
                except Exception as exc:
                    print(f"{type(exc).__name__}: {exc}")
            holder.children = (build(),)
        finally:
            button.disabled = False

    button.on_click(on_click)
    return w.VBox([button, log.widget, holder])


def _slider(w, value, lo, hi, step, name):
    # One per row at a comfortable width: three abreast leaves each too short
    # to set a value to two decimals with the mouse.
    return w.FloatSlider(value=value, min=lo, max=hi, step=step, description=name,
                         continuous_update=False, readout_format=".2f",
                         layout=w.Layout(width="min(720px, 95%)", height="36px"),
                         style={"description_width": "70px"})


def profile_tuner(run_dir: Path | str = ".", *, step: int = 0, site=None):
    """Sliders for q0, l_i and qa (edge q) of the case's shotfile.

    **Save to shotfile** writes the three values (and ``ffprime_method =
    "q_li"``) into ``shotfile.py``. **Reset to shotfile** puts the sliders back
    to the values saved there. **Regenerate inputs** then prepares the run
    folder from the shotfile, as ``run_jorek shotfile.py`` does, without
    submitting anything. A yellow band says when the sliders are not saved,
    or the input files were made for other values (tuner_status); a red one
    when the folder's name gives other values (folder_name_mismatches). If the equilibrium at ``step`` has q-profile and
    zeroD caches, what JOREK achieved is drawn next to what is requested.
    """
    w = _widgets()
    run_dir = Path(run_dir).resolve()
    shotfile = run_dir / "shotfile.py"
    params = load_shotfile(shotfile)
    if site is None:
        site = _find_site(run_dir)
    geometry = plasma_geometry(run_dir, site, params)
    paths = _paths(run_dir)
    try:
        achieved = achieved_q_li(paths, step, f0=geometry.B0 * geometry.R0)
    except Exception:
        achieved = None

    def current_inputs():
        made = input_profile(run_dir, geometry)
        try:
            method = load_shotfile(shotfile).ffprime_method
        except ShotfileError:
            method = params.ffprime_method
        return made, f"ffprime_prof.dat ({method})"

    # Without saved values the sliders start on the profile the folder has,
    # so a "castor" run opens with the model lying near its own profile.
    have, _ = current_inputs()
    start = (
        params.current_q0 or (have.q[0] if have else achieved.q0 if achieved else 1.0),
        params.current_li or (have.li if have else achieved.li if achieved else 1.2),
        params.current_qa or (have.q[-1] if have else achieved.q_edge if achieved else 3.0),
    )
    q0 = _slider(w, start[0], 0.3, 4.0, 0.01, "q0")
    li = _slider(w, start[1], 0.55, 2.5, 0.01, "l_i")
    q_edge = _slider(w, start[2], 1.5, 10.0, 0.05, "qa")
    save = w.Button(description="Save to shotfile", button_style="primary")
    regenerate = w.Button(description="Regenerate inputs")
    reset = w.Button(description="Reset to shotfile", tooltip="Put the sliders back to shotfile.py's values")
    gather = w.Button(description=f"Gather JOREK's q-profile (step {step})",
                      layout=w.Layout(width="auto"),
                      tooltip="q-profile and zeroD of that step, for the JOREK: line")
    state = {"achieved": achieved}
    figure_out, log_out = _canvas(w), _Log(w)
    status = w.HTML()

    def refresh_status():
        # red: the folder is named for another profile; yellow: things not yet in step
        wrong_name = folder_name_mismatches(run_dir, q0.value, li.value, q_edge.value)
        notes = tuner_status(run_dir, q0.value, li.value, q_edge.value)
        status.value = "".join(
            '<div style="background:#f8d7da;border-left:4px solid #c8442f;color:#7a1f14;'
            f'padding:6px 10px;margin:3px 0;font-weight:600">&#9888; {html.escape(note)}</div>'
            for note in wrong_name
        ) + "".join(
            '<div style="background:#fff3cd;border-left:4px solid #d98a1f;color:#52514e;'
            f'padding:6px 10px;margin:3px 0">&#9888; {html.escape(note)}</div>'
            for note in notes
        )

    def redraw(*_):
        refresh_status()
        inputs, label = current_inputs()
        _show(figure_out, lambda: tuner_figure(
            q0.value, li.value, q_edge.value, geometry, achieved=state["achieved"],
            inputs=inputs, inputs_label=label))

    def on_save(_):
        with log_out:
            try:
                cur.solve_shape(q0.value, li.value, q_edge.value)
                set_shotfile_values(shotfile, {
                    "ffprime_method": "q_li",
                    "current_q0": round(q0.value, 4),
                    "current_li": round(li.value, 4),
                    "current_qa": round(q_edge.value, 4),
                })
            except (ShotfileError, ValueError) as exc:
                print(f"not saved: {exc}")
                return
            print(f"saved to {shotfile}: q0 = {q0.value:.4g}, l_i = {li.value:.4g}, "
                  f"qa = {q_edge.value:.4g}.")
        refresh_status()

    def on_regenerate(_):
        with log_out:
            if site is None:
                print("no site.toml found from here; run `run_jorek shotfile.py` in the run folder")
                return
            try:
                from ashen.runner import prepare_run

                result = prepare_run(load_shotfile(shotfile), site, run_dir)
            except Exception as exc:
                print(f"not regenerated: {type(exc).__name__}: {exc}")
                return
            print(f"run folder prepared ({len(result.actions)} steps): j_prof.dat, "
                  "ffprime_prof.dat, T/rho profiles, boundary and namelists rewritten.\n"
                  "Next, in the run folder:  run_jorek shotfile.py --run_eq")
        redraw()

    def on_reset(_):
        with log_out:
            try:
                now = load_shotfile(shotfile)
            except ShotfileError as exc:
                print(f"not reset: {exc}")
                return
            saved = (now.current_q0, now.current_li, now.current_qa)
            if None in saved:
                print("not reset: shotfile.py has no current_q0, current_li and current_qa yet")
                return
            for slider, value in zip((q0, li, q_edge), saved):
                # a value outside the slider's travel would be clipped silently
                slider.min, slider.max = min(slider.min, value), max(slider.max, value)
                slider.value = value
            print(f"sliders back to shotfile.py: q0 = {saved[0]:g}, l_i = {saved[1]:g}, "
                  f"qa = {saved[2]:g}")
        refresh_status()

    def on_gather(_):
        with log_out:
            print("\n".join(gather_step_caches(run_dir, step)))
            try:
                state["achieved"] = achieved_q_li(_paths(run_dir), step, f0=geometry.B0 * geometry.R0)
            except Exception as exc:
                print(f"could not read them back: {type(exc).__name__}: {exc}")
        redraw()

    for slider in (q0, li, q_edge):
        slider.observe(redraw, names="value")
    save.on_click(on_save)
    regenerate.on_click(on_regenerate)
    reset.on_click(on_reset)
    gather.on_click(on_gather)
    redraw()
    return w.VBox([w.VBox([q0, li, q_edge]), w.HBox([save, regenerate, reset, gather]), status, log_out.widget,
                   figure_out])


def boundary_view(run_dir: Path | str = "."):
    """The run's boundaries (no controls)."""
    w = _widgets()
    out = _canvas(w)
    _show(out, lambda: boundary_figure(run_dir))
    return out


def equilibrium_view(run_dir: Path | str = "."):
    """psi_N map, q and j of a restart, with a step selector."""
    w = _widgets()
    steps = restart_steps(Path(run_dir))
    if not steps:
        return w.HTML(f"no restart files in {Path(run_dir).resolve()}")
    step = w.SelectionSlider(options=steps, value=steps[0], description="step",
                             continuous_update=False)
    gather = w.Button(description="Gather q-profile + zeroD for this step",
                      layout=w.Layout(width="auto"))
    out, log = _canvas(w), _Log(w)

    def redraw(*_):
        _show(out, lambda: equilibrium_figure(run_dir, step.value))

    def on_gather(_):
        with log:
            print("\n".join(gather_step_caches(run_dir, step.value)))
        redraw()

    step.observe(redraw, names="value")
    gather.on_click(on_gather)
    redraw()
    return w.VBox([w.HBox([step, gather]), log.widget, out])


def four_view(run_dir: Path | str = ".", *, variable: str = "Psi"):
    """Mode amplitudes and radial structure of one jorek2_four ``variable``
    (Psi unless another is named), with a step selector
    and a checkbox per mode (four_view_modes: by the shotfile's qa), under a
    button that runs ``analyse --diag four`` for this run.

    The modes are read once (load_four_data); a control then
    updates the one figure (FourPlot) instead of drawing a new one. With
    ipympl installed the figure can be zoomed and panned with the mouse.
    """
    w = _widgets()

    def build():
        steps = four_steps(run_dir)
        if not steps:
            return w.HTML("no jorek2_four cache yet")
        paths = _paths(run_dir)
        variables = sorted({key[0] for key in fc.list_keys(paths.four_cache(steps[-1]))})
        if variable not in variables:
            return w.HTML(f"no {html.escape(variable)} in the jorek2_four cache; it holds "
                          f"{html.escape(', '.join(variables))}")
        step = w.SelectionSlider(options=steps, value=steps[-1], description="step",
                                 continuous_update=False)
        log = w.Checkbox(value=True, description="log amplitudes", indent=False,
                         layout=w.Layout(width="auto"))
        log_radial = w.Checkbox(value=False, description="log radial structure", indent=False,
                                layout=w.Layout(width="auto"))
        amplitude = w.ToggleButtons(
            options=[("max over radius", False), ("at q = m/n surface", True)], value=False,
            description="amplitude", style={"button_width": "auto"},
            tooltips=["each mode's largest |c| anywhere on the radius",
                      "each mode's |c| on its own rational surface (needs q-profile caches)"])
        note = w.HTML()
        boxes = w.HBox([], layout=w.Layout(flex_flow="row wrap"))
        reset = w.Button(description="Reset view", layout=w.Layout(width="auto"),
                         tooltip="Back to limits that follow the data, after zooming")
        holder = w.VBox([])
        state = {}
        edge = _real_psi_edge(paths)

        def visible():
            return [box.mode for box in boxes.children if box.value]

        def load(*_):
            """The modes into memory and a new figure: the slow step, done
            once. Everything else updates that figure."""
            modes = four_view_modes(run_dir, variable)
            palette = _plt().get_cmap("tab20").colors
            colors = {
                mode: "#%02x%02x%02x" % tuple(round(255 * c) for c in palette[i % len(palette)])
                for i, mode in enumerate(modes)
            }
            made = []
            for n, m in modes:
                box = w.Checkbox(value=True, description=f"{m}/{n}", indent=False,
                                 layout=w.Layout(width="70px"))
                box.mode = (n, m)
                box.observe(lambda _: update(lambda plot: plot.set_visible(visible())), names="value")
                made.append(box)
            boxes.children = made
            try:
                data = load_four_data(run_dir, variable, modes)
                fig, widget, state["draw"] = _live_figure(w, _FOUR_FIGSIZE)
                state["plot"] = FourPlot(fig, data, step=step.value, colors=colors, log=log.value,
                                         log_radial=log_radial.value, real_psi_edge=edge,
                                         rational=amplitude.value)
                _step_time_axis(state["plot"].ax_t, run_dir, "step")
            except Exception as exc:  # say what is missing, do not die
                state.pop("plot", None)
                holder.children = (w.HTML(
                    f"<pre>{html.escape(type(exc).__name__)}: {html.escape(str(exc))}</pre>"),)
                return
            holder.children = (widget,)
            state["draw"]()

        def update(change):
            if "plot" in state:
                change(state["plot"])
                state["draw"]()
            explain()

        def explain():
            """Say so when the rational amplitude has nothing to show."""
            note.value = ""
            if amplitude.value and "plot" in state:
                data = state["plot"].data
                if not any(np.isfinite(values).any() for values in data.rational.values()):
                    note.value = (
                        "<small>No amplitude on a rational surface: these steps have no "
                        "q-profile cache (<code>analyse --diag four</code> gathers them), or q "
                        "never reaches m/n for these modes.</small>")

        step.observe(lambda _: update(lambda plot: plot.set_step(step.value)), names="value")
        for control in (log, log_radial):
            control.observe(
                lambda _: update(lambda plot: plot.set_log(log.value, log_radial.value)), names="value")
        reset.on_click(lambda _: update(lambda plot: plot.reset_view()))
        amplitude.observe(
            lambda _: update(lambda plot: plot.set_rational(amplitude.value)), names="value")
        load()
        explain()
        return w.VBox([w.HBox([step, log, log_radial, reset]),
                       w.HBox([w.HTML("modes m/n:&nbsp;"), boxes]), w.HBox([amplitude, note]),
                       holder])

    return _gathering(w, "Run analyse --diag four", lambda: run_analyse(run_dir, ["four"]), build)


def profiles_view(run_dir: Path | str = "."):
    """Cached radial profiles, with variable and step selectors, under a
    button that runs ``analyse --diag profiles`` for this run."""
    w = _widgets()

    def build():
        available = profiles_available(run_dir)
        if not available:
            return w.HTML("no cached profiles yet")
        labels = {f"{k.var} vs {k.coords_var} ({k.tor_mode})": k for k in available}
        which = w.Dropdown(options=list(labels), description="profile",
                           layout=w.Layout(width="420px"))
        first = available[labels[which.value]]
        step = w.SelectionSlider(options=first, value=first[-1], description="step",
                                 continuous_update=False)
        out = _canvas(w)

        def redraw(*_):
            _show(out, lambda: profiles_figure(run_dir, labels[which.value], step=step.value))

        def on_which(_):
            steps = available[labels[which.value]]
            step.options = steps
            step.value = steps[-1]
            redraw()

        which.observe(on_which, names="value")
        step.observe(redraw, names="value")
        redraw()
        return w.VBox([w.HBox([which, step]), out])

    return _gathering(
        w, "Run analyse --diag profiles", lambda: run_analyse(run_dir, ["profiles"]), build
    )


#: The sections of case_viewer, in order: (heading, note under it, the view).
#: A new view is added here, and so appears in every run folder's notebook.
_SECTIONS = [
    (
        "Current profile from q0, l_i, qa",
        "<b>Save to shotfile</b> writes the three values and <code>ffprime_method = \"q_li\"</code> "
        "into <code>shotfile.py</code>; <b>Regenerate inputs</b> then rewrites this folder's input "
        "files from the shotfile. A yellow band says when the two are out of step. The grey "
        "profile is the one in this folder's <code>ffprime_prof.dat</code>.",
        lambda run_dir, step: profile_tuner(run_dir, step=step),
    ),
    (
        "Temperature profile from T_core, T_edge, T_alpha, T_beta",
        "T = T_edge + (T_core &minus; T_edge)&middot;(1 &minus; &psi;<sub>N</sub><sup>T_alpha</sup>)"
        "<sup>T_beta</sup>, in eV (Te + Ti). <b>Save to shotfile</b> writes the four values and "
        "<code>T_method = \"parametric\"</code>; <b>Regenerate inputs</b> then rewrites this "
        "folder's input files. The grey profile is the one in this folder's "
        "<code>T_prof.dat</code>.",
        lambda run_dir, step: temperature_tuner(run_dir),
    ),
    ("Boundaries", "", lambda run_dir, step: boundary_view(run_dir)),
    (
        "Equilibrium",
        "Contours are drawn on the grid nodes: good for looking, not for measuring.",
        lambda run_dir, step: equilibrium_view(run_dir),
    ),
    (
        "Steps to analyse (cases.toml)",
        "Which restart steps <code>analyse</code> and <code>plot</code> use for this run: every "
        "<i>step size</i>-th step from the <i>start step</i> to the last restart. "
        "<b>Save to cases.toml</b> writes "
        "that as this case's <code>steps</code>; restarts written later are picked up without "
        "saving again. Below, Poincaré tracing (slow) can have steps of its own, set the same "
        "way; <b>Copy from case steps</b> starts them from the case's.",
        lambda run_dir, step: steps_view(run_dir),
    ),
    (
        "Magnetic energies (live data)",
        "The magnetic energy of each toroidal harmonic against time, from "
        "<code>macroscopic_vars.dat</code>, as <code>plot_live_data.sh -q magnetic_energies</code> "
        "shows it. <b>Reload</b> reads the file again for a run still going.",
        lambda run_dir, step: energies_view(run_dir),
    ),
    (
        "Poincaré plots (analyse --diag poincare)",
        "Every step with a Poincaré cache. <b>&#9664;</b> and <b>&#9654;</b> step through them; "
        "each field line's punctures are coloured by the &psi;<sub>N</sub> it started from.",
        lambda run_dir, step: poincare_view(run_dir),
    ),
    ("Fourier modes (analyse --diag four)", "", lambda run_dir, step: four_view(run_dir)),
    ("Radial profiles (analyse --diag profiles)", "", lambda run_dir, step: profiles_view(run_dir)),
    (
        "Runaway density (from the restart files)",
        "The RE fluid's density on the grid nodes, read from the restart itself: nothing is "
        "gathered. Grey lines are the axisymmetric &psi;<sub>N</sub>; the colour scale is the first "
        "restart's at every step, so lost runaways show as a dimmer map. Good for looking, not "
        "for measuring.",
        lambda run_dir, step: re_density_view(run_dir),
    ),
    (
        "Which term moves the runaway density (from the restart files)",
        "Where n<sub>RE</sub> actually changes between restarts, against where its equation's "
        "E&times;B and parallel-streaming terms say it should, <b>compared by position</b>: each "
        "map on its own scale, r the signed pattern correlation. The terms as written can be many "
        "orders stronger than the change seen, so read the shapes and r, not the amounts. A "
        "time difference over restarts far apart blurs moving structures (the title says how far "
        "the flow moves).",
        lambda run_dir, step: re_balance_view(run_dir),
    ),
    (
        "Runaway and thermal current (analyse --diag re_current)",
        "Thermal = total &minus; runaway, the current JOREK's resistivity acts on. Densities are "
        "a cut along the outer midplane, not a flux-surface average.",
        lambda run_dir, step: re_current_view(run_dir),
    ),
]


def case_viewer(run_dir: Path | str = ".", *, step: int = 0):
    """Every view of a run folder on one page, each under its heading.

    ``step`` is the restart whose q-profile the tuner shows as JOREK's
    result. A view that fails says so in its place and the others still draw.
    """
    w = _widgets()
    run_dir = Path(run_dir).resolve()
    children = [w.HTML(f"<h2>Case viewer</h2><code>{html.escape(str(run_dir))}</code>")]
    for title, note, build in _SECTIONS:
        children.append(w.HTML(f"<h3>{html.escape(title)}</h3>{note}"))
        try:
            children.append(build(run_dir, step))
        except Exception as exc:  # one broken view must not hide the rest
            children.append(w.HTML(
                f"<pre style='color:{_RED}'>{html.escape(type(exc).__name__)}: "
                f"{html.escape(str(exc))}</pre>"
            ))
    return w.VBox(children)


def poincare_steps(run_dir: Path | str) -> list[int]:
    """Steps with a Poincare cache (analyse --diag poincare)."""
    from ashen.diagnostics.cached_steps import cached_steps

    return cached_steps("poincare", None, _paths(run_dir))


def poincare_figure(run_dir: Path | str, step: int, *, point_size: float = 0.1):
    """One step's cached Poincare punctures (plotting.poincare.draw_poincare,
    as `plot --diag poincare` draws them), with the plasma and grid
    boundaries, and the step's time when its zeroD cache has one."""
    from matplotlib.figure import Figure

    from ashen.diagnostics.poincare_cache import read_step
    from ashen.plotting.poincare import draw_poincare
    from ashen.postproc import read_zeroD

    paths = _paths(run_dir)
    records = read_step(paths, step)
    if not records:
        raise ValueError(f"no Poincare cache for step {step}")
    fig = Figure(figsize=(7.5, 7.5), layout="constrained")
    ax = fig.subplots()
    draw_poincare(ax, records, s=point_size)
    _draw_boundaries(ax, case_boundaries(run_dir), only=("plasma", "JOREK grid"))
    when = ""
    try:
        when = f", t = {read_zeroD(paths.zero_d(step))['Time'] * 1e3:.4g} ms"
    except (OSError, ValueError, KeyError):
        pass
    punctures = sum(len(record.R) for record in records.values())
    starts = len({key.psi_n for key in records})
    _style(ax, "R [m]", "Z [m]", f"Poincaré, step {step}{when}")
    ax.text(0.01, 0.01, f"{len(records)} field lines from {starts} psi_N, "
            f"{punctures} punctures", transform=ax.transAxes, fontsize=8, color=_INK)
    return fig


def poincare_view(run_dir: Path | str = "."):
    """The cached Poincare plots one step at a time: a step slider with
    previous / next buttons and a point size, under a button that runs
    ``analyse --diag poincare`` for this run."""
    w = _widgets()

    def build():
        steps = poincare_steps(run_dir)
        if not steps:
            return w.HTML("no Poincaré cache yet")
        step = w.SelectionSlider(options=steps, value=steps[-1], description="step",
                                 continuous_update=False, layout=w.Layout(width="420px"))
        back = w.Button(description="◀", layout=w.Layout(width="40px"), tooltip="previous step")
        forward = w.Button(description="▶", layout=w.Layout(width="40px"), tooltip="next step")
        size = w.FloatLogSlider(value=0.1, base=10, min=-2, max=1, step=0.25,
                                description="point size", continuous_update=False,
                                readout_format=".2g")
        out = _canvas(w)

        def redraw(*_):
            _show(out, lambda: poincare_figure(run_dir, step.value, point_size=size.value))

        def move(by):
            at = steps.index(step.value) + by
            if 0 <= at < len(steps):
                step.value = steps[at]

        back.on_click(lambda _: move(-1))
        forward.on_click(lambda _: move(+1))
        for control in (step, size):
            control.observe(redraw, names="value")
        redraw()
        return w.VBox([w.HBox([back, step, forward, size]), out])

    return _gathering(
        w, "Run analyse --diag poincare", lambda: run_analyse(run_dir, ["poincare"]), build
    )


def re_density_view(run_dir: Path | str = "."):
    """The runaway density map (re_density_figure) with a step selector, a
    toroidal angle, a switch to the n > 0 part alone and the E x B flow
    over the map."""
    w = _widgets()
    steps = restart_steps(Path(run_dir))
    if not steps:
        return w.HTML(f"no restart files in {Path(run_dir).resolve()}")
    if not _has_re_fluid(_paths(run_dir)):
        return w.HTML("in_main sets no RE-fluid field (" + ", ".join(_RE_FLUID_FIELDS)
                      + "): not a run with the RE fluid")
    step = w.SelectionSlider(options=steps, value=steps[-1], description="step",
                             continuous_update=False)
    phi = w.IntSlider(value=0, min=0, max=355, step=5, description="φ [°]",
                      continuous_update=False)
    part = w.Checkbox(value=False, description="n > 0 part only", indent=False,
                      layout=w.Layout(width="auto"))
    flow = w.Dropdown(options=[("off", None)] + [(label, key) for key, label in FLOW_CHOICES.items()],
                      value=None, description="E×B flow", layout=w.Layout(width="auto"))
    out = _canvas(w)

    def redraw(*_):
        _show(out, lambda: re_density_figure(run_dir, step.value, phi=phi.value,
                                             perturbation=part.value, flow=flow.value))

    for control in (step, phi, part, flow):
        control.observe(redraw, names="value")
    redraw()
    return w.VBox([w.HBox([step, phi, part, flow]), out])


def _steps_summary(steps: list[int]) -> str:
    """'61 steps: 0, 200, 400, ..., 11800, 12000'."""
    if not steps:
        return "no steps"
    shown = [str(s) for s in steps]
    if len(shown) > 7:
        shown = shown[:4] + ["&hellip;"] + shown[-2:]
    return f"{len(steps)} step{'s' if len(steps) != 1 else ''}: " + ", ".join(shown)


def steps_view(run_dir: Path | str = "."):
    """Set this case's ``steps`` in the campaign's cases.toml from a start
    step and a step size: ``{ start = <start>, step = <size> }``, which
    ashen.cases reads as every restart at start, start + size, ..., up to
    the run's last restart.

    Shows the entry as it is now and what the chosen values would give
    before anything is written. A case not yet in cases.toml is added.

    Below it, the same for the Poincare steps alone,
    ``[cases."<name>".poincare] steps = { start, step }``: tracing field
    lines is slow, so ``analyse --diag poincare`` can take fewer steps than
    the rest. **Copy from case steps** fills its boxes with the case's.
    """
    import tomllib

    from ashen import cases
    from ashen.cases_edit import format_steps_table, set_case_steps
    from ashen.padding import restart_steps

    w = _widgets()
    run_dir = Path(run_dir).resolve()
    try:
        root, name = _campaign(run_dir)
    except ShotfileError as exc:
        return w.HTML(f"<pre>{html.escape(str(exc))}</pre>")
    path = root / "cases.toml"
    DIAG = "poincare"

    def resolve(spec):
        return cases._steps_from_spec(spec, case_name=name, source=path, run_dir=run_dir)

    def entry():
        """(the case's own steps, [defaults]' steps, diags with their own steps)."""
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        raw = data.get("cases", {}).get(name)
        own = None if raw is None else raw.get("steps")
        overrides = sorted(
            key for key, value in (raw or {}).items()
            if isinstance(value, dict) and "steps" in value
        )
        return raw is not None, own, data.get("defaults", {}).get("steps"), overrides

    def poincare_entry():
        """The case's [cases.NAME.poincare] steps, or None."""
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        sub = data.get("cases", {}).get(name, {}).get(DIAG)
        return sub.get("steps") if isinstance(sub, dict) else None

    available = restart_steps(run_dir)
    spacing = min((b - a for a, b in zip(available, available[1:])), default=1)
    try:
        _, own, _, _ = entry()
    except Exception:
        own = None
    try:
        own_poincare = poincare_entry()
    except Exception:
        own_poincare = None

    def boxes(saved, fallback):
        """(start step, step size) boxes at a saved range table's values,
        else at ``fallback``'s."""
        saved = saved if isinstance(saved, dict) else {}
        first, every = saved.get("start"), saved.get("step")
        start = w.BoundedIntText(
            value=first if isinstance(first, int) and first >= 0 else fallback[0],
            min=0, max=10**9, step=spacing, description="start step",
            layout=w.Layout(width="200px"))
        size = w.BoundedIntText(
            value=every if isinstance(every, int) and every >= 1 else fallback[1],
            min=1, max=10**9, step=spacing, description="step size",
            layout=w.Layout(width="200px"))
        return start, size

    start, size = boxes(own, (0, spacing))
    save = w.Button(description="Save to cases.toml", button_style="primary",
                    layout=w.Layout(width="auto"),
                    tooltip="Writes this case's steps; the rest of the file stays as it is")
    now, preview, log = w.HTML(), w.HTML(), _Log(w)
    p_start, p_size = boxes(own_poincare, (start.value, size.value))
    p_copy = w.Button(description="Copy from case steps", layout=w.Layout(width="auto"),
                      tooltip="Sets these boxes to the case's start step and step size above")
    p_save = w.Button(description="Save Poincaré steps", button_style="primary",
                      layout=w.Layout(width="auto"),
                      tooltip=f"Writes [cases.\"{name}\".{DIAG}] steps; "
                              "the rest of the file stays as it is")
    p_now, p_preview, p_log = w.HTML(), w.HTML(), _Log(w)

    def spec():
        return {"start": int(start.value), "step": int(size.value)}

    def p_spec():
        return {"start": int(p_start.value), "step": int(p_size.value)}

    def refresh_now():
        code = html.escape(f'[cases."{name}"]')
        try:
            listed, own, default, overrides = entry()
            if own is not None:
                text = (f"<code>steps = {html.escape(_toml_value(own))}</code> &rarr; "
                        f"{_steps_summary(resolve(own))}")
            elif default is not None:
                text = (f"no <code>steps</code> of its own; <code>[defaults]</code> gives "
                        f"{_steps_summary(resolve(default))}")
            elif listed:
                text = "no <code>steps</code> yet"
            else:
                text = "not in the file yet: saving adds it"
            if overrides:
                text += ("<br>These diags have their own steps, which saving does not change: "
                         + ", ".join(f"<code>{html.escape(d)}</code>" for d in overrides))
        except Exception as exc:
            text = (f"<span style='color:{_RED}'>{html.escape(type(exc).__name__)}: "
                    f"{html.escape(str(exc))}</span>")
        restarts = (f"{len(available)} restarts in this folder, {available[0]} to "
                    f"{available[-1]}" if available else "no restarts in this folder yet")
        now.value = (f"<code>{html.escape(str(path))}</code>, <code>{code}</code><br>"
                     f"now: {text}<br>{restarts}")

    def refresh_p_now():
        code = html.escape(f'[cases."{name}".{DIAG}]')
        try:
            steps = poincare_entry()
            if steps is not None:
                text = (f"<code>steps = {html.escape(_toml_value(steps))}</code> &rarr; "
                        f"{_steps_summary(resolve(steps))}")
            else:
                text = "no table of its own: Poincaré uses the case's steps"
        except Exception as exc:
            text = (f"<span style='color:{_RED}'>{html.escape(type(exc).__name__)}: "
                    f"{html.escape(str(exc))}</span>")
        p_now.value = (f"<b>Poincaré steps</b> (slow to trace, so they can be fewer), "
                       f"<code>{code}</code><br>now: {text}")

    def preview_line(chosen_spec):
        chosen = resolve(chosen_spec)
        line = (f"would write <code>steps = {html.escape(format_steps_table(chosen_spec))}</code> "
                f"&rarr; {_steps_summary(chosen)}")
        first, every = chosen_spec["start"], chosen_spec["step"]
        pattern = f"a multiple of {every}" if first == 0 else f"{first} plus a multiple of {every}"
        if available and first > available[-1]:
            line += (f"<br><span style='color:{_RED}'>the start step is after the last "
                     f"restart, {available[-1]}</span>")
        elif available and not chosen:
            line += f"<br><span style='color:{_RED}'>no restart is at {pattern}</span>"
        elif available and chosen[-1] != available[-1]:
            line += f"<br>the last restart, {available[-1]}, is not {pattern} and is left out"
        return line

    def refresh_preview(*_):
        preview.value = preview_line(spec())

    def refresh_p_preview(*_):
        p_preview.value = preview_line(p_spec())

    def on_save(_):
        with log:
            try:
                done = set_case_steps(path, name, spec())
            except Exception as exc:
                print(f"not saved: {exc}")
                return
            print(f"saved to {path}: steps = {format_steps_table(spec())} ({done}).")
        refresh_now()

    def on_copy(_):
        p_start.value, p_size.value = start.value, size.value

    def on_p_save(_):
        with p_log:
            try:
                done = set_case_steps(path, name, p_spec(), diag=DIAG)
            except Exception as exc:
                print(f"not saved: {exc}")
                return
            print(f"saved to {path}: [{DIAG}] steps = {format_steps_table(p_spec())} ({done}).")
        refresh_now()
        refresh_p_now()

    for control in (start, size):
        control.observe(refresh_preview, names="value")
    for control in (p_start, p_size):
        control.observe(refresh_p_preview, names="value")
    save.on_click(on_save)
    p_copy.on_click(on_copy)
    p_save.on_click(on_p_save)
    refresh_now()
    refresh_preview()
    refresh_p_now()
    refresh_p_preview()
    poincare = w.VBox([p_now, w.HBox([p_start, p_size, p_copy, p_save]), p_preview, p_log.widget],
                      layout=w.Layout(margin="10px 0 0 0"))
    return w.VBox([now, w.HBox([start, size, save]), preview, log.widget, poincare])


def _toml_value(value) -> str:
    """A steps value (list, range table or a mix) as one line of TOML."""
    if isinstance(value, dict):
        if not value:
            return "{}"
        return "{ " + ", ".join(f"{k} = {_toml_value(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        items = [_toml_value(v) for v in value]
        if len(items) > 9:
            items = items[:5] + ["..."] + items[-2:]
        return "[" + ", ".join(items) + "]"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def re_current_view(run_dir: Path | str = "."):
    """Runaway and thermal current (re_current_figure) with a switch between
    psi_N and R as the radial coordinate, a step selector and a checkbox per
    current (total, runaway, thermal), under a button that runs
    ``analyse --diag re_current`` for this run."""
    w = _widgets()

    def build():
        available = {c: re_current_steps(run_dir, c) for c in ("Psi_N", "R")}
        if not any(available.values()):
            return w.HTML("no currdens / recurrdens profiles yet (a run with the RE fluid only)")
        first = "Psi_N" if available["Psi_N"] else "R"
        coords = w.ToggleButtons(
            options=[("ψ_N", "Psi_N"), ("R", "R")], value=first, style={"button_width": "50px"},
            tooltips=["against JOREK-grid psi_N", "against major radius R [m]"])
        steps = available[first]
        step = w.SelectionSlider(options=steps, value=steps[-1], description="step",
                                 continuous_update=False)
        boxes = []
        for name, label in (("total", "total"), ("re", "runaway"), ("thermal", "thermal")):
            box = w.Checkbox(value=True, description=label, indent=False,
                             layout=w.Layout(width="auto"))
            box.species = name
            boxes.append(box)
        region = w.ToggleButtons(
            options=[("whole domain", "domain"), ("inside plasma", "plasma")], value="domain",
            style={"button_width": "100px"},
            tooltips=["JOREK's Ip_tot / Ipre_tot: the whole grid, vacuum region included",
                      "only the current inside the real plasma edge (real_psi_edge)"])
        out, ratio = _canvas(w), _canvas(w)

        def redraw(*_):
            show = [box.species for box in boxes if box.value]
            _show(out, lambda: re_current_figure(run_dir, step.value, show=show,
                                                 coords_var=coords.value, region=region.value))

        def on_coords(_):
            chosen = available[coords.value]
            if not chosen:
                note = w.HTML(
                    f"no profiles against {coords.value} yet: add \"{coords.value}\" to this "
                    "case's <code>re_current_coords</code> in cases.toml and press "
                    "<b>Run analyse --diag re_current</b>")
                out.children, ratio.children = (note,), ()
                return
            # one redraw for the switch, not one per slider change it makes
            step.unobserve(redraw, names="value")
            step.options = chosen
            step.value = chosen[-1]
            step.observe(redraw, names="value")
            redraw()
            _show(ratio, lambda: re_current_ratio_figure(run_dir, coords_var=coords.value))

        for control in (step, region, *boxes):
            control.observe(redraw, names="value")
        coords.observe(on_coords, names="value")
        redraw()
        _show(ratio, lambda: re_current_ratio_figure(run_dir, coords_var=coords.value))
        return w.VBox([w.HBox([coords, region, step, *boxes]), out, ratio])

    return _gathering(
        w, "Run analyse --diag re_current", lambda: run_analyse(run_dir, ["re_current"]), build
    )


def temperature_tuner(run_dir: Path | str = ".", *, site=None):
    """Controls for the four numbers of ``T_method = "parametric"``
    (current_profile.parametric_temperature): boxes for T_core and T_edge
    [eV], sliders for T_alpha and T_beta.

    **Save to shotfile** writes them and ``T_method = "parametric"`` into
    ``shotfile.py``. **Reset to shotfile** puts the sliders back.
    **Regenerate inputs** prepares the run folder from the shotfile, as
    ``run_jorek shotfile.py`` does, without submitting anything. A yellow
    band says what is out of step (temperature_status). The folder's own
    ``T_prof.dat`` is drawn in grey, whatever made it.
    """
    w = _widgets()
    run_dir = Path(run_dir).resolve()
    shotfile = run_dir / "shotfile.py"
    params = load_shotfile(shotfile)
    if site is None:
        site = _find_site(run_dir)
    rho_const = params.rho_const

    # Without saved values the sliders start on the profile the folder has.
    have = temperature_inputs(run_dir, rho_const)
    if have is not None:
        on_axis, at_edge = float(have[1][0]), float(np.interp(1.0, have[0], have[1]))
    else:
        on_axis = at_edge = params.T_const or 20.0
    start = (params.T_core or on_axis, params.T_edge or at_edge, params.T_alpha, params.T_beta)

    def eV(value, name):
        # a box to type in, not a slider: temperatures of interest span
        # decades, and a typed value is kept exactly as typed
        return w.BoundedFloatText(value=value, min=1e-3, max=1e6, step=1.0,
                                  description=f"{name} [eV]",
                                  layout=w.Layout(width="260px"),
                                  style={"description_width": "100px"})

    core, edge = eV(start[0], "T_core"), eV(start[1], "T_edge")
    alpha = _slider(w, start[2], min(0.5, start[2]), max(12.0, start[2]), 0.1, "T_alpha")
    beta = _slider(w, start[3], min(0.5, start[3]), max(8.0, start[3]), 0.1, "T_beta")
    sliders = (core, edge, alpha, beta)
    save = w.Button(description="Save to shotfile", button_style="primary")
    regenerate = w.Button(description="Regenerate inputs")
    reset = w.Button(description="Reset to shotfile",
                     tooltip="Put the sliders back to shotfile.py's values")
    figure_out, log_out, status = _canvas(w), _Log(w), w.HTML()

    def values():
        # what would be written: a slider's own steps carry more digits than mean anything
        return tuple(float(f"{slider.value:.4g}") for slider in sliders)

    def refresh_status():
        status.value = "".join(
            '<div style="background:#fff3cd;border-left:4px solid #d98a1f;color:#52514e;'
            f'padding:6px 10px;margin:3px 0">&#9888; {html.escape(note)}</div>'
            for note in temperature_status(run_dir, *values())
        )

    def redraw(*_):
        refresh_status()
        try:
            method = load_shotfile(shotfile).T_method
        except ShotfileError:
            method = params.T_method
        _show(figure_out, lambda: temperature_figure(
            *values(), rho_const, inputs=temperature_inputs(run_dir, rho_const),
            inputs_label=f"T_prof.dat ({method})"))

    def on_save(_):
        with log_out:
            t_core, t_edge, t_alpha, t_beta = values()
            try:
                set_shotfile_values(shotfile, {
                    "T_method": "parametric", "T_core": t_core, "T_edge": t_edge,
                    "T_alpha": t_alpha, "T_beta": t_beta,
                })
            except (ShotfileError, ValueError) as exc:
                print(f"not saved: {exc}")
                return
            print(f"saved to {shotfile}: T_core = {t_core:g} eV, T_edge = {t_edge:g} eV, "
                  f"T_alpha = {t_alpha:g}, T_beta = {t_beta:g}.")
        refresh_status()

    def on_regenerate(_):
        with log_out:
            if site is None:
                print("no site.toml found from here; run `run_jorek shotfile.py` in the run folder")
                return
            try:
                from ashen.runner import prepare_run

                result = prepare_run(load_shotfile(shotfile), site, run_dir)
            except Exception as exc:
                print(f"not regenerated: {type(exc).__name__}: {exc}")
                return
            print(f"run folder prepared ({len(result.actions)} steps): T_prof.dat and every "
                  "other input file rewritten from shotfile.py.\n"
                  "Next, in the run folder:  run_jorek shotfile.py --run_eq")
        redraw()

    def on_reset(_):
        with log_out:
            try:
                now = load_shotfile(shotfile)
            except ShotfileError as exc:
                print(f"not reset: {exc}")
                return
            saved = (now.T_core, now.T_edge, now.T_alpha, now.T_beta)
            if None in saved:
                print("not reset: shotfile.py has no T_core and T_edge yet")
                return
            for slider, value in zip(sliders, saved):
                # a value outside the control's range would be clipped silently
                slider.min, slider.max = min(slider.min, value), max(slider.max, value)
                slider.value = value
            print("sliders back to shotfile.py: " + ", ".join(
                f"{name} = {value:g}" for name, value in
                zip(("T_core", "T_edge", "T_alpha", "T_beta"), saved)))
        refresh_status()

    for slider in sliders:
        slider.observe(redraw, names="value")
    save.on_click(on_save)
    regenerate.on_click(on_regenerate)
    reset.on_click(on_reset)
    redraw()
    return w.VBox([w.VBox([w.HBox([core, edge]), alpha, beta]),
                   w.HBox([save, regenerate, reset]), status, log_out.widget, figure_out])


def energies_view(run_dir: Path | str = ".", *, quantity: str = "magnetic_energies"):
    """JOREK's live data against time (energies_figure): the magnetic energy
    of each toroidal harmonic unless another ``quantity`` of
    ``macroscopic_vars.dat`` is named. **Reload** reads the file again, for
    a run still going. With ipympl the figure can be zoomed and panned.
    """
    from ashen.diagnostics.live_data import LIVE_DATA_FILE, read_live_data

    w = _widgets()
    path = Path(run_dir) / LIVE_DATA_FILE
    reload = w.Button(description="Reload", tooltip=f"Read {LIVE_DATA_FILE} again")
    log = w.Checkbox(value=True, description="log scale", indent=False,
                     layout=w.Layout(width="auto"))
    note, holder = w.HTML(), w.VBox([])
    state = {}

    def load(*_):
        try:
            live = read_live_data(path, quantity)
        except (OSError, ValueError) as exc:
            holder.children = (w.HTML(f"<pre>{html.escape(str(exc))}</pre>"),)
            note.value = ""
            return
        if "first" not in state:
            state["first"] = True
            log.value = live.logy           # start as plot_live_data would
        fig, widget, draw = _live_figure(w, (9, 4.6))
        ax = fig.subplots()
        draw_energies(ax, live, log=log.value)
        _step_time_axis(ax, run_dir, "time")
        holder.children = (widget,)
        draw()
        note.value = (f"<small>{len(live.x)} time steps, to {live.xlabel.split('[')[0].strip()} "
                      f"= {live.x[-1]:.4g}</small>")

    reload.on_click(load)
    load()
    log.observe(load, names="value")
    return w.VBox([w.HBox([reload, log, note]), holder])
