"""Populating a run folder and submitting JOREK jobs.

Turns the straight-line `Columbia/run_jorek.py` script into functions:
prepare_run (folder population, namelist writes, profile generation) and
submit_* (the five job-launch stages). Everything decidable before touching
disk is decided first; nothing is written until validation passes.

Fixes applied vs. run_jorek.py (confirmed with George; refactor plan's
"Behaviour changes to confirm" list):
- freeboundary is a real bool on ShotParams (not the ".t."/".f." string the
  old code tested truthiness of) -- starwall-response requirement now
  actually respects fixed-boundary runs.
- No --replace flag: prepare_run always overwrites an existing run folder
  (old exist_ok=(not replace_flag) made overwriting an explicit opt-in;
  since a run folder is populated in place from `template/` every time,
  by-file symlinks/copies are the only side effect of doing it twice).
- --run_sw tees its equilibrium stage into log_eq, not log (old code
  clobbered the main run's log).
- Regenerated boundary written to all 3 namelists (in_eq, in_main,
  in_main_r), not just in_eq.
- castor_dir/psi computed whenever ANY of ffprime/T/rho/bnd-method is
  "castor" (old code only checked ffprime/T/rho -> bnd_method="castor"
  alone raised NameError).
- prepare_run's run_sw param mirrors run_jorek.py:146's `not run_sw_flag`
  guard on symlinking the archived STARWALL response in -- missing this
  turns into shutil.SameFileError in submit_starwall on the HPC's real
  POSIX symlinks (this dev clone's copy-based bypass hides it). See that
  function's docstring.
- castor_params["machine_folder"] no longer needs a hand-built absolute
  path per shotfile: castor_params["machine"] (subfolder name, e.g.
  "DIIID_low_pres") joins onto site.toml's castor_root. "machine_folder"
  still wins if a shotfile sets it explicitly (backward compat).

Added since: ffprime_method="current", T_method="const" and a
bnd_method="file" that needs no CASTOR3D psi -- see ashen.current_profile
and the README's "Profiles and boundary without CASTOR3D".

Not fixed (see KNOWN_ISSUES.md): profiles.get_t_profile_from_castor's
T-profile grid and density-independence issues are reproduced exactly.
"""

from __future__ import annotations

import re
import subprocess
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ashen import boundary as bnd_mod
from ashen import case_notebook
from ashen import current_profile as cur_mod
from ashen import fs
from ashen import namelist as nml
from ashen import profiles as prof_mod
from ashen.castor_io import load_two_col_data
from ashen.config import Site
from ashen.paths import RunPaths, read_float, write_float
from ashen.scan import format_value
from ashen.shotfile import ShotfileError, ShotParams

__all__ = [
    "PreparedRun",
    "boundary_template",
    "job_name",
    "prepare_run",
    "starwall_response_name",
    "submit_eq",
    "submit_main",
    "prepare_restart",
    "restart_density_change",
    "submit_restart",
    "submit_starwall",
    "archive_starwall",
    "run_n_pol",
    "response_n_bnd",
]

#: Points in the downsampled plasma boundary written to in_eq/in_bnd.
#: Matches run_jorek.py:113's `bnd_points = 50`.
BOUNDARY_POINTS = 50

#: Format of the boundary's R and Z [m]. The old ".2f" rounded them to 1 cm,
#: which put kinks of up to 1 cm between neighbouring points and into JOREK's
#: grid. psi keeps ".2f": it is one constant, and stays what it was.
BOUNDARY_RZ_FORMAT = ".6f"
BOUNDARY_PSI_FORMAT = ".2f"

#: Points each resampled profile (ffprime/T/rho) is written out at.
#: Matches run_jorek.py:114's `n_prof_points = 200`.
PROFILE_POINTS = 200


@dataclass(frozen=True)
class PreparedRun:
    """What :func:`prepare_run` did or planned to do.

    ``actions`` is a human-readable log of every disk-mutating step, useful
    on its own for ``--dry-run`` (nothing in it happened) or as a record of
    what did.
    """

    paths: RunPaths
    real_psi_edge: float
    actions: list[str]


class _Disk:
    """Executes or merely records disk-mutating steps, for ``--dry-run``.

    Pure computation (psi grids, profiles, boundaries) happens unconditionally
    before any of this is invoked -- only the parts with side effects are
    gated, so a dry run still validates everything a real run would.
    """

    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self.actions: list[str] = []

    def _log(self, message: str) -> None:
        self.actions.append(message)

    def mkdir(self, path: Path, *, exist_ok: bool) -> None:
        self._log(f"mkdir {path} (exist_ok={exist_ok})")
        if not self.dry_run:
            path.mkdir(parents=True, exist_ok=exist_ok)

    def copy_all_files(self, src: Path, dst: Path) -> None:
        self._log(f"copy {src}/* -> {dst}/")
        if not self.dry_run:
            fs.copy_all_files(src, dst)

    def symlink_dir(self, src: Path, dst: Path, link_name: str) -> None:
        self._log(f"symlink {dst}/{link_name} -> {src}")
        if not self.dry_run:
            fs.symlink_dir(src, dst, link_name=link_name)

    def symlink_files_in(self, src: Path, dst: Path) -> None:
        self._log(f"symlink files {src}/* -> {dst}/")
        if not self.dry_run:
            fs.symlink_files_in(src, dst)

    def symlink_file(self, src: Path, dst: Path) -> None:
        self._log(f"symlink {dst} -> {src}")
        if not self.dry_run:
            fs.symlink_file(src, dst)

    def set_fields(self, paths: list[Path], updates: dict, *, create_missing=False) -> None:
        self._log(
            f"set_fields {[p.name for p in paths]}: "
            f"{', '.join(f'{k}={v}' for k, v in updates.items())}"
        )
        if not self.dry_run:
            nml.set_fields(paths, updates, create_missing=create_missing)

    def set_boundary_block(self, path: Path, R, Z, psi) -> None:
        self._log(f"set_boundary_block {path} ({len(R)} points)")
        if not self.dry_run:
            nml.set_boundary_block(path, R, Z, psi, BOUNDARY_RZ_FORMAT, BOUNDARY_PSI_FORMAT)

    def write_boundary_file(self, path: Path, R, Z, psi) -> None:
        self._log(f"write_boundary_file {path} ({len(R)} points)")
        if not self.dry_run:
            nml.write_boundary_file(path, R, Z, psi, BOUNDARY_RZ_FORMAT, BOUNDARY_PSI_FORMAT)

    def write_float(self, path: Path, value: float) -> None:
        self._log(f"write_float {path} = {value}")
        if not self.dry_run:
            write_float(path, value)

    def case_notebook(self, run_dir: Path) -> None:
        """The viewer notebook, only if the folder has none: an existing one
        holds the user's figures and edits (and may be the one open now)."""
        path = run_dir / case_notebook.NOTEBOOK_NAME
        if path.exists():
            self._log(f"keep {path} (already there)")
            return
        self._log(f"write {path}")
        if not self.dry_run:
            case_notebook.write_case_notebook(run_dir)

    def write_text(self, path: Path, text: str) -> None:
        self._log(f"write {path}")
        if not self.dry_run:
            path.write_text(text, encoding="utf-8")

    def savetxt(self, path: Path, data: np.ndarray) -> None:
        self._log(f"savetxt {path} ({data.shape[0]} rows)")
        if not self.dry_run:
            np.savetxt(path, data, delimiter=" ")


def _uses_castor(params: ShotParams) -> bool:
    """Broadened from the old ``"castor" in [ffprime_method, T_method,
    rho_method]`` to also include ``bnd_method`` -- see module docstring."""
    return "castor" in (
        params.ffprime_method, params.T_method, params.rho_method, params.bnd_method
    )


def boundary_template(site: Site, name: str) -> Path:
    """Where a campaign boundary (bnd_method="template") lives."""
    return site.template / "symlink" / "boundary" / name


def _case_label(params: ShotParams) -> str:
    """What identifies the run's domain boundary, which is what a STARWALL
    response belongs to (with the wall): the campaign boundary and whether
    it is extended, or for other runs CASTOR3D's qa and g."""
    if params.bnd_method == "template":
        stem = Path(params.bnd_file).stem
        return f"{stem}_ext{params.extend_ratio:g}" if params.extend_bnd else f"{stem}_noext"
    return f"qa{params.qa:.1f}_g{params.g:.3f}"


#: n_pol of every STARWALL response archived before n_pol entered the name
#: (2026-12-10; all of them have n_bnd = 60 in their header). A response for
#: this n_pol keeps the old name, so existing runs' symlinks stay valid.
LEGACY_RESPONSE_N_POL = 60


def run_n_pol(params: ShotParams, site: Site) -> int | None:
    """n_pol the run's grid will have: namelist_options, else the template's
    in_main. None when neither says (it then cannot be checked)."""
    for key, value in params.namelist_options.items():
        if nml.normalise_key(key) == "n_pol":
            return int(value)
    try:
        return int(nml.read_field(site.template / "copy" / "in_main", "n_pol", int))
    except (nml.NamelistError, OSError, ValueError, TypeError):
        return None


def starwall_response_name(params: ShotParams, n_pol: int | None = None) -> str:
    """File name of the archived STARWALL response for this run, under
    template/symlink/starwall/.

    On a campaign boundary: ``starwall-response_boundary1_ext1.2.dat``, or
    ``starwall-response_boundary1_noext.dat`` without extend_bnd. The
    response depends on the domain boundary and the wall, not on the plasma,
    so every run on that boundary shares it. Otherwise
    ``starwall-response_qa2.1_g2.300.dat``.

    It also depends on the boundary's discretisation: STARWALL's N_bnd is
    the grid's n_pol, and JOREK stops on a mismatch. A response for any
    n_pol but LEGACY_RESPONSE_N_POL carries it: ``..._ext1.2_npol90.dat``.

    It depends on the toroidal harmonics too: JOREK couples to the wall only
    the n a response holds. A response for any n set but
    LEGACY_RESPONSE_N_TOR carries it: ``..._ext1.2_n1-5.dat``.
    """
    return f"starwall-response_{_case_label(params)}{_response_suffix(params, n_pol)}.dat"


#: n set of every STARWALL response archived before the n set entered the
#: name (2026-12-15): the template input_starwall's n_tor = 1,2.
LEGACY_RESPONSE_N_TOR = (1, 2)


def response_n_tor(params: ShotParams) -> tuple[int, ...]:
    """Toroidal harmonics the run's STARWALL response holds: starwall_options'
    n_tor, else the template's LEGACY_RESPONSE_N_TOR.

    n_tor without a matching n_harm is refused: STARWALL reads only the
    first n_harm entries of n_tor, so the response would silently hold
    fewer harmonics than its name says."""
    options = {nml.normalise_key(k): v for k, v in params.starwall_options.items()}
    if "n_tor" not in options:
        if "n_harm" in options and int(options["n_harm"]) != len(LEGACY_RESPONSE_N_TOR):
            raise ShotfileError(
                f"starwall_options sets n_harm = {options['n_harm']} without n_tor; "
                "set n_tor as well"
            )
        return LEGACY_RESPONSE_N_TOR
    raw = options["n_tor"]
    values = raw.replace(",", " ").split() if isinstance(raw, str) else (
        list(raw) if isinstance(raw, (list, tuple)) else [raw])
    try:
        n_tor = tuple(int(v) for v in values)
    except (TypeError, ValueError) as exc:
        raise ShotfileError(f"starwall_options n_tor = {raw!r}: not a list of integers") from exc
    if "n_harm" not in options or int(options["n_harm"]) != len(n_tor):
        raise ShotfileError(
            f"starwall_options n_tor = {raw!r} needs n_harm = {len(n_tor)} "
            f"(got {options.get('n_harm', 'none')})"
        )
    if len(set(n_tor)) != len(n_tor) or list(n_tor) != sorted(n_tor) or min(n_tor) < 1:
        raise ShotfileError(
            f"starwall_options n_tor = {raw!r}: give distinct n >= 1 in increasing order"
        )
    return n_tor


def _response_suffix(params: ShotParams, n_pol: int | None) -> str:
    """What sets a response apart besides its boundary: n_pol unless
    LEGACY_RESPONSE_N_POL, then the n set unless LEGACY_RESPONSE_N_TOR
    (``_n1-5`` for a contiguous set, else ``_n1_3_5``)."""
    suffix = "" if n_pol in (None, LEGACY_RESPONSE_N_POL) else f"_npol{n_pol}"
    n_tor = response_n_tor(params)
    if n_tor != LEGACY_RESPONSE_N_TOR:
        contiguous = list(n_tor) == list(range(n_tor[0], n_tor[-1] + 1))
        suffix += (f"_n{n_tor[0]}-{n_tor[-1]}" if contiguous and len(n_tor) > 1
                   else "_n" + "_".join(str(n) for n in n_tor))
    return suffix


def response_n_bnd(path: Path) -> int | None:
    """N_bnd from a STARWALL response file's header, or None if the header
    cannot be read. The header is ``#@intparam  <name padded to 24>`` then
    the value as a little-endian int32 (JOREK's read_intparam_parallel)."""
    marker = b"#@intparam  n_bnd"
    try:
        with open(path, "rb") as handle:
            head = handle.read(8192)
    except OSError:
        return None
    at = head.find(marker)
    if at < 0 or len(head) < at + 40:
        return None
    return int.from_bytes(head[at + 36:at + 40], "little", signed=True)


def _check_response_n_bnd(path: Path, n_pol: int | None) -> None:
    """Raise ShotfileError if the response at ``path`` was made for another
    n_pol. JOREK would stop on it too, but only once the job has queued and
    started, and its ``stop`` exits 0."""
    n_bnd = response_n_bnd(path)
    if n_bnd is not None and n_pol is not None and n_bnd != n_pol:
        raise ShotfileError(
            f"{path} has N_bnd = {n_bnd} boundary elements but this run has "
            f"n_pol = {n_pol}; it needs a response made for n_pol = {n_pol} "
            "(run_jorek shotfile.py --run_sw in a folder with that n_pol)"
        )


def job_name(params: ShotParams) -> str:
    """The batch job's name: ``qa2.1_g2.3_li1.0_eta1e-3``, the values written
    as in scan folder names. Without qa and g the boundary stands in for them
    (``boundary1_li1.0_eta1e-3``); li is left out unless the current
    profile is built from it (ffprime_method="q_li")."""
    parts = [f"qa{format_value(params.qa)}"] if params.qa is not None else []
    parts.append(f"g{format_value(params.g)}" if params.g is not None
                 else Path(params.bnd_file).stem)
    if params.current_li is not None:
        parts.append(f"li{format_value(params.current_li)}")
    parts.append(f"eta{format_value(params.eta)}")
    return "_".join(parts)


def _toroidal_f0(params: ShotParams, site: Site) -> float:
    """F0 = R B_phi the run will use: namelist_options, else the template's in_eq."""
    for key, value in params.namelist_options.items():
        if nml.normalise_key(key) == "f0":
            return float(str(value).lower().replace("d", "e"))
    try:
        return float(nml.read_field(site.template / "copy" / "in_eq", "F0", float))
    except (nml.NamelistError, OSError) as exc:
        raise ShotfileError(
            f"the current profile needs F0, and it could not be read ({exc}); "
            "set it in namelist_options"
        ) from exc


def _j_prof_text(params: ShotParams, geometry, made, current_R0: float) -> str:
    """j_prof.dat for a q_li profile: psi_N and j [A/m^2], readable back with
    ffprime_method="current", headed by how it was made."""
    head = [
        "# made by run_jorek from ffprime_method = \"q_li\"; rewritten on every run",
        f"# requested: q0 = {params.current_q0:g}, l_i = {params.current_li:g}, "
        f"qa = {params.current_qa:g}",
        f"# shape: j = j0 (1 - rho^alpha)^nu, alpha = {made.alpha:.6g}, nu = {made.nu:.6g}",
        f"# j0 = {made.j0:.6e} A/m^2, Ip = {made.Ip:.6e} A, l_i as built = {made.li:.6f}",
        f"# geometry: R0 = {geometry.R0:.6f} m, a = {geometry.a:.6f} m, "
        f"kappa = {geometry.kappa:.6f}, B0 = {geometry.B0:.6f} T; j is at R = {current_R0:.6f} m",
        "# columns: psi_N   j [A/m^2]",
    ]
    rows = [f"{x:.18e} {y:.18e}" for x, y in zip(made.psi_n, made.j)]
    return "\n".join(head + rows) + "\n"


_MODEL_NUMBER = re.compile(r"model(\d+)")


def jorek_tree(params: ShotParams, site: Site) -> Path:
    """The JOREK checkout this run's exe comes from: the shotfile's
    jorek_source (absolute, or relative to site.toml's folder), else
    site.toml's jorek_re (with_refluid) or jorek."""
    if params.jorek_source is None:
        return site.jorek_re if params.with_refluid else site.jorek
    tree = Path(params.jorek_source).expanduser()
    if not tree.is_absolute():
        tree = site.root / tree
    if not (tree / "models").is_dir():
        raise ShotfileError(
            f"jorek_source={params.jorek_source!r}: {tree} is not a JOREK checkout (no models/ in it)"
        )
    return tree


def _validate_namelist_options(params: ShotParams, site: Site) -> None:
    """Refuse a shotfile's ``namelist_options`` up front if any key isn't a
    parameter JOREK's own model declares -- catches typos before anything is
    written, rather than silently inserting a field JOREK will never read.
    """
    match = _MODEL_NUMBER.search(params.exe)
    if not match:
        raise ShotfileError(
            f"namelist_options is set but the JOREK model number could not be "
            f"parsed out of exe={params.exe!r} (expected e.g. 'jorek_model600_...')"
        )
    model_root = jorek_tree(params, site)
    model_source = model_root / "models" / f"model{match.group(1)}" / "initialise_parameters.f90"
    if not model_source.is_file():
        raise ShotfileError(
            f"namelist_options is set but {model_source} does not exist -- cannot "
            f"validate parameter names against model{match.group(1)}'s namelist"
        )

    known = nml.known_parameter_names(model_source)
    # The declaration lists variables, not the elements or components a key
    # can assign to (fbnd(1), bcs(:)%dirichlet%nre): check the variable.
    unknown = sorted(
        name for name in params.namelist_options
        if nml.base_name(name) not in known
    )
    if unknown:
        hint = "" if params.jorek_source is not None else (
            ". If the exe was built from another JOREK checkout, name it in the shotfile: "
            "jorek_source = \"/path/to/that/jorek\""
        )
        raise ShotfileError(
            f"namelist_options has parameter(s) not declared in {model_source}'s "
            f"'namelist /in1/': {', '.join(unknown)}{hint}"
        )


#: STARWALL's own namelist declarations (see site.starwall's docstring),
#: relative to a starwall.git checkout.
_STARWALL_NAMELIST_SOURCES = (
    ("src_3d/input.f90", "params"),
    ("src_3d/surface_wall.f90", "params_wall"),
)


def _validate_starwall_options(params: ShotParams, site: Site) -> None:
    """Same idea as :func:`_validate_namelist_options`, for input_starwall.

    STARWALL is a separate codebase (site.starwall) with its own two
    namelists, /params/ and /params_wall/ -- both declared in input_starwall
    (see template/copy/input_starwall). A shotfile's starwall_options is
    validated against the union of both.
    """
    known: set[str] = set()
    for relative, group in _STARWALL_NAMELIST_SOURCES:
        source = site.starwall / relative
        if not source.is_file():
            raise ShotfileError(
                f"starwall_options is set but {source} does not exist -- cannot "
                "validate parameter names against STARWALL's namelists"
            )
        known |= nml.known_parameter_names(source, group=group)

    unknown = sorted(
        name for name in params.starwall_options
        if nml.normalise_key(name) not in known
    )
    if unknown:
        raise ShotfileError(
            "starwall_options has parameter(s) not declared in STARWALL's "
            f"'namelist /params/' or '/params_wall/': {', '.join(unknown)}"
        )


def _diag_exe_dir(params: ShotParams, site: Site) -> Path:
    """The template/symlink/ folder whose diagnostic tools go into the run
    folder: the shotfile's diag_exe_folder, else "RE" or "standard" by
    with_refluid. Checked up front, so a typo stops prepare_run before
    anything is written rather than leaving a folder without a postproc.
    """
    symlink_root = site.template / "symlink"
    if params.diag_exe_folder is None:
        return symlink_root / ("RE" if params.with_refluid else "standard")
    folder = symlink_root / params.diag_exe_folder
    if not folder.is_dir():
        available = sorted(p.name for p in symlink_root.iterdir() if p.is_dir()) if symlink_root.is_dir() else []
        raise ShotfileError(
            f"diag_exe_folder={params.diag_exe_folder!r}: no folder {folder}; "
            f"folders in {symlink_root}: {available or 'none'}"
        )
    return folder


def prepare_run(
    params: ShotParams,
    site: Site,
    run_dir: Path,
    *,
    dry_run: bool = False,
    run_sw: bool = False,
    legacy_density: bool = False,
) -> PreparedRun:
    """Populate a run folder from a shotfile. Validates before writing anything.

    legacy_density writes rho_prof.dat as ashen did before 2026-10-07:
    rho_const / 1e20 in units of central_density, so the density is
    normalised twice (rho_const = 1e18 runs at 1e16 m^-3). Only for
    reproducing runs prepared then; see rho_prof_value.

    Mirrors run_jorek.py's folder-population section (~lines 124-302), with
    the fixes listed in this module's docstring applied.

    run_sw mirrors run_jorek.py:146's `not run_sw_flag` guard: pass True
    when this invocation will also call submit_starwall to *generate* the
    archived response, not consume it. Without this the archived response
    gets symlinked in as starwall-response.dat and submit_starwall's archive
    step then tries to copy that file onto itself -> shutil.SameFileError
    (only visible on the HPC's real symlinks, not this dev clone's
    copy-based bypass).
    """
    run_dir = Path(run_dir).resolve()
    disk = _Disk(dry_run)
    paths = RunPaths(run_dir)

    # No with_refluid/exe cross-check here: ShotParams.__post_init__ already
    # warns about it at load time, and doing it again emitted the same warning
    # twice for one run.

    if params.namelist_options:
        _validate_namelist_options(params, site)

    if params.starwall_options:
        _validate_starwall_options(params, site)

    diag_exe_dir = _diag_exe_dir(params, site)

    # ---- pure computation first: psi, profiles, boundary --------------------
    castor_dir = None
    psi = None
    psi_n = None
    psi_n_export = None
    real_psi_edge = 1.0
    real_psi_edge_psi = None
    extended_idx_range = None

    if _uses_castor(params):
        cp = params.castor_params
        # "machine_folder" (absolute path) wins if set directly; else "machine"
        # (subfolder name) joins onto site.toml's castor_root.
        machine_folder = cp.get("machine_folder") or str(site.castor_root / cp["machine"])
        cotrans_dir = f"{machine_folder}/equilib/cotrans/qa{cp['qa']:.1f}/a1.00_g{cp['g']:.3f}"
        castor_dir = f"{machine_folder}/castor3d/{cp['scan_folder']}/qa{cp['qa']:.1f}/a1.00_g{cp['g']:.3f}"

        castor_psi = prof_mod.get_psi_from_castor(cotrans_dir, params.castor_suffix)
        psi, psi_n = castor_psi.psi, castor_psi.psi_n
        psi_n_export = psi_n

        if params.extend_bnd:
            extended = bnd_mod.extend_psi(psi, params.extend_ratio, params.extend_reso)
            psi_n_export = extended.psi_n
            real_psi_edge = extended.real_psi_edge
            real_psi_edge_psi = extended.psi
            extended_idx_range = extended.extended_idx_range
    else:
        # No CASTOR3D grid: profiles are laid on a plain psi_N grid, and the
        # plasma edge sits at 1/extend_ratio of an extended domain.
        psi_n = np.linspace(0.0, 1.0, PROFILE_POINTS)
        psi_n_export = psi_n
        if params.extend_bnd:
            psi_n_export, extended_idx_range, real_psi_edge = cur_mod.extend_psi_n(
                psi_n, params.extend_ratio, params.extend_reso
            )

    # ---- rho -------------------------------------------------------------
    if params.rho_method == "const":
        # central_density is n_0 in 1e20 m^-3; the rho profile is in units
        # of n_0, so a plasma at rho_const everywhere is 1 there.
        rho_const_jorek = params.rho_const / 1e20
        rho_prof_export = [rho_prof_value(params, legacy_density=legacy_density)] * len(psi_n_export)
    else:
        raise NotImplementedError(f"rho_method={params.rho_method!r} not implemented")
    rho_data = np.column_stack(
        prof_mod.resample_profile(psi_n_export, rho_prof_export, PROFILE_POINTS)
    )

    # ---- boundary (before ffprime: a current profile takes its geometry
    # from the plasma boundary) ------------------------------------------------
    plasma_bnd = None
    template_bnd = None
    if params.bnd_method == "castor":
        raw = bnd_mod.read_boundary_from_castor(castor_dir, params.castor_suffix)
        if params.extend_bnd:
            R0, Z0 = bnd_mod.boundary_center(raw)
            expanded = bnd_mod.expand_boundary(raw, R0, Z0, scale=params.extend_ratio)
        else:
            expanded = raw
        bnd = bnd_mod.downsample_boundary(expanded, BOUNDARY_POINTS)
        original_bnd = raw
        plasma_bnd = raw
        psi_bnd = np.full(
            len(bnd), real_psi_edge_psi[-1] if params.extend_bnd else psi[-1]
        )
    elif params.bnd_method == "template":
        template_bnd = boundary_template(site, params.bnd_file)
        if not template_bnd.is_file():
            there = sorted(p.name for p in template_bnd.parent.glob("*") if p.is_file())
            raise ShotfileError(
                f"bnd_file={params.bnd_file!r}: no such campaign boundary "
                f"({template_bnd}). There: {', '.join(there) or 'none'}"
            )
        raw = load_two_col_data(template_bnd)
        if len(raw) < 3:
            raise ShotfileError(f"{template_bnd}: needs at least three (R, Z) rows")
        plasma_bnd = original_bnd = raw
        if params.extend_bnd:
            R0, Z0 = bnd_mod.boundary_center(raw)
            raw = bnd_mod.expand_boundary(raw, R0, Z0, scale=params.extend_ratio)
        bnd = bnd_mod.downsample_boundary(raw, BOUNDARY_POINTS)
        if psi is None:
            psi_edge_value = params.psi_bnd
        else:                              # with a CASTOR3D psi, as bnd_method="castor"
            psi_edge_value = real_psi_edge_psi[-1] if params.extend_bnd else psi[-1]
        psi_bnd = np.full(len(bnd), psi_edge_value)
    elif params.bnd_method == "file":
        bnd_path = run_dir / params.bnd_file
        bnd = load_two_col_data(bnd_path)
        original_bnd = bnd
        if len(bnd) < 3:
            raise ShotfileError(f"{bnd_path}: needs at least three (R, Z) rows")
        if params.bnd_file_is_plasma:
            plasma_bnd = bnd
            if params.extend_bnd:
                R0, Z0 = bnd_mod.boundary_center(bnd)
                bnd = bnd_mod.expand_boundary(bnd, R0, Z0, scale=params.extend_ratio)
            bnd = bnd_mod.downsample_boundary(bnd, BOUNDARY_POINTS)
        # With a CASTOR3D psi the old value is kept; without one, psi_bnd.
        psi_bnd = np.full(len(bnd), params.psi_bnd if psi is None else psi[-1])
    else:
        raise NotImplementedError(f"bnd_method={params.bnd_method!r} not implemented")

    # ---- ffprime -----------------------------------------------------------
    j_prof_text = None
    if params.ffprime_method == "castor":
        ffprime_prof = prof_mod.get_ffprime_profile_from_castor(
            psi, cotrans_dir, params.castor_suffix
        )
        if params.extend_bnd:
            ffprime_prof = bnd_mod.extend_prof(ffprime_prof, extended_idx_range)
        ffprime_data = np.column_stack(
            prof_mod.resample_profile(psi_n_export, ffprime_prof, PROFILE_POINTS)
        )
    elif params.ffprime_method in ("current", "q_li"):
        geometry = None
        if params.ffprime_method == "q_li" or params.current_R0 is None:
            if plasma_bnd is None:
                raise ShotfileError(
                    f"ffprime_method={params.ffprime_method!r} takes R0, a and kappa "
                    "from the plasma boundary: use bnd_method='template' or "
                    "'castor', or 'file' with bnd_file_is_plasma=True"
                    + ("" if params.ffprime_method == "q_li" else ", or set current_R0")
                )
            geometry = cur_mod.boundary_geometry(plasma_bnd, _toroidal_f0(params, site))
        current_R0 = params.current_R0 if params.current_R0 is not None else geometry.R0

        if params.ffprime_method == "q_li":
            try:
                made = cur_mod.current_from_q_li(
                    params.current_q0, params.current_li, params.current_qa, geometry
                )
            except ValueError as exc:
                raise ShotfileError(str(exc)) from exc
            current_psi_n, current_j, current_name = made.psi_n, made.j, "j_prof.dat"
            j_prof_text = _j_prof_text(params, geometry, made, current_R0)
        else:
            current_name = params.current_file
            try:
                current_psi_n, current_j = cur_mod.load_current_profile(
                    run_dir / params.current_file, params.current_coord
                )
            except ValueError as exc:
                raise ShotfileError(str(exc)) from exc
        j_prof = cur_mod.resample_monotone(current_psi_n, current_j, psi_n)
        ffprime_prof = cur_mod.ffprime_from_current(j_prof, current_R0)
        if params.extend_bnd:
            # The added region is vacuum: no current there, whatever j(1) is.
            if abs(current_j[-1]) > 1e-3 * np.max(np.abs(current_j)):
                warnings.warn(
                    f"{current_name}: j at the plasma edge is "
                    f"{current_j[-1]:.3g} A/m^2, not 0; it drops to 0 in one "
                    "grid interval of the extended region",
                    stacklevel=2,
                )
            ffprime_prof = np.concatenate([ffprime_prof, np.zeros(len(extended_idx_range))])
        # No overshoot at the edge kink, unlike the cubic resample above.
        x_out = np.linspace(psi_n_export.min(), psi_n_export.max(), PROFILE_POINTS)
        ffprime_data = np.column_stack(
            (x_out, cur_mod.resample_monotone(psi_n_export, ffprime_prof, x_out))
        )
    else:
        raise NotImplementedError(f"ffprime_method={params.ffprime_method!r} not implemented")

    # ---- T -----------------------------------------------------------------
    if params.T_method == "castor":
        # rho_prof (list form) matches old code's arg; value doesn't
        # actually matter here (KNOWN_ISSUES.md).
        t_prof = prof_mod.get_t_profile_from_castor(
            [rho_const_jorek], cotrans_dir, params.castor_suffix
        )
        if params.extend_bnd:
            t_prof = bnd_mod.extend_prof(t_prof, extended_idx_range)
    elif params.T_method == "const":
        t_prof = np.full(
            len(psi_n_export), cur_mod.temperature_to_jorek(params.T_const, rho_const_jorek)
        )
    elif params.T_method == "file":
        try:
            t_psi_n, t_eV = cur_mod.load_temperature_profile(run_dir / params.T_file)
        except ValueError as exc:
            raise ShotfileError(str(exc)) from exc
        t_prof = cur_mod.temperature_to_jorek(
            cur_mod.resample_monotone(t_psi_n, t_eV, psi_n), rho_const_jorek
        )
        if params.extend_bnd:
            t_prof = bnd_mod.extend_prof(t_prof, extended_idx_range)   # edge value outside
    elif params.T_method == "parametric":
        t_prof = cur_mod.temperature_to_jorek(
            cur_mod.parametric_temperature(
                psi_n, params.T_core, params.T_edge, params.T_alpha, params.T_beta
            ),
            rho_const_jorek,
        )
        if params.extend_bnd:
            t_prof = bnd_mod.extend_prof(t_prof, extended_idx_range)   # T_edge outside
    else:
        raise NotImplementedError(f"T_method={params.T_method!r} not implemented")
    if params.T_method in ("file", "parametric"):
        # as for the current: no overshoot where the profile meets the vacuum
        x_out = np.linspace(psi_n_export.min(), psi_n_export.max(), PROFILE_POINTS)
        t_data = np.column_stack(
            (x_out, cur_mod.resample_monotone(psi_n_export, t_prof, x_out))
        )
    else:
        t_data = np.column_stack(
            prof_mod.resample_profile(psi_n_export, t_prof, PROFILE_POINTS)
        )

    # =========================================================================
    # From here on: side effects. Everything above was pure computation, so a
    # dry run has already exercised every failure mode a real run would hit.
    # =========================================================================

    # run_dir is always the caller's cwd, so it always already exists by
    # this point -- bare existence isn't a meaningful signal, and prepare_run
    # always repopulates in place (no --replace gate; see module docstring).
    disk.mkdir(run_dir, exist_ok=True)

    disk.copy_all_files(site.template / "copy", run_dir)
    disk.case_notebook(run_dir)

    if params.starwall_options:
        # No create_missing: input_starwall closes each namelist group with a
        # bare "/", not "&end", so set_fields's insertion point (before "&end")
        # doesn't apply here -- only fields already declared in the template
        # can be set this way.
        disk.set_fields([paths.input_starwall], params.starwall_options)

    disk.symlink_dir(site.exe, run_dir, "exe")
    disk.symlink_dir(site.jobscripts, run_dir, "jobscripts")
    disk.symlink_files_in(site.template / "symlink" / "base", run_dir)

    if params.freeboundary and not params.allow_other_starwall and not run_sw:
        n_pol = run_n_pol(params, site)
        starwall_src = (site.template / "symlink" / "starwall"
                        / starwall_response_name(params, n_pol))
        if not starwall_src.is_file():
            raise FileNotFoundError(
                f"No starwall response found for {_case_label(params)}"
                + (f", n_pol = {n_pol}" if n_pol is not None else "")
                + f" ({starwall_src}). Run submit_starwall first, or set "
                "allow_other_starwall=True."
            )
        _check_response_n_bnd(starwall_src, n_pol)
        disk.symlink_file(starwall_src, run_dir / "starwall-response.dat")

    if template_bnd is not None:
        disk.symlink_file(template_bnd, run_dir / params.bnd_file)

    disk.symlink_dir(jorek_tree(params, site) / "util", run_dir, "util")
    disk.symlink_files_in(diag_exe_dir, run_dir)

    disk.set_fields(
        paths.namelists,
        {
            "eta": params.eta,
            "central_density": rho_const_jorek,
            "freeboundary": params.freeboundary,
        },
    )
    disk.set_fields(
        [paths.in_main, paths.in_main_r],
        {
            # Preserve exact old formatting: str(list).strip("[]"), not a
            # Fortran-double literal (namelist.fortran_literal would render
            # a Python list differently, e.g. "3.0d-2").
            "tstep_n": str(params.tstep_n).strip("[]"),
            "nstep_n": str(params.nstep_n).strip("[]"),
            "nout": params.nout,
        },
    )

    if params.with_refluid:
        disk.set_fields(
            paths.namelists,
            {
                "re_initialize": params.re_initialize,
                "initial_re_current_fraction": params.initial_re_current_fraction,
                "vpar_re_sign": params.vpar_re_sign,
                "re_adv_fact": params.re_adv_fact,
                "Dre_num": params.Dre_num,
                "Dre_par": params.Dre_par,
                "Dre_iso": params.Dre_iso,
            },
            create_missing=True,
        )

    if params.namelist_options:
        disk.set_fields(paths.namelists, params.namelist_options, create_missing=True)

    disk.write_float(paths.real_psi_edge, real_psi_edge)
    if j_prof_text is not None:
        disk.write_text(run_dir / "j_prof.dat", j_prof_text)
    disk.savetxt(run_dir / "ffprime_prof.dat", ffprime_data)
    disk.savetxt(run_dir / "T_prof.dat", t_data)
    disk.savetxt(run_dir / "rho_prof.dat", rho_data)

    # Fix vs. legacy (see module docstring): boundary goes into every
    # namelist, not just in_eq.
    for target in paths.namelists:
        disk.set_boundary_block(target, bnd[:, 0], bnd[:, 1], psi_bnd)
    disk.write_boundary_file(paths.in_bnd, bnd[:, 0], bnd[:, 1], psi_bnd)

    if params.extend_bnd:
        disk.savetxt(run_dir / "original_bnd.dat", original_bnd)

    return PreparedRun(paths=paths, real_psi_edge=real_psi_edge, actions=disk.actions)


def prepare_restart(
    params: ShotParams, site: Site, run_dir: Path, *, dry_run: bool = False,
) -> PreparedRun:
    """Ready an already-prepared run folder for a restart, keeping its inputs.

    Only the run length is taken from the shotfile: ``tstep_n``, ``nstep_n``
    and ``nout`` in ``in_main_r``. Everything else the folder holds stays as
    the run was started with: profiles, boundary, the other namelists, and
    every other field of ``in_main_r`` (``central_density``, ``eta``, ...).
    That is what a run prepared by an older ashen needs: prepare_run would
    rewrite them the way it does now, changing the normalisation under a
    run that is already going.
    """
    run_dir = Path(run_dir).resolve()
    paths = RunPaths(run_dir)
    if not paths.in_main_r.is_file():
        raise FileNotFoundError(
            f"{paths.in_main_r} not found: this folder has not been prepared, so there is "
            "nothing to keep. Run without --keep-inputs."
        )
    disk = _Disk(dry_run)
    disk.set_fields(
        [paths.in_main_r],
        {
            "tstep_n": str(params.tstep_n).strip("[]"),
            "nstep_n": str(params.nstep_n).strip("[]"),
            "nout": params.nout,
        },
    )
    try:
        real_psi_edge = read_float(paths.real_psi_edge)
    except (OSError, ValueError):
        real_psi_edge = float("nan")
    return PreparedRun(paths=paths, real_psi_edge=real_psi_edge, actions=disk.actions)


def rho_prof_value(params: ShotParams, *, legacy_density: bool = False) -> float:
    """The constant rho_prof.dat holds for rho_method "const": 1 (rho is in
    units of central_density), or with legacy_density the old, doubly
    normalised rho_const / 1e20."""
    return params.rho_const / 1e20 if legacy_density else 1.0


def restart_rho_prof_change(
    params: ShotParams, run_dir: Path, *, legacy_density: bool = False,
) -> tuple[float, float] | None:
    """(the folder's rho_prof.dat value, the one prepare_run would write)
    when they differ, else None: preparing again would switch a run being
    restarted between the current and the --legacy-density normalisation.
    None too if the folder has no readable rho_prof.dat."""
    if params.rho_method != "const" or params.rho_const is None:
        return None
    try:
        rho = np.loadtxt(Path(run_dir).resolve() / "rho_prof.dat", ndmin=2)[:, 1]
    except (OSError, ValueError, IndexError):
        return None
    if rho.size == 0:
        return None
    new = rho_prof_value(params, legacy_density=legacy_density)
    have = float(rho[0])
    return None if np.allclose(rho, new, rtol=1e-9, atol=0.0) else (have, new)


def restart_density_change(params: ShotParams, run_dir: Path) -> tuple[float, float] | None:
    """(central_density in the folder's in_main_r, the one prepare_run would
    write) when they differ, else None. They differ in a folder prepared
    before central_density became rho_const / 1e20: preparing it again
    would change the density normalisation of a run being restarted.
    None too if the folder has no in_main_r or no readable value."""
    if params.rho_method != "const" or params.rho_const is None:
        return None
    try:
        have = float(nml.read_field(RunPaths(Path(run_dir).resolve()).in_main_r, "central_density"))
    except (OSError, nml.NamelistError, TypeError, ValueError):
        return None
    new = params.rho_const / 1e20
    return None if np.isclose(have, new, rtol=1e-9, atol=0.0) else (have, new)


# =============================================================================
# Submission
# =============================================================================


def _run(command: str, cwd: Path, *, dry_run: bool, check: bool = True) -> str:
    if dry_run:
        return command
    subprocess.run(command, cwd=cwd, shell=True, check=check)
    return command


def submit_eq(paths: RunPaths, site: Site, params: ShotParams, *, dry_run: bool = False) -> str:
    """Interactive equilibrium run. Mirrors run_jorek.py:308-321 (--run_eq)."""
    command = (
        f"{site.launch.interactive_prelude}\n"
        f"{site.launch.mpirun_cmd(site.launch.n_jorek)} ./exe/{params.exe} < ./in_eq | tee log_eq"
    )
    return _run(command, paths.run_dir, dry_run=dry_run)


def submit_main(
    paths: RunPaths, site: Site, params: ShotParams, *, interactive: bool, dry_run: bool = False,
) -> str:
    """Main run, interactive (--run_i) or batch via sbatch (--run)."""
    if interactive:
        command = (
            f"{site.launch.interactive_prelude}\n"
            f"{site.launch.mpirun_cmd(site.launch.n_jorek)} ./exe/{params.exe} < ./in_main | tee log"
        )
    else:
        command = (
            f"{site.launch.batch_prelude}\n"
            f"./submit_jorek.sh jobscripts/{params.jobscript} ./exe/{params.exe} "
            f"./in_main log {job_name(params)}"
        )
    return _run(command, paths.run_dir, dry_run=dry_run)


def submit_restart(
    paths: RunPaths, site: Site, params: ShotParams, *, dry_run: bool = False,
) -> str:
    """Batch restart run. Mirrors run_jorek.py:352-364 (--run_r)."""
    command = (
        f"{site.launch.batch_prelude}\n"
        f"./submit_jorek.sh jobscripts/{params.jobscript} ./exe/{params.exe} "
        f"./in_main_r log {job_name(params)}"
    )
    return _run(command, paths.run_dir, dry_run=dry_run)


def submit_starwall(
    paths: RunPaths, site: Site, params: ShotParams, *, dry_run: bool = False,
) -> list[str]:
    """Equilibrium then STARWALL; archive the response when STARWALL ran here.

    The equilibrium stage is *expected* to exit non-zero here: with no
    starwall-response.dat yet (prepare_run(..., run_sw=True) skips symlinking
    one in), JOREK exports the wall geometry STARWALL needs and then aborts
    trying to read the response it doesn't have. check=False lets that
    expected failure through instead of raising and skipping STARWALL
    entirely -- run_jorek.py:366-395 runs both stages unconditionally too.

    STARWALL itself runs in the foreground under interactive_prelude, then
    the response is archived (archive_starwall). With the shotfile's
    ``starwall_jobscript`` set it is submitted instead, as a batch job with
    that jobscript (which takes the input file as an argument, not on
    stdin), and archive_starwall (``run_jorek --archive_sw``) is left for
    after the job: a finer boundary (larger n_pol) makes STARWALL's dense
    matrices grow as n_pol^2 and its time faster, too much for a login node.

    Fixes vs. legacy:
    - equilibrium stage tees into log_eq (matching submit_eq), not log --
      old code clobbered the main run's log with this stage's output.

    Requires prepare_run(..., run_sw=True) -- otherwise starwall-response.dat
    is already a symlink to the exact archive path this copies onto, and the
    copy raises shutil.SameFileError.
    """
    commands = []
    if params.starwall_jobscript is not None and not (
        site.jobscripts / params.starwall_jobscript
    ).is_file():
        raise FileNotFoundError(
            f"starwall_jobscript {params.starwall_jobscript}: no such jobscript in "
            f"{site.jobscripts}"
        )
    n_pol = run_n_pol(params, site)
    archive_target = site.template / "symlink" / "starwall" / starwall_response_name(params, n_pol)
    if archive_target.exists():
        # checked before STARWALL runs: archiving would refuse afterwards
        raise FileExistsError(
            f"{archive_target} exists already; an archived response is never replaced "
            "(other runs link to it). Move it aside by hand to make it again."
        )

    eq_command = (
        f"{site.launch.interactive_prelude}\n"
        f"{site.launch.mpirun_cmd(site.launch.n_jorek)} ./exe/{params.exe} < ./in_eq | tee log_eq"
    )
    commands.append(_run(eq_command, paths.run_dir, dry_run=dry_run, check=False))

    if params.starwall_jobscript is not None:
        sw_command = (
            f"{site.launch.batch_prelude}\n"
            f"./submit_jorek.sh jobscripts/{params.starwall_jobscript} "
            f"./exe/STARWALL_JOREK_Linux ./input_starwall log_sw "
            f"sw_{_case_label(params)}" + (f"_npol{n_pol}" if n_pol is not None else "")
            + _response_suffix(params, None)
        )
        commands.append(_run(sw_command, paths.run_dir, dry_run=dry_run))
        return commands

    sw_command = (
        f"{site.launch.interactive_prelude}\n"
        f"{site.launch.mpirun_cmd(site.launch.n_starwall)} "
        f"./exe/STARWALL_JOREK_Linux ./input_starwall | tee log_sw"
    )
    commands.append(_run(sw_command, paths.run_dir, dry_run=dry_run))
    commands.append(archive_starwall(paths, site, params, dry_run=dry_run, link_back=False))
    return commands


#: What STARWALL's log ends with when it wrote the whole response.
STARWALL_FINISHED = "Program FINISH"


def archive_starwall(
    paths: RunPaths, site: Site, params: ShotParams, *, dry_run: bool = False,
    link_back: bool = True, check_log: bool = False,
) -> str:
    """Copy the run folder's freshly made starwall-response.dat into
    template/symlink/starwall/ under starwall_response_name, and remove it
    here -- or, with ``link_back``, put a symlink to the archived copy in
    its place, so the folder can be run with it.

    Refuses (FileExistsError) to replace an archived response, and
    (ShotfileError) to archive one whose N_bnd is not the folder's n_pol.
    With ``check_log`` it also refuses unless log_sw ends with STARWALL's
    "Program FINISH" (a batch job's response may be partial). Returns what
    it did, or would do in a dry run (which, with ``check_log``, makes
    every check but copies nothing)."""
    n_pol = run_n_pol(params, site)
    archive_target = site.template / "symlink" / "starwall" / starwall_response_name(params, n_pol)
    response = paths.run_dir / "starwall-response.dat"
    action = (f"copy {response} -> {archive_target}, then "
              + ("link it back" if link_back else f"remove {response}"))
    if dry_run and not check_log:
        return action  # the foreground --run_sw's preview: nothing made yet to check
    if response.is_symlink() or not response.is_file():
        raise FileNotFoundError(
            f"{response} is not a STARWALL output here"
            + (" (it is a symlink, already archived?)" if response.is_symlink() else "")
        )
    if check_log:
        log = paths.run_dir / "log_sw"
        tail = log.read_text(errors="replace")[-4000:] if log.is_file() else ""
        if STARWALL_FINISHED not in tail:
            raise ShotfileError(
                f"{log} does not end with {STARWALL_FINISHED!r}: STARWALL has not "
                "finished (or failed), so the response is not archived"
            )
    _check_response_n_bnd(response, n_pol)
    if archive_target.exists():
        raise FileExistsError(
            f"{archive_target} exists already; not replacing an archived response "
            "(move it aside by hand if it should be replaced)"
        )
    if dry_run:
        return action
    import shutil

    shutil.copy2(response, archive_target)
    response.unlink()
    if link_back:
        fs.symlink_file(archive_target, response)
    return action
