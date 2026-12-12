"""Staging and running a ptrace: the executable a case's ptrace_exe names,
unmodified, against that case's restarts, as its ptrace_* fields configure
it (ashen.cases). Whatever it is called: ashen goes by what it writes --
its files and log lines (ashen.particle_programs) -- not by its name.

Each ptrace runs in its own folder, ``<run>/ptrace/<executable name>/``
-- for a trace with ptrace_gc settings, a folder under that named by its
energy and marker count (ptrace_dir), so one trace does not overwrite
another.
Restarts, the namelist and profile files are symlinked in, relative to the
folder, so the run can still be moved or renamed. The relative path runs
between the *resolved* folder and target (_relative_link), so the links also
hold when ``<run>/ptrace`` is itself a link to another filesystem (e.g.
scratch, to keep big ptrace_diag.h5 files off a quota); the restart links are
removed again once the program exits, leaving only what it produced. A particle file for a program that
reads one is *copied*: the program overwrites part_restart.h5 with its
final state, and through a symlink that would clobber the original.

**How the restarts are linked.** The programs find their fields through
``read_jorek_fields_interp_linear`` (``mod_fields_linear.f90``), which:

- after file ``i`` looks for ``i+1 .. i+20`` only, so restarts written
  every 200 steps are never found;
- builds each name with ``rst_file_ind_fmt(1)`` alone (6 digits in
  jorek_RE), with no fallback to the other width;
- for ex6/ex7, picks its first file with ``last_file_before_time``, which
  lists ``jorek[0-9]*.h5`` through ``grep -o '[0-9]\\{5\\}'`` and opens
  ``'jorek'//i0.5//'.h5'`` -- 5 digits only.

So the chosen restarts are linked in as a consecutive sequence
(``index 0 = start_step, 1 = the next restart, ...``) under *both* widths,
``jorek00003.h5`` and ``jorek000003.h5``. Each file carries its own time
(``t_now``), so the renumbering loses nothing. The extra width does not
confuse ``last_file_before_time``: a 6-digit ``jorek0000NM.h5`` greps to
``0000N`` and sorts right after ``jorek0000N.h5``, so the numbers it
bisects over stay in ascending order. The start restart is also linked as
``jorek_restart.h5``, the name the reader uses for a frozen field (``i=-1``).

A case's ptrace_inputs are copied in under their own names, like a
particle file. A case's ptrace_<setting> keys (ptrace_dt, ptrace_initialiser,
...), over ashen's defaults for the rest, are written into
ptrace_settings.nml -- the one settings file ptrace_gc reads, and so the
record, kept in the trace folder, of what that trace ran with.

Which restarts: ptrace_start_step to ptrace_end_step, each defaulting to
the run's first and last restart (traced_steps).

A trace runs here (plan.job None: mpirun with the case's ptrace_n_mpi), or
is queued with a jobscript from site.toml's jobscripts folder, which is
then part of its fingerprint in ptrace_n_mpi's place (its srun sets the
ranks). A queued trace keeps its restart links until poll_job finds its
job ended and concludes it.

A trace is cached like the other gathers: it reruns only if its settings,
restarts, particle file or executable changed since it last completed, or
under --force.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from ashen.cases import Case
from ashen.config import Site
from ashen.jorek2 import tool_output_enabled
from ashen.padding import JOREK_PAD_WIDTHS, restart_name, restart_steps
from ashen.paths import RunPaths
from ashen.runner import job_name
from ashen.shotfile import load_shotfile
from ashen.castor_io import load_two_col_data
from ashen.particle_programs import (
    BOUNDARY_FILE,
    DIAG_FILES,
    LOST_MARKER,
    NOTE_MARKER,
    OUTPUT_FILES,
    RETIRED_SETTINGS_FILES,
    SETTINGS_FILE,
    PtraceSettingsError,
    boundary_file_text,
    describe_settings,
    resolve_settings,
    settings_namelist,
)

__all__ = [
    "LOG_FILE",
    "META_FILE",
    "QueuedJob",
    "PARTICLES_FILE",
    "PtraceError",
    "PtracePlan",
    "PtraceResult",
    "is_current",
    "other_traces",
    "ptrace_label",
    "settings_label",
    "last_error",
    "last_jobscript",
    "poll_job",
    "run_path",
    "ptrace_dir",
    "ptrace_exe_path",
    "plan_ptrace",
    "run_ptrace",
    "stage",
    "trace_summary",
    "traced_start",
    "traced_steps",
]

#: Folder, under the run folder, that holds one subfolder per trace.
TRACE_DIR = "ptrace"

#: The particle file the programs read at the start and write at the end.
PARTICLES_FILE = "part_restart.h5"

#: Files ashen itself writes into the ptrace folder.
META_FILE = "ptrace_meta.json"
LOG_FILE = "ptrace.log"

#: The start restart, under the name the field reader uses for a frozen field.
STATIC_RESTART = "jorek_restart.h5"

#: The restart whose current profile ptrace_gc's current_pdf_simple samples
#: (ptrace_pdf_step, else the start step).
PDF_RESTART = "jorek_pdf.h5"

#: Left behind by last_file_before_time if it is interrupted mid-listing.
_FILENUMS_GLOB = ".jorek_filenums.*"


class PtraceError(RuntimeError):
    """A trace that cannot be staged, or whose program failed."""


@dataclass(frozen=True)
class PtracePlan:
    """Everything a trace will do, decided before anything is written."""

    case: Case
    run_dir: Path
    work_dir: Path
    exe: Path
    #: Restart steps traced through, in order; the i-th is linked as index i.
    steps: list[int]
    #: (name in work_dir, file it points at): restarts, namelist, profiles.
    links: list[tuple[str, Path]]
    #: (name in work_dir, file copied there): the particle file, if any.
    copies: list[tuple[str, Path]]
    #: The namelist piped to the program on stdin (a name in `links`).
    namelist: str
    #: Shell script run in work_dir.
    command: str
    omp_threads: int
    #: Changes whenever anything that affects the result changes.
    fingerprint: str
    #: (name in work_dir, text): files ashen writes there itself -- the
    #: trace's settings as ptrace_settings.nml.
    writes: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    #: Every ptrace_gc setting the trace runs with (resolve_settings): the
    #: case's ptrace_<setting> keys over the defaults. Empty for a case that
    #: sets none -- a program that reads no settings file.
    settings: dict = dataclasses.field(default_factory=dict)
    #: The jobscript (a file in site.toml's jobscripts folder, e.g. "2h")
    #: the trace is queued with, or None to run it here (`ptrace --run_i`).
    job: str | None = None

    @property
    def restart_links(self) -> list[str]:
        """The links to JOREK restarts -- only needed while the program
        runs, so removed again afterwards (see run_ptrace)."""
        return [name for name, _ in self.links if name.startswith("jorek")]

    def describe_settings(self) -> list[str]:
        """The trace's settings, one "name = value" line each, defaults
        marked -- what `ptrace` prints when it runs or queues the trace."""
        if not self.settings:
            return []
        return describe_settings(self.settings, self.case.ptrace_settings)

    def describe(self) -> list[str]:
        """Human-readable plan, for --dry-run."""
        lines = [f"folder   {self.work_dir}", f"exe      {self.exe}"]
        restarts = set(self.restart_links)
        lines += [
            f"link     {name} -> {target}" + ("  (removed after the run)" if name in restarts else "")
            for name, target in self.links
        ]
        lines += [f"copy     {name} <- {source}" for name, source in self.copies]
        for name, text in self.writes:
            lines += [f"write    {name}:"]
            # The settings as a person reads them; the file spells out
            # every marker of a per-marker list.
            if name == SETTINGS_FILE:
                shown = self.describe_settings()
            elif name == BOUNDARY_FILE:
                shown = [f"{text.splitlines()[0]} points of original_bnd.dat: the outline "
                         "a marker has left the plasma by crossing"]
            else:
                shown = [line for line in text.splitlines() if not line.startswith("!")]
            lines += [f"           {line}" for line in shown]
        lines += ["queue:" if self.job else "run:"]
        lines += [f"           {line}" for line in self.command.splitlines()]
        return lines


@dataclass(frozen=True)
class PtraceResult:
    """What run_ptrace did."""

    #: False when the trace was already current and nothing ran.
    ran: bool
    #: The program stopped at a lost particle (ex7_jorek's LOST_MARKER).
    lost: bool = False
    #: Log lines the program marks as worth seeing (NOTE_MARKER), e.g.
    #: ptrace_gc stopping at the last restart before t_span was done -- and
    #: ashen's own, e.g. that no part_restart.h5 was written.
    notes: tuple[str, ...] = ()
    #: The SLURM job the trace was queued as (`ptrace --run`), if it was.
    job_id: str | None = None


def traced_steps(case: Case, available: list[int]) -> list[int]:
    """The restart steps a case traces through, in order: from
    ptrace_start_step to ptrace_end_step, which default to the first and
    last of `available` (the run's restarts)."""
    if not available:
        raise PtraceError(f"case {case.name!r}: the run has no restarts (jorek<step>.h5)")
    start, end = case.ptrace_start_step, case.ptrace_end_step
    if start is None:
        start = available[0]
    if start not in available:
        nearby = [s for s in available if abs(s - start) <= 1000][:10]
        raise PtraceError(
            f"case {case.name!r}: no restart for ptrace_start_step {start}"
            + (f"; nearby: {nearby}" if nearby else "")
        )
    return [s for s in available if s >= start and (end is None or s <= end)]


def traced_start(case: Case, run_dir: Path) -> int | None:
    """The step a case's trace started at, for the plots: ptrace_start_step,
    else the first step its last trace actually ran from (ptrace_meta.json),
    else the run's first restart. None if the run has no restarts."""
    if case.ptrace_start_step is not None:
        return case.ptrace_start_step
    steps = _read_meta(ptrace_dir(case, run_dir)).get("steps")
    if steps:
        return int(steps[0])
    available = restart_steps(run_dir)
    return available[0] if available else None


def _file_stamp(path: Path | None) -> list[int] | None:
    if path is None or not path.is_file():
        return None
    stat = path.stat()
    return [stat.st_mtime_ns, stat.st_size]


#: Case fields that decide a trace's result -- the fingerprint's input.
#: ptrace_omp_threads is left out: it changes how the work is spread, not the
#: answer. ptrace_n_mpi stays in: re_gc samples its particle count per rank.
_RESULT_FIELDS = (
    "ptrace_exe", "ptrace_start_step", "ptrace_end_step", "ptrace_particles",
    "ptrace_inputs", "ptrace_n_mpi", "namelist", "ptrace_settings", "ptrace_pdf_step",
)


def run_path(run_dir: Path, path: str | Path) -> Path:
    """A ptrace_* path: relative to the run folder unless absolute,
    normalised so "../" works. Every ptrace_* path resolves this one way."""
    path = Path(path)
    if not path.is_absolute():
        path = Path(os.path.normpath(Path(run_dir) / path))
    return path


def ptrace_exe_path(case: Case, run_dir: Path) -> Path:
    """The executable case.ptrace_exe names (see run_path)."""
    if case.ptrace_exe is None:
        raise PtraceError(f"case {case.name!r} has no ptrace_exe")
    return run_path(run_dir, case.ptrace_exe)


def ptrace_label(case: Case) -> str | None:
    """What tells one ptrace_gc trace of a case from another, as a folder
    name: its kinetic energy, in whole eV, and marker count, e.g.
    ``E10000000eV_n1000`` (markers of several energies: the range,
    ``E1000000-10000000eV``). Always plain integers, so the names sort and
    match however a number was written in cases.toml. None for a case that
    sets no ptrace_<setting> keys -- a program that takes none."""
    return settings_label(case.ptrace_settings)


def settings_label(settings: dict) -> str | None:
    """ptrace_label's name for a trace with these settings ({"E_kin_eV":
    [...], "n_markers": n, ...}): only those two count. None with neither."""
    parts = []
    energies = settings.get("E_kin_eV")
    if energies:
        low, high = round(min(energies)), round(max(energies))
        parts.append(f"E{low}eV" if low == high else f"E{low}-{high}eV")
    if "n_markers" in settings:
        parts.append(f"n{settings['n_markers']}")
    return "_".join(parts) or None


def ptrace_dir(case: Case, run_dir: Path) -> Path:
    """The folder a case's ptrace runs in, and where its outputs land:
    ``<run>/ptrace/<executable filename>/``, and under that -- for a trace
    with ptrace_gc settings -- ``<ptrace_label>/``, so traces at another
    energy or marker count are kept side by side rather than overwritten.
    The plots read the folder of the case's current settings."""
    folder = Path(run_dir) / TRACE_DIR / ptrace_exe_path(case, run_dir).name
    label = ptrace_label(case)
    return folder / label if label else folder


def other_traces(case: Case, run_dir: Path) -> list[str]:
    """The labels of the case's other traces with the same executable: the
    sibling folders of ptrace_dir that hold a trace (its ptrace_meta.json)."""
    here = ptrace_dir(case, run_dir)
    if ptrace_label(case) is None or not here.parent.is_dir():
        return []
    return sorted(
        entry.name for entry in here.parent.iterdir()
        if entry.is_dir() and entry != here and (entry / META_FILE).is_file()
    )


def plan_ptrace(
    case: Case, run_dir: Path, site: Site, *, omp_threads: int, job: str | None = None,
) -> PtracePlan:
    """Decide everything about a case's ptrace without touching disk.

    omp_threads is the fallback for a case that leaves ptrace_omp_threads at 0.
    job names a jobscript in site.toml's jobscripts folder to queue the trace
    with (`ptrace --run`); None runs it here, with the case's ptrace_n_mpi
    ranks and ptrace_omp_threads threads (`ptrace --run_i`).
    """
    run_dir = Path(run_dir)
    exe = ptrace_exe_path(case, run_dir)
    steps = traced_steps(case, restart_steps(run_dir))
    paths = RunPaths.detect(run_dir)
    links = [
        (restart_name(index, width), paths.restart(step))
        for index, step in enumerate(steps)
        for width in JOREK_PAD_WIDTHS
    ]
    links.append((STATIC_RESTART, paths.restart(steps[0])))
    pdf_step = case.ptrace_pdf_step if case.ptrace_pdf_step is not None else steps[0]
    if not paths.restart(pdf_step).is_file():
        raise PtraceError(f"case {case.name!r}: no restart for ptrace_pdf_step {pdf_step}")
    links.append((PDF_RESTART, paths.restart(pdf_step)))

    namelist = run_dir / case.namelist
    if not namelist.is_file():
        raise PtraceError(f"case {case.name!r}: namelist {namelist} not found")
    links.append((namelist.name, namelist))
    links += [
        (name, run_dir / name)
        for name in paths.profile_files
        if (run_dir / name).is_file()
    ]

    copies = []
    particles = None
    if case.ptrace_particles is not None:
        particles = run_path(run_dir, case.ptrace_particles)
        if not particles.is_file():
            raise PtraceError(
                f"case {case.name!r}: ptrace_particles {case.ptrace_particles!r} not found "
                f"(looked for {particles}; ptrace_* paths are relative to the run folder)"
            )
        copies.append((PARTICLES_FILE, particles))
    for entry in case.ptrace_inputs:
        source = run_path(run_dir, entry)
        if not source.is_file():
            raise PtraceError(
                f"case {case.name!r}: ptrace_inputs file {entry!r} not found "
                f"(looked for {source}; ptrace_* paths are relative to the run folder)"
            )
        copies.append((source.name, source))
    writes = []
    resolved: dict = {}
    if case.ptrace_settings:
        try:
            resolved = resolve_settings(case.ptrace_settings)
        except PtraceSettingsError as exc:
            raise PtraceError(f"case {case.name!r}: {exc}") from None
        writes.append((SETTINGS_FILE, settings_namelist(resolved, header=(
            f"case {case.name}: restart steps {steps[0]}..{steps[-1]} "
            f"({len(steps)}), linked from index 0; jorek_pdf.h5 is step {pdf_step}",
        ))))

    # stop_when_stalled counts a marker as gone once it is outside the
    # plasma boundary, where the run has one inside its grid (extend_bnd).
    original_boundary = run_dir / "original_bnd.dat"
    stall_boundary = None
    if resolved.get("stop_when_stalled") and original_boundary.is_file():
        stall_boundary = original_boundary
        writes.append((BOUNDARY_FILE, boundary_file_text(load_two_col_data(original_boundary))))

    work_dir = ptrace_dir(case, run_dir)
    settings = {key: getattr(case, key) for key in _RESULT_FIELDS}
    # Every setting, defaults included: a default that changes in ashen
    # changes the result as much as a key the case sets.
    settings["ptrace_settings"] = resolved
    settings["ptrace_particles"] = str(particles) if particles else None
    settings["ptrace_inputs"] = [str(source) for name, source in copies if name != PARTICLES_FILE]
    fingerprint_input = {
        "settings": settings, "steps": steps, "exe": exe.name,
        "exe_stamp": _file_stamp(exe),
        "copy_stamps": [_file_stamp(source) for _, source in copies],
    }
    if stall_boundary is not None:
        # Where the trace stops depends on the outline: a changed one retraces.
        fingerprint_input["stall_boundary"] = hashlib.sha256(
            stall_boundary.read_bytes()
        ).hexdigest()

    threads = case.ptrace_omp_threads or omp_threads
    if job is None:
        mpirun = site.launch.mpirun_cmd(case.ptrace_n_mpi)
        command = "\n".join(
            line for line in (
                site.launch.interactive_prelude,
                # After the prelude, which may export its own (site.example.toml's does).
                f"export OMP_NUM_THREADS={threads}",
                f"{mpirun} {exe} < {namelist.name}".strip(),
            ) if line
        )
    else:
        jobscript = _jobscript(site, job)
        # The jobscript's own srun decides the ranks, not ptrace_n_mpi -- and
        # re_gc samples its particle count per rank, so which jobscript (and
        # what is in it) is part of the result instead.
        settings["ptrace_n_mpi"] = None
        fingerprint_input["jobscript"] = [
            job, hashlib.sha256(jobscript.read_bytes()).hexdigest(),
        ]
        # The jobscripts take <exe> <stdin file> <log> [job name] and run
        # `srun ./"$exe" < ./"$input" | tee "$log"` in the submitting folder
        # (#SBATCH -D ./), so the exe goes in relative to the trace folder.
        command = "\n".join(
            line for line in (
                site.launch.batch_prelude,
                " ".join(shlex.quote(word) for word in (
                    "sbatch", "--parsable", str(jobscript),
                    _relative_link(exe, work_dir), namelist.name, LOG_FILE,
                    _job_name(case, run_dir),
                )),
            ) if line
        )
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_input, sort_keys=True).encode()
    ).hexdigest()

    return PtracePlan(
        case=case, run_dir=run_dir,
        work_dir=work_dir,
        exe=exe, steps=steps, links=links, copies=copies, namelist=namelist.name,
        command=command, omp_threads=threads, fingerprint=fingerprint,
        writes=writes, job=job, settings=resolved,
    )


def _jobscript(site: Site, job: str) -> Path:
    """The jobscript `ptrace --run -job <job>` queues with: a file in
    site.toml's jobscripts folder."""
    folder = site.jobscripts
    path = folder / job
    if Path(job).name != job or not path.is_file():
        known = sorted(p.name for p in folder.iterdir() if p.is_file()) if folder.is_dir() else []
        raise PtraceError(
            f"no jobscript {job!r} in {folder}"
            + (f"; there: {', '.join(known)}" if known else " (site.toml's jobscripts)")
        )
    return path


def _job_name(case: Case, run_dir: Path) -> str:
    """The SLURM job name: "pt_" and the run's g, li and eta as
    runner.job_name writes them, read from its shotfile.py; without a
    shotfile that loads, the last part of the case's name."""
    try:
        return "pt_" + job_name(load_shotfile(run_dir / "shotfile.py"))
    except Exception:
        # Only a label: a run folder without a readable shotfile still queues.
        tail = case.name.rstrip("/").rsplit("/", 1)[-1]
        return "pt_" + re.sub(r"[^A-Za-z0-9._-]", "_", tail)


def _read_meta(work_dir: Path) -> dict:
    try:
        return json.loads((work_dir / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_meta(work_dir: Path, meta: dict) -> None:
    (work_dir / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")


def _write_meta(
    plan: PtracePlan, *, complete: bool, lost: bool = False, notes: tuple[str, ...] = (),
    **extra,
) -> None:
    meta = {
        "fingerprint": plan.fingerprint,
        "complete": complete,
        "lost": lost,
        "notes": list(notes),
        "case": plan.case.name,
        "steps": plan.steps,
        "exe": plan.exe.name,
        "copied": [name for name, _ in plan.copies],
        "jobscript": plan.job,
        **extra,
    }
    _save_meta(plan.work_dir, meta)


def last_jobscript(case: Case, run_dir: Path) -> str | None:
    """The jobscript the case's last trace was queued with (None: run here,
    or never traced) -- the launch to compare the current settings against."""
    return _read_meta(ptrace_dir(case, run_dir)).get("jobscript")


def is_current(plan: PtracePlan) -> bool:
    """Whether this exact trace already ran to completion."""
    meta = _read_meta(plan.work_dir)
    return meta.get("fingerprint") == plan.fingerprint and meta.get("complete") is True


def _is_managed(entry: Path, plan: PtracePlan, previously_copied: list[str]) -> bool:
    """Whether ashen or the program put `entry` in the ptrace folder. Only
    these are cleared on restaging; anything else is left alone."""
    return (
        entry.is_symlink()
        or entry.name in (
            META_FILE, LOG_FILE, SETTINGS_FILE, BOUNDARY_FILE, *RETIRED_SETTINGS_FILES,
            *OUTPUT_FILES,
        )
        or entry.name in previously_copied
        or entry.name in dict(plan.copies)
        or entry.match("part_restart*.h5")
        or entry.match(_FILENUMS_GLOB)
    )


def _relative_link(target: Path | str, folder: Path | str) -> str:
    """The path from `folder` to `target` for a symlink in `folder` (or a
    command run there). Taken between the resolved paths: the kernel follows
    ``..`` from where the folder really is, so a path worked out from the
    unresolved ones breaks when the folder sits behind a symlink."""
    return os.path.relpath(os.path.realpath(target), os.path.realpath(folder))


def stage(plan: PtracePlan) -> None:
    """Populate the ptrace folder, clearing only what a trace put there before.

    A leftover part_restart.h5 in particular must go: a program that reads
    one would otherwise continue the last trace instead of starting fresh.
    """
    work_dir = plan.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    previously_copied = _read_meta(work_dir).get("copied", [])
    for entry in work_dir.iterdir():
        if _is_managed(entry, plan, previously_copied):
            entry.unlink()
    for name, target in plan.links:
        (work_dir / name).symlink_to(_relative_link(target, work_dir))
    for name, source in plan.copies:
        shutil.copy2(source, work_dir / name)
    for name, text in plan.writes:
        (work_dir / name).write_text(text, encoding="utf-8")
    _write_meta(plan, complete=False, particles_stamp=_file_stamp(work_dir / PARTICLES_FILE))


def _log_tail(log: Path, n: int = 15) -> str:
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n  ".join(lines[-n:])


def _launch(plan: PtracePlan) -> int:
    """Run the plan's command in its folder, writing everything to ptrace.log
    (and echoing it live under --tool-output). Returns the exit status."""
    echo = tool_output_enabled()
    with open(plan.work_dir / LOG_FILE, "w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            plan.command, shell=True, cwd=plan.work_dir,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )
        for raw in iter(proc.stdout.readline, b""):
            text = raw.decode(errors="replace")
            log.write(text)
            if echo:
                sys.stderr.write(text)
                sys.stderr.flush()
        proc.stdout.close()
        return proc.wait()


def _remove_restart_links(work_dir: Path) -> None:
    """The restart links are the program's input, not a result: leave the
    folder holding only what the run produced. (Every one is named jorek*;
    see PtracePlan.restart_links.)"""
    for entry in work_dir.glob("jorek*"):
        if entry.is_symlink():
            entry.unlink()


def _compact_diagnostics(work_dir: Path) -> tuple[str, ...]:
    """Once a program has ended, repack its diagnostics file to the size of
    its data (ashen.diag_repack: JOREK writes it ~50000/n_markers times too
    big). Lossless; a file that cannot be repacked is left as it is. Notes
    saying what was done."""
    from ashen.diag_repack import repack

    notes = []
    for name in DIAG_FILES:
        path = work_dir / name
        if not path.is_file():
            continue
        try:
            result = repack(path)
        except Exception as exc:  # never lose a trace's output over its size
            notes.append(f"{name} left as written, not repacked: {exc}")
            continue
        if result.skipped is None:
            notes.append(f"{name} repacked from {_human_size(result.before)} to "
                         f"{_human_size(result.after)}, losslessly")
    return tuple(notes)


def _human_size(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} TB"


def _outcome(work_dir: Path) -> tuple[bool, tuple[str, ...], bool]:
    """(lost, notes, wrote_particles) from what a finished program left:
    its log, and a part_restart.h5 it wrote -- not one ashen copied in from
    ptrace_particles and the program left untouched (stage records that
    one's stamp)."""
    log = work_dir / LOG_FILE
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    stamp = _file_stamp(work_dir / PARTICLES_FILE)
    wrote = stamp is not None and stamp != _read_meta(work_dir).get("particles_stamp")
    return LOST_MARKER in text, _notes(text, NOTE_MARKER), wrote


def run_ptrace(plan: PtracePlan, *, force: bool = False) -> PtraceResult:
    """Stage and run one trace (plan.job None), or stage and queue it with
    plan.job's jobscript -- unless it is already current.

    Raises PtraceError if the executable is missing, the program exits
    non-zero, sbatch fails, or a job queued for this trace earlier is still
    queued or running (restaging would pull its files from under it, so not
    even --force does that). A program that stops at its first lost particle
    (ex7_jorek's LOST_MARKER) has done what it does, and is reported as
    lost; one that exits 0 without writing part_restart.h5 gets a note.
    A queued trace is concluded later, by poll_job.
    """
    queued = poll_job(plan.work_dir)
    if queued is not None and queued.running:
        raise PtraceError(
            f"case {plan.case.name!r}: job {queued.job_id} ({queued.state}) is still queued "
            f"or running for this trace; wait for it, or `scancel {queued.job_id}` first"
        )
    if not force and is_current(plan):
        meta = _read_meta(plan.work_dir)
        return PtraceResult(
            ran=False, lost=meta.get("lost", False), notes=tuple(meta.get("notes", ())),
            job_id=meta.get("job_id"),
        )
    if not plan.exe.is_file():
        raise PtraceError(
            f"case {plan.case.name!r}: ptrace_exe {plan.case.ptrace_exe!r} not found "
            f"(looked for {plan.exe}; ptrace_exe is relative to the run folder). "
            "Build it with `make <program>` in the JOREK checkout, with the same "
            "MODEL as this run, and copy the binary there."
        )
    stage(plan)
    if plan.job is not None:
        return _submit(plan)
    try:
        status = _launch(plan)
    finally:
        _remove_restart_links(plan.work_dir)
    compacted = _compact_diagnostics(plan.work_dir)
    log = plan.work_dir / LOG_FILE
    if status != 0:
        raise PtraceError(
            f"case {plan.case.name!r}: {plan.exe.name} exited {status}; "
            f"last lines of {log}:\n  {_log_tail(log)}"
        )
    lost, notes, wrote = _outcome(plan.work_dir)
    if not lost and not wrote:
        notes += (
            f"{plan.exe.name} exited 0 without writing {PARTICLES_FILE}, which every "
            f"JOREK particle program writes at the end -- see {log}",
        )
    notes += compacted
    _write_meta(plan, complete=True, lost=lost, notes=notes)
    return PtraceResult(ran=True, lost=lost, notes=notes)


def _submit(plan: PtracePlan) -> PtraceResult:
    """Queue a staged trace with sbatch. The restart links stay until
    poll_job finds the job finished: the job reads them."""
    proc = subprocess.run(
        plan.command, shell=True, cwd=plan.work_dir,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    # sbatch --parsable prints "<id>" or "<id>;<cluster>"; the prelude may print first.
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    job_id = lines[-1].split(";")[0] if lines else ""
    if proc.returncode != 0 or not job_id.isdigit():
        _remove_restart_links(plan.work_dir)
        raise PtraceError(
            f"case {plan.case.name!r}: sbatch failed (exit {proc.returncode}):\n  "
            + "\n  ".join(lines[-15:])
        )
    _write_meta(
        plan, complete=False, job_id=job_id,
        particles_stamp=_read_meta(plan.work_dir).get("particles_stamp"),
    )
    return PtraceResult(ran=True, job_id=job_id)


#: SLURM states of a job that has ended (squeue may still list one briefly).
_ENDED = frozenset({
    "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL",
    "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED",
})


@dataclass(frozen=True)
class QueuedJob:
    """A trace queued with `ptrace --run`, as poll_job found it."""

    job_id: str
    #: SLURM's state for it (PENDING, RUNNING, COMPLETED, TIMEOUT, ...), or
    #: "" once SLURM no longer knows the job.
    state: str
    #: Still queued or running: its folder must be left alone.
    running: bool
    #: Once it has ended: what it did, or why it is counted as failed.
    result: PtraceResult | None = None
    error: str | None = None


def _slurm(command: list[str]) -> str:
    try:
        proc = subprocess.run(command, capture_output=True, text=True)
    except FileNotFoundError:
        raise PtraceError(
            f"cannot ask SLURM about a queued trace: {command[0]} not found "
            "(run ptrace on the machine the job was queued from)"
        ) from None
    return proc.stdout if proc.returncode == 0 else ""


def _job_state(job_id: str) -> tuple[str, bool]:
    """(state, still running). squeue lists live jobs; sacct, if the site
    keeps accounting, says how an ended one ended."""
    state = _slurm(["squeue", "-h", "-j", job_id, "-o", "%T"]).strip().split("\n")[0].strip()
    if state and state not in _ENDED:
        return state, True
    if not state:
        try:
            out = _slurm(["sacct", "-n", "-X", "-P", "-j", job_id, "-o", "State"])
        except PtraceError:
            out = ""
        words = out.split()
        # "CANCELLED by 1234" -> CANCELLED
        state = words[0] if words else ""
    return state, False


def poll_job(work_dir: Path) -> QueuedJob | None:
    """The job a trace was last queued as, concluding it if it has ended:
    restart links removed, its outcome written to ptrace_meta.json (so it
    is cached, or reported failed, from then on). None if the folder's last
    trace was not queued, or its job was concluded already.

    A queued trace's exit status is lost -- the jobscripts pipe the program
    through `tee` -- so it counts as done only if SLURM did not report it
    failed *and* it wrote part_restart.h5 (every JOREK particle program
    does, at the end) or stopped at a lost particle.
    """
    work_dir = Path(work_dir)
    meta = _read_meta(work_dir)
    job_id = meta.get("job_id")
    if not job_id or meta.get("complete") or meta.get("job_state") is not None:
        return None
    state, running = _job_state(job_id)
    if running:
        return QueuedJob(job_id=job_id, state=state, running=True)

    _remove_restart_links(work_dir)
    lost, notes, wrote = _outcome(work_dir)
    notes += _compact_diagnostics(work_dir)
    log = work_dir / LOG_FILE
    error = None
    if state and state != "COMPLETED":
        error = f"job {job_id} ended {state}"
        if state == "TIMEOUT":
            error += " (out of time: a longer jobscript, e.g. -job 23h, or a shorter trace)"
    elif not lost and not wrote:
        error = f"job {job_id} ended without the program writing {PARTICLES_FILE}"
    if error is not None:
        slurm_logs = sorted(p.name for p in work_dir.glob(f"*.{job_id}.*"))
        error += (
            f"; see {log}" + (f" and {', '.join(slurm_logs)}" if slurm_logs else "")
            + (f"; its last lines:\n  {_log_tail(log)}" if log.is_file() else "")
        )
    meta.update(
        complete=error is None, lost=lost, notes=list(notes),
        job_state=state or "ended", error=error,
    )
    _save_meta(work_dir, meta)
    result = None if error else PtraceResult(ran=True, lost=lost, notes=notes, job_id=job_id)
    return QueuedJob(job_id=job_id, state=state, running=False, result=result, error=error)


# --- what a finished trace covered, from ptrace_gc's log ----------------------

_LOG_FLOAT = r"([-+0-9.EeDd]+)"
_LOG_START = re.compile(r"ptrace_gc: start time\s+" + _LOG_FLOAT + " s")
_LOG_RESTART = re.compile(r"ptrace_gc: restart step (\d+) at t =\s*" + _LOG_FLOAT + " s")
_LOG_TO_LAST = re.compile(r"ptrace_gc: tracing to the last restart, step (\d+), t =\s*"
                          + _LOG_FLOAT + " s")
_LOG_SPAN_CAPPED = "ptrace_gc: NOTE: stopped early -- t_span runs to"
_LOG_DONE = re.compile(r"ptrace_gc: done at t =\s*" + _LOG_FLOAT
                       + r" s,\s*(\d+) of (\d+) markers lost")
_LOG_EARLY_STOPS = (
    ("ptrace_gc: NOTE: losses stalled -- stopped", "losses stalled"),
    ("ptrace_gc: NOTE: every marker is off the grid -- stopped", "every marker off the grid"),
)
_SETTINGS_T_SPAN = re.compile(r"^\s*t_span\s*=\s*([^\s,!/]+)", re.MULTILINE)


def _log_float(text: str) -> float:
    return float(text.lower().replace("d", "e"))


def _step_at(t: float, table: list[tuple[int, float]]) -> tuple[float, bool] | None:
    """The JOREK step at time t, interpolated linearly in time between the
    restarts around it, and whether t is a restart's own time; None outside
    the table (a t_span past the last restart, in its frozen field)."""
    for (s0, t0), (s1, t1) in zip(table, table[1:]):
        if t0 <= t <= t1:
            if abs(t - t0) <= 1e-9 * max(abs(t0), 1e-12):
                return float(s0), True
            if abs(t - t1) <= 1e-9 * max(abs(t1), 1e-12):
                return float(s1), True
            return s0 + (s1 - s0) * (t - t0) / (t1 - t0), False
    if table and abs(t - table[-1][1]) <= 1e-9 * max(abs(table[-1][1]), 1e-12):
        return float(table[-1][0]), True
    return None


def trace_summary(work_dir: Path) -> list[str]:
    """Lines saying what a finished trace covered, from ptrace_gc's log
    (ptrace.log) and settings: how many markers and how many were lost, and
    how far it got -- traced time against the time it was set to trace,
    in microseconds, and the JOREK steps that spans (from the restart table
    it logs; interpolated in time between restarts, so marked ~), with why
    it stopped early if it did. Empty when the log has no 'done' line (a
    trace that did not finish, or another program)."""
    work_dir = Path(work_dir)
    log = work_dir / LOG_FILE
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    done = _LOG_DONE.search(text)
    start = _LOG_START.search(text)
    if done is None or start is None:
        return []
    t_end, n_lost, n_markers = _log_float(done.group(1)), int(done.group(2)), int(done.group(3))
    t_start = _log_float(start.group(1))
    table = sorted(
        {int(m.group(1)): _log_float(m.group(2)) for m in _LOG_RESTART.finditer(text)}.items(),
        key=lambda item: item[1],
    )

    # where the trace was set to end: the last restart, or t_span on (cut
    # back to the last restart when the fields ran out, as ptrace_gc logs)
    t_stop = None
    to_last = _LOG_TO_LAST.search(text)
    if to_last is not None:
        t_stop = _log_float(to_last.group(2))
    else:
        settings = work_dir / SETTINGS_FILE
        match = _SETTINGS_T_SPAN.search(
            settings.read_text(encoding="utf-8", errors="replace")) if settings.is_file() else None
        try:
            t_span = _log_float(match.group(1)) if match else 0.0
        except ValueError:
            t_span = 0.0
        if t_span > 0:
            t_stop = t_start + t_span
            if _LOG_SPAN_CAPPED in text and table:
                t_stop = max(table[-1][1], t_start)

    pct = f"{100 * n_lost / n_markers:.3g} %" if n_markers else "-"
    lines = [f"markers: {n_markers}, {n_lost} lost ({pct})"]

    traced = (t_end - t_start) * 1e6
    if t_stop is not None and t_stop > t_start:
        planned = (t_stop - t_start) * 1e6
        line = (f"traced {traced:.4g} / {planned:.4g} us "
                f"({100 * (t_end - t_start) / (t_stop - t_start):.3g} %)")
    else:
        line = f"traced {traced:.4g} us"
    first, last, target = (_step_at(t, table) for t in (t_start, t_end, t_stop or t_end))
    if first is not None and last is not None:
        reached = f"{'' if last[1] else '~'}{last[0]:.0f}"
        line += f", JOREK steps {first[0]:.0f} -> {reached}"
        if target is not None and t_stop is not None:
            line += f" / {target[0]:.0f}"
    lines.append(line)
    why = next((reason for marker, reason in _LOG_EARLY_STOPS if marker in text), None)
    if why is not None:
        lines.append(f"stopped early: {why}")
    return lines


def last_error(work_dir: Path) -> str | None:
    """Why the folder's last queued trace was counted as failed, if it was."""
    return _read_meta(Path(work_dir)).get("error")


def _notes(log_text: str, marker: str) -> tuple[str, ...]:
    """The log lines carrying marker, marker and surrounding space removed."""
    return tuple(
        line.split(marker, 1)[1].strip()
        for line in log_text.splitlines() if marker in line
    )
