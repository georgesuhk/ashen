"""``run_jorek`` entry point: prepare a run folder and submit JOREK jobs."""

from __future__ import annotations

import argparse
import copy
import math
import re
from datetime import date
from pathlib import Path

from ashen.case_notebook import NOTEBOOK_NAME, write_case_notebook
from ashen.cli._common import error, show_config
from ashen.config import SiteConfigError, load_site
from ashen.runner import (
    prepare_restart,
    restart_density_change,
    restart_rho_prof_change,
    prepare_run,
    submit_eq,
    submit_main,
    submit_restart,
    archive_starwall,
    submit_starwall,
)
from ashen.log_archive import archive_current_log
from ashen.paths import RunPaths
from ashen.scan import ScanError, apply_plan, format_value, load_scan, plan_scan, update_cases_toml
from ashen.shotfile import ShotfileError, load_shotfile, shotfile_text_with
from ashen.tstep_history import harvest
from ashen.tstep_plan import Settings, exe_build, format_plan, plan, planned_features
from ashen.tstep_suggest import restart_time


LEGACY_DENSITY_WARNING = (
    "--legacy-density: rho_prof.dat = rho_const / 1e20, the old, doubly normalised "
    "density (rho_const = 1e18 runs at 1e16 m^-3)"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_jorek",
        description="Prepare and submit a JOREK run from a shotfile.",
    )
    parser.add_argument(
        "shot_file",
        nargs="?",
        default=None,
        help="shotfile.py describing the run (required unless --show-config)",
    )
    parser.add_argument(
        "--show-config",
        action="store_true",
        help="print where site.toml was found and what each key resolved to",
    )
    parser.add_argument(
        "--site",
        type=Path,
        default=None,
        help="explicit site.toml (default: $ASHEN_SITE, then upward search)",
    )

    scan = parser.add_argument_group("several runs from one scan file")
    scan.add_argument("--scan", type=Path, default=None, metavar="FILE",
                      help="a scan file: list the run folders it would create; "
                           "with --apply, create and prepare them (and run the stages given)")
    scan.add_argument("--apply", action="store_true",
                      help="with --scan: create the folders instead of only listing them; "
                           "with --suggest-tstep: write the suggestion into the shotfile")
    scan.add_argument("--force", action="store_true",
                      help="with --scan --apply: also rewrite a run folder whose "
                           "shotfile.py differs from the scan's")

    stages = parser.add_argument_group("run stages")
    stages.add_argument("--dry-run", action="store_true",
                        help="show planned actions without touching disk")
    stages.add_argument("--run", action="store_true", help="submit the main run")
    stages.add_argument("--run_i", action="store_true", help="main run, interactive")
    stages.add_argument("--run_r", action="store_true", help="submit a restart run")
    stages.add_argument("-job", "--job", default=None, metavar="NAME",
                        help="jobscript for --run and --run_r, a file in site.toml's "
                             "jobscripts folder (e.g. 2h, 23h), instead of the shotfile's "
                             "jobscript. The shotfile is not changed.")
    stages.add_argument("--keep-inputs", action="store_true",
                        help="with --run_r: do not prepare the folder again. Only tstep_n, "
                             "nstep_n and nout of in_main_r are set from the shotfile; "
                             "profiles, boundary and every other namelist field stay as the "
                             "run was started with. For runs prepared by an older ashen.")
    stages.add_argument("--legacy-density", action="store_true",
                        help="write rho_prof.dat the old, incorrect way (before 2026-10-07): "
                             "rho_const / 1e20 in units of central_density, so the density is "
                             "normalised twice (rho_const = 1e18 runs at 1e16 m^-3). Only to "
                             "reproduce or continue runs prepared then.")
    stages.add_argument("--suggest-tstep", action="store_true",
                        help="plan this folder's next job as a sequence of time steps "
                             "(tstep_n / nstep_n, up to 10 stages) from the GMRES iterations "
                             "its logs and similar runs' records show (same build class, "
                             "nearest settings), capped for accuracy; with --apply, write "
                             "them into the shotfile, keeping the job's length. Launches "
                             "nothing. With tstep_plan = True in the shotfile this happens "
                             "by itself before preparing or launching.")
    stages.add_argument("--run_eq", action="store_true", help="equilibrium, interactive")
    stages.add_argument("--run_sw", action="store_true",
                        help="equilibrium then STARWALL: in the foreground, archiving the "
                             "response at once, or with the shotfile's starwall_jobscript "
                             "as a batch job, to archive with --archive_sw when it ends")
    stages.add_argument("--archive_sw", action="store_true",
                        help="after a batch STARWALL job (--run_sw with starwall_jobscript): "
                             "check log_sw finished and the response's N_bnd is n_pol, copy "
                             "it to template/symlink/starwall/ (never over an existing one) "
                             "and link it back. Prepares nothing; goes alone or with --dry-run.")
    return parser


def _keep_log(run_dir: Path, *, dry_run: bool) -> None:
    """Before a main run or restart tees over ``log``: keep it in logs/
    (ashen.log_archive), and update the run's time-step record. Raises
    OSError if the log cannot be kept -- launching would lose it. A record
    that cannot be updated only warns: the log is kept, it can be read later."""
    note = archive_current_log(run_dir, dry_run=dry_run)
    if note:
        print(note)
    if dry_run:
        return
    try:
        harvest(run_dir)
    except Exception as exc:  # the launch matters more than the record
        error(f"time-step record not updated (the logs are kept): {exc}")


def _submit(args, paths, site, params, *, dry_run: bool) -> int:
    """Launch the stages asked for; 1 if --run_sw could not start (an
    OSError from keeping the log propagates)."""
    if args.run_eq:
        submit_eq(paths, site, params, dry_run=dry_run)
    if args.run_i or args.run or args.run_r:
        _keep_log(paths.run_dir, dry_run=dry_run)
    if args.run_i:
        submit_main(paths, site, params, interactive=True, dry_run=dry_run)
    if args.run:
        submit_main(paths, site, params, interactive=False, dry_run=dry_run)
    if args.run_r:
        submit_restart(paths, site, params, dry_run=dry_run)
    if args.run_sw:
        try:
            commands = submit_starwall(paths, site, params, dry_run=dry_run)
        except (FileNotFoundError, FileExistsError, ShotfileError) as exc:
            error(f"--run_sw: {exc}")
            return 1
        if dry_run:
            for command in commands:
                print(f"  would run: {command.splitlines()[-1]}")
        elif params.starwall_jobscript is not None:
            print("STARWALL submitted; when the job has ended: run_jorek shotfile.py --archive_sw")
    return 0


def _archive_sw(args, params, site, run_dir: Path) -> int:
    """--archive_sw: archive a batch STARWALL job's response (runner.archive_starwall)."""
    try:
        action = archive_starwall(RunPaths(run_dir), site, params, dry_run=args.dry_run,
                                  link_back=True, check_log=True)
    except (OSError, ShotfileError) as exc:
        error(str(exc))
        return 1
    print(("would " if args.dry_run else "") + action)
    return 0


def _with_job(args, params, site):
    """``params`` with -job's jobscript in place of the shotfile's. Raises
    FileNotFoundError, naming the ones there are, if the folder has no such file."""
    if args.job is None:
        return params
    if not (site.jobscripts / args.job).is_file():
        have = sorted(p.name for p in site.jobscripts.iterdir() if p.is_file()) \
            if site.jobscripts.is_dir() else []
        raise FileNotFoundError(
            f"-job {args.job}: no such jobscript in {site.jobscripts}"
            + (f" (it has: {', '.join(have)})" if have else "")
        )
    # a copy with one field changed: dataclasses.replace would run the
    # shotfile's checks, and their warnings, a second time
    params = copy.copy(params)
    params.jobscript = args.job
    return params


def _restart_keeping_inputs(args, params, site, run_dir: Path) -> int:
    """--run_r --keep-inputs: set the run length in in_main_r and submit."""
    try:
        result = prepare_restart(params, site, run_dir, dry_run=args.dry_run)
    except FileNotFoundError as exc:
        error(str(exc))
        return 1
    if args.dry_run:
        print("Dry run -- no files were written. Planned actions:")
        for action in result.actions:
            print(f"  {action}")
    else:
        print(f"inputs kept; in_main_r: tstep_n = {params.tstep_n}, nstep_n = {params.nstep_n}, "
              f"nout = {params.nout}")
    try:
        _keep_log(result.paths.run_dir, dry_run=args.dry_run)
    except OSError as exc:
        error(f"the previous log could not be kept, so nothing was launched: {exc}")
        return 1
    command = submit_restart(result.paths, site, params, dry_run=args.dry_run)
    if args.dry_run:
        print(f"  would run: {command.splitlines()[-1]}")
    return 0


def _span(params) -> float:
    return sum(float(t) * float(n) for t, n in zip(params.tstep_n, params.nstep_n))


def _make_plan(params, site, run_dir: Path, *, t_now=...):
    """The time-step plan for this folder's next job (ashen.tstep_plan)."""
    build, flags = exe_build(site.exe / params.exe)
    result = plan(run_dir, site.root, span=_span(params), planned=planned_features(params),
                  build=build, onset=params.tstep_onset, t_now=t_now,
                  options=params.namelist_options,
                  settings=Settings(safety=params.tstep_safety, accuracy=params.tstep_accuracy))
    if build is None:
        result.notes.append(f"build class of exe {params.exe} not read: {flags}")
    return result


_PLAN_NOTE = re.compile(r"\s*# (was tstep_n = |tstep_n / nstep_n planned by run_jorek)")


def _write_plan(path: Path, params, result, how: str) -> None:
    """Set tstep_n / nstep_n in the shotfile to the plan, with one comment
    above saying so and what they were (replacing an earlier such comment).
    Raises OSError or ShotfileError."""
    text = shotfile_text_with(path.read_text(encoding="utf-8"),
                              {"tstep_n": result.tstep_n, "nstep_n": result.nstep_n},
                              source=path)
    lines = [line for line in text.splitlines() if not _PLAN_NOTE.match(line)]
    note = (f"# tstep_n / nstep_n planned by run_jorek ({how}, {date.today().isoformat()}); "
            f"before: tstep_n = {params.tstep_n}, nstep_n = {params.nstep_n}")
    at = next(i for i, line in enumerate(lines) if re.match(r"\s*tstep_n\s*=", line))
    lines.insert(at, note)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _suggest_tstep(args, params, site, run_dir: Path) -> int:
    """--suggest-tstep: print the plan; with --apply, write it."""
    result = _make_plan(params, site, run_dir)
    print(format_plan(result))
    if not result.stages:
        return 0
    if not args.apply:
        print(f"Nothing written. Add --apply to set tstep_n = {result.tstep_n}, "
              f"nstep_n = {result.nstep_n} in {args.shot_file}.")
        return 0
    path = Path(args.shot_file)
    try:
        _write_plan(path, params, result, "--suggest-tstep --apply")
    except (OSError, ShotfileError) as exc:
        error(str(exc))
        return 1
    print(f"{path}: tstep_n = {result.tstep_n}, nstep_n = {result.nstep_n}")
    return 0


def _auto_plan(args, params, site, run_dir: Path, shot_file: Path):
    """tstep_plan = True: plan before preparing or launching, write the plan
    into the shotfile and return the shotfile read again. A dry run only
    prints it. A plan that cannot be made leaves the shotfile as it is."""
    if not params.tstep_plan or (
        (args.run_eq or args.run_sw) and not (args.run or args.run_i or args.run_r)
    ):
        return params
    if args.run or args.run_i:
        t_now = None                       # a main run starts from t = 0
    elif args.run_r:
        t_now = restart_time(run_dir)
    else:
        t_now = ...                        # preparing only: as the folder stands
    result = _make_plan(params, site, run_dir, t_now=t_now)
    print(format_plan(result))
    if not result.stages:
        print("tstep_plan: no plan, the shotfile's tstep_n / nstep_n stay")
        return params
    if args.dry_run:
        print(f"tstep_plan (dry run): would set tstep_n = {result.tstep_n}, "
              f"nstep_n = {result.nstep_n}")
        return params
    _write_plan(shot_file, params, result, "tstep_plan")
    print(f"tstep_plan: {shot_file}: tstep_n = {result.tstep_n}, nstep_n = {result.nstep_n}")
    return _with_job(args, load_shotfile(shot_file), site)


def _ensure_notebook(run_dir: Path) -> None:
    """Put the viewer notebook in the run folder if it has none, before the
    shotfile is even read: a shotfile that run_jorek refuses (a q0 outside
    the reachable window, say) is exactly what the viewer helps to fix."""
    try:
        if write_case_notebook(run_dir) is not None:
            print(f"viewer notebook written: {run_dir / NOTEBOOK_NAME}")
    except OSError as exc:
        error(f"could not write {NOTEBOOK_NAME}: {exc}")


def _run_scan(args) -> int:
    """--scan: list what a scan file would create, or with --apply create,
    prepare and (with a stage flag) launch each run."""
    try:
        scan = load_scan(args.scan)
        # the campaign is the one the scan file sits in, wherever this is run from
        site = load_site(args.site, start=args.scan.resolve().parent)
        plan = plan_scan(scan, site.root)
    except (ScanError, SiteConfigError) as exc:
        error(str(exc))
        return 1

    stages = [flag for flag in ("run_eq", "run_i", "run", "run_r", "run_sw") if getattr(args, flag)]
    print(f"scan {args.scan}  ->  {site.root / scan.folder}  ({len(plan)} run(s))")
    notes = {"new": "new", "same": "already there: not touched",
             "differs": "exists with a different shotfile.py: "
                        + ("will be rewritten (--force)" if args.force else "left alone (--force rewrites)")}
    for run in plan:
        what = ", ".join(f"{k} = {format_value(v)}" for k, v in run.values.items())
        print(f"  {run.name:<40s} {what:<30s} {notes[run.status]}")

    if not args.apply:
        print("Nothing written. Add --apply to create these folders"
              + (f" and run: {', '.join('--' + s for s in stages)}" if stages else "") + ".")
        return 0

    written = apply_plan(scan, site.root, plan, force=args.force)
    failed = 0
    for run in written:
        _ensure_notebook(run.run_dir)
        try:
            params = _with_job(args, load_shotfile(run.run_dir / "shotfile.py"), site)
            params = _auto_plan(args, params, site, run.run_dir, run.run_dir / "shotfile.py")
            result = prepare_run(params, site, run.run_dir, run_sw=args.run_sw,
                                 legacy_density=args.legacy_density)
            print(f"  prepared {run.name}")
            if _submit(args, result.paths, site, params, dry_run=False):
                failed += 1
        except (ShotfileError, NotImplementedError, FileNotFoundError, OSError) as exc:
            failed += 1
            error(f"{run.name}: {exc}")
    if not written:
        print("  nothing to create")

    if scan.cases:
        try:
            added, cases_notes = update_cases_toml(scan, site.root, plan)
        except ScanError as exc:
            error(str(exc))
            return 1
        if added:
            print(f"  added to {site.root / 'cases.toml'}:")
            print("".join(f"    {line}\n" for line in added.splitlines()), end="")
        for note in cases_notes:
            print(f"  note: {note}")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.show_config:
        return show_config(args.site)

    if args.job is not None and not (args.run or args.run_r):
        error("-job chooses the jobscript for --run or --run_r; add one of them")
        return 1

    if args.scan is not None:
        if args.legacy_density and args.apply:
            print(LEGACY_DENSITY_WARNING)
        if args.shot_file is not None or args.dry_run or args.keep_inputs:
            error("--scan takes no shotfile, no --dry-run and no --keep-inputs: "
                  "without --apply it only lists")
            return 1
        return _run_scan(args)
    if args.force or (args.apply and not args.suggest_tstep):
        error("--apply goes with --scan or --suggest-tstep, --force with --scan")
        return 1
    if args.suggest_tstep and (args.run or args.run_i or args.run_r or args.run_eq
                               or args.run_sw or args.keep_inputs or args.dry_run):
        error("--suggest-tstep launches nothing and goes alone (or with --apply); "
              "launch afterwards")
        return 1

    if args.archive_sw and (args.run or args.run_i or args.run_r or args.run_eq
                            or args.run_sw or args.keep_inputs or args.legacy_density):
        error("--archive_sw prepares and launches nothing; it goes alone (or with --dry-run)")
        return 1

    if args.shot_file is None:
        build_parser().print_help()
        return 0

    if args.keep_inputs and (
        not args.run_r or args.run or args.run_i or args.run_eq or args.run_sw
    ):
        error("--keep-inputs goes with --run_r alone")
        return 1
    if args.keep_inputs and args.legacy_density:
        error("--legacy-density goes with preparing a folder; --keep-inputs prepares nothing "
              "and keeps the folder's rho_prof.dat as it is")
        return 1

    run_dir = Path.cwd()
    if not args.dry_run:
        _ensure_notebook(run_dir)

    try:
        params = load_shotfile(args.shot_file)
    except ShotfileError as exc:
        error(str(exc))
        return 1

    try:
        site = load_site(args.site)
    except SiteConfigError as exc:
        error(str(exc))
        return 1

    try:
        params = _with_job(args, params, site)
    except FileNotFoundError as exc:
        error(str(exc))
        return 1

    if args.suggest_tstep:
        return _suggest_tstep(args, params, site, run_dir)

    if args.archive_sw:
        return _archive_sw(args, params, site, run_dir)

    try:
        params = _auto_plan(args, params, site, run_dir, Path(args.shot_file))
    except (OSError, ShotfileError, FileNotFoundError) as exc:
        error(f"tstep_plan: {exc}")
        return 1

    if args.keep_inputs:
        return _restart_keeping_inputs(args, params, site, run_dir)

    if args.run_r:
        change = restart_density_change(params, run_dir)
        if change is not None:
            error(
                f"this folder's in_main_r has central_density = {change[0]:g}; preparing it "
                f"again would write {change[1]:g} (rho_const / 1e20) and a profile in other "
                "units, changing the density normalisation of the run being restarted. "
                "Nothing was written.\n"
                "  To restart it as it was started:  run_jorek shotfile.py --run_r --keep-inputs\n"
                "  To prepare it again on purpose:   run_jorek shotfile.py   (then --run_r)"
            )
            return 1
        rho_change = restart_rho_prof_change(params, run_dir, legacy_density=args.legacy_density)
        if rho_change is not None:
            have_legacy = not args.legacy_density
            error(
                f"this folder's rho_prof.dat holds {rho_change[0]:g}; preparing it again would "
                f"write {rho_change[1]:g}, switching the run being restarted "
                + ("from the old (--legacy-density) density normalisation to the current one. "
                   if have_legacy else
                   "from the current density normalisation to the old (--legacy-density) one. ")
                + "Nothing was written.\n"
                "  To restart it as it was started:  run_jorek shotfile.py --run_r"
                + (" --legacy-density" if have_legacy else "") + "\n"
                "  or, keeping every input:          run_jorek shotfile.py --run_r --keep-inputs"
            )
            return 1

    if args.legacy_density:
        print(LEGACY_DENSITY_WARNING)
    try:
        result = prepare_run(
            params, site, run_dir,
            dry_run=args.dry_run, run_sw=args.run_sw, legacy_density=args.legacy_density,
        )
    except (ShotfileError, NotImplementedError, FileNotFoundError) as exc:
        error(str(exc))
        return 1

    if args.dry_run:
        print("Dry run -- no files were written. Planned actions:")
        for action in result.actions:
            print(f"  {action}")
    else:
        print(f"with_refluid: {params.with_refluid}")
        print(f"freeboundary: {params.freeboundary}")
        print(f"extend_bnd:   {params.extend_bnd}")
        print(f"eta:          {params.eta}")
        print(f"JOREK shot folder populated at: {run_dir}")

    try:
        return _submit(args, result.paths, site, params, dry_run=args.dry_run)
    except OSError as exc:
        error(f"the previous log could not be kept, so nothing was launched: {exc}")
        return 1
