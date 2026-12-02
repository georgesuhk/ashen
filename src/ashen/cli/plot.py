"""`plot` entry point: figures from data `analyse` already gathered.

Separate command from `analyse` on purpose: gathering is slow/batch (run
once, cached); plotting is fast/iterative (re-run while tuning a figure).
Keeps re-plotting from ever touching the gathering path, and lets this CLI
carry display-only flags (--dpi, --log/--linear, --smooth) without cluttering
`analyse`.

Reads the same `cases.toml` (ashen.cases) and mostly just reads what
`analyse` already cached (ashen.diagnostics.poincare_cache,
ashen.postproc.read_zeroD). Two things are gathered here anyway, cheaply and
on demand, rather than requiring a prior `analyse` pass: `ensure_edge_
toroidal_field`'s Btor profile (delta_b_over_b only) and `_ensure_zero_d`'s
per-step zeroD cache (every true-time x-axis). Both are single-valued/cheap;
a whole diagnostic (Poincare, jorek2_four) is never auto-gathered here unless
asked for with --analyse, which runs analyse's own gather (_analyse_first)
for the steps the requested figures read before drawing them.

Diagnostics not ported from the legacy `data_jorek.py`/`gather_profiles.py`
(macroscopic traces, field-line diffusion, stochastic factor, the
never-implemented max_fieldline_pos): see KNOWN_ISSUES.md #4.
"""

from __future__ import annotations

import argparse
import math
import dataclasses
import json
import posixpath
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, Mapping

import numpy as np

from ashen.cases import Case, CasesError
from ashen.cli._common import (
    CASE_ERRORS,
    CASE_HELP,
    error,
    load_cases_or_exit,
    matching_cases,
    print_case_list,
    resolve_selection,
    run_steps,
    show_config,
)
from ashen.castor_io import load_two_col_data
from ashen.namelist import NamelistError, read_boundary_points
from ashen.comparisons import Comparison, Dataset, load_comparisons
from ashen.config import SiteConfigError, load_site
from ashen.diagnostics.cached_steps import CACHED_STEP_DIAGS, cached_steps
from ashen.diagnostics.connection_length import (
    AxisRecoveryError,
    connection_length_matrix,
    edge_connection,
    line_edge_length,
    theta_connection_lengths,
)
from ashen.diagnostics.four_modes import (
    DELTA_B,
    DELTA_B_OVER_B,
    delta_b_series,
    edge_minor_radius,
    format_growth_rates,
    growth_rate_series,
    max_amplitude_series,
    RADIAL_QUANTITIES,
    radial_amplitude_series,
    rational_surface_series,
)
from ashen.diagnostics.particle_exits import (
    exit_angles,
    exits_from_history,
    loss_map,
    read_particle_diag,
)
from ashen.diagnostics.particle_wetted import Wall, particle_hits, wetted_area
from ashen.diagnostics.wetted_cache import (
    CACHE_FILE as WETTED_CACHE_FILE,
    WettedInputs,
    cache_key as wetted_cache_key,
    read_cache as read_wetted_cache,
    write_cache as write_wetted_cache,
)
from ashen.diagnostics.particles import ParticleFileError, find_snapshots, named_step
from ashen.diagnostics.poincare_cache import read_step, select_lines
from ashen.diagnostics.profiles import (
    ensure_edge_toroidal_field,
    expand_compound_vars,
    read_profile_series,
)
from ashen.diagnostics.qprofile import (
    track_branches,
    find_rational_surfaces,
    rational_surface_matches,
    read_qprofile,
    run_qprofile_step,
)
from ashen.diagnostics.theta_histogram import (
    pooled_crossing_angles,
    theta_histogram,
    wetted_fraction,
)
from ashen.jorek2 import Jorek2Error, Jorek2Run, enable_tool_output, run_zero_d
from ashen.logfile import LogfileError, extract_from_file, r_axis
from ashen.paths import RunPaths, read_float
from ashen.plotting.colors import DISCRETE_PALETTE
from ashen.diagnostics.re_density import has_re_fluid, read_re_density
from ashen.diagnostics.re_flux import read_surface_profile, theta_psi_field
from ashen.padding import restart_steps as _restart_steps
from ashen.plotting.connection_length import (
    _row_edges,
    plot_connection_length_map,
    plot_edge_connection_map,
    plot_lc_nre,
    plot_theta_connection_length_map,
)
from ashen.plotting.four_modes import plot_mode_amplitudes, plot_mode_radial
from ashen.plotting.particle_exits import (
    animate_exit_histograms,
    exit_caption,
    plot_exit_histograms,
    plot_exit_histograms_compare,
)
from ashen.plotting.particle_loss import plot_loss_map
from ashen.plotting.particle_wetted import plot_wetted_area, wetted_caption
from ashen.plotting.particles import (
    PoincareOverlay,
    animate_rz_panels,
    boundary_view,
    particle_caption,
    particle_panels,
    plot_rz_panels,
)
from ashen.plotting.poincare import plot_poincare_step
from ashen.plotting.profiles import (
    RationalBand,
    animate_profile_comparison,
    plot_profile_comparison,
)
from ashen.plotting.scan_map import ScanPoint, plot_scan_map, plot_scan_map_datasets
from ashen.plotting.theta_histogram import plot_theta_histogram_grid
from ashen.plotting.wetted_fraction import plot_wetted_fraction_datasets, plot_wetted_fraction_vs_x
from ashen.postproc import read_zeroD, zero_d_is_usable
from ashen.quantities import (
    DELTA_B_NEEDS,
    ZEROD_PREFIX,
    QuantityContext,
    _peak_of_variable,
    _value_at_step,
    describe_quantities,
    is_known_quantity,
    quantity,
    toroidal_f0,
)
from ashen.particle_programs import DIAG_FILES, SETTINGS_FILE, find_diag_file
from ashen.ptracing import LOG_FILE, other_traces, ptrace_dir, ptrace_label, traced_start

DIAG_CHOICES = (
    "poincare", "connection_length", "lc_theta", "lc_nre", "edge_connection", "edge_theta",
    "four", "profiles", "theta_hist", "wetted_fraction",
    "scan_map", "particles", "particle_exits", "particle_wetted", "particle_loss",
    "re_current",
)

#: Diags with a registered --compare renderer -- asking for one without (e.g.
#: --compare X --diag profiles) is reported, not silently a no-op.
COMPARABLE_DIAGS = ("theta_hist", "wetted_fraction", "four", "scan_map", "particle_exits")

#: Diags that only make sense across several cases (there is no single-case
#: "vs. scan parameter" plot) -- valid under --compare, reported and skipped
#: under the plain per-case loop rather than attempting something meaningless.
#: wetted_fraction has a single-case renderer instead (its evolution across
#: the case's own steps), so it is not listed here. scan_map is the first
#: real entry: its x, y and colour/size are each one number per RUN, so a
#: single case is a single point and there is no figure to draw.
COMPARISON_ONLY_DIAGS = ("scan_map",)

#: The `analyse --diag` whose caches each figure reads, for --analyse. Keys
#: are plot diags and scan-map Quantity.steps_diag values alike (both name
#: the [cases.NAME.<diag>] steps a figure reads). The particle figures read
#: a ptrace's output, which analyse does not make, so they are absent;
#: zeroD and the q-profile are topped up on demand anyway (_ensure_*).
ANALYSE_FOR_DIAG = {
    "poincare": "poincare",
    "connection_length": "poincare",
    "lc_theta": "poincare",
    "lc_nre": "poincare",
    "edge_connection": "poincare",
    "edge_theta": "poincare",
    "theta_hist": "poincare",
    "wetted_fraction": "poincare",
    "four": "four",
    "profiles": "profiles",
    "re_current": "re_current",
}

#: The steps key each --compare figure reads, where it is not the diag's
#: own name: the wetted-fraction comparison pools theta_hist's steps
#: (_wetted_fraction_xy).
COMPARE_STEPS_KEY = {"wetted_fraction": "theta_hist"}


def _positive_int(text: str) -> int:
    """argparse type: a whole number >= 1, as cases.toml's bin counts are."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a whole number >= 1, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number >= 1, got {text!r}")
    return value


def _step_int(text: str) -> int:
    """argparse type: a restart step, a whole number >= 0."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"must be a step >= 0, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be a step >= 0, got {text!r}")
    return value


def _colormap_name(text: str) -> str:
    """argparse type: a matplotlib colour map name, as cases.toml's are."""
    from matplotlib import colormaps

    if text not in colormaps:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a matplotlib colour map (e.g. viridis, inferno, turbo, magma_r)")
    return text


def _color_name(text: str) -> str:
    """argparse type: a matplotlib colour, as cases.toml's are."""
    from matplotlib.colors import is_color_like

    if not is_color_like(text):
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a matplotlib colour (e.g. black, \"#202020\", 0.8)")
    return text


def _color_list(text: str) -> list[str]:
    """argparse type: comma-separated matplotlib colours ('red, green, #1f77b4')."""
    from matplotlib.colors import is_color_like

    colors = [part.strip() for part in text.split(",") if part.strip()]
    bad = [c for c in colors if not is_color_like(c)]
    if not colors or bad:
        raise argparse.ArgumentTypeError(
            f"{', '.join(map(repr, bad)) or repr(text)}: not matplotlib colour(s); give "
            "them comma-separated, e.g. 'red, green' or 'tab:blue, #ff8800'")
    return colors


def _dpi_kwargs(dpi: int | None) -> dict:
    """{"dpi": dpi} if the CLI overrode it, else {} so the plotting
    function's own default applies -- reused by every per-diag renderer."""
    return {} if dpi is None else {"dpi": dpi}


def _jorek2_run(case: Case, paths: RunPaths) -> Jorek2Run:
    """The four-field Jorek2Run literal three call sites had each spelled
    out. One spelling means a case whose `namelist` is not the default
    in_main cannot be honoured at two sites and forgotten at a third."""
    return Jorek2Run(
        run_dir=paths.run_dir, exe_dir=paths.run_dir,
        namelist=paths.run_dir / case.namelist, pad_width=paths.pad_width,
    )


#: four_vars entries that are derived from "Psi" at plot time rather than
#: read directly from the jorek2_four cache -- see _plot_four_modes.
PSI_DERIVED = {DELTA_B, DELTA_B_OVER_B}


def _mode_colors(
    modes: list[list[int]], overrides: dict[str, str] | None = None
) -> dict[tuple[int, int], str]:
    """{(n, m): color} for case.modes, sorted by (n, m) so the same mode
    gets the same colour on every figure that draws it -- poincare_highlight,
    mark_rational and `four`'s mode-amplitude lines all colour from this.

    overrides (case.mode_colors, "m,n" -> colour) replaces the
    auto-assigned colour for the modes it names; every other mode keeps its
    DISCRETE_PALETTE slot. cases.load_cases already validated every key
    names a mode actually in `modes` and is a parseable "m,n" pair.
    """
    ordered = sorted((n, m) for m, n in modes)
    colors = {
        (n, m): DISCRETE_PALETTE[i % len(DISCRETE_PALETTE)] for i, (n, m) in enumerate(ordered)
    }
    for key, color in (overrides or {}).items():
        m, n = (int(part) for part in key.split(","))
        colors[(n, m)] = color
    return colors


#: What ``--step all`` resolves to: each diag's own cached steps, per case.
ALL_STEPS = "all"


def _step_value(text: str) -> int | str:
    """``--step``'s argument: a restart step, or ``all``."""
    if text.strip().lower() == ALL_STEPS:
        return ALL_STEPS
    try:
        return int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a step number or 'all', got {text!r}"
        ) from None


def _resolve_step_flag(values: list[int | str] | None) -> list[int] | str | None:
    """``--step`` as given: None (not given), ALL_STEPS, or step numbers.
    Raises ValueError for ``all`` mixed with numbers."""
    if not values:
        return None
    if ALL_STEPS in values:
        if len(set(values)) > 1:
            raise ValueError("--step all takes no step numbers beside it")
        return ALL_STEPS
    return values


def _diag_steps(
    steps: list[int] | str | None, case: Case, paths: RunPaths, diag: str,
) -> list[int]:
    """The steps one diag draws for one case: ``--step``'s numbers, every
    step it has cached for ``--step all``, else the case's
    ``[cases.NAME.<diag>]`` steps or its plain steps."""
    if steps == ALL_STEPS:
        found = cached_steps(diag, case, paths)
        print(f"  {diag}: --step all, "
              + (f"{len(found)} cached step(s) ({found[0]} to {found[-1]})" if found
                 else "no cached steps, skipped"))
        return found
    return steps or case.steps_for(diag)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plot",
        description="Draw figures from data gathered by `analyse` for cases in cases.toml.",
    )
    parser.add_argument(
        "--cases", type=Path, default=Path("cases.toml"),
        help="path to cases.toml (default: ./cases.toml)",
    )
    parser.add_argument(
        "--case", action="extend", nargs="+", dest="selected", metavar="CASE",
        help=f"case(s) to plot: {CASE_HELP} (default: every case in the file)",
    )
    parser.add_argument("--list", action="store_true", help="list defined cases and exit")
    parser.add_argument(
        "--diag", action="append", dest="diags", choices=DIAG_CHOICES,
        help="which figure(s) to draw (repeatable; default: all)",
    )
    parser.add_argument(
        "--step", type=_step_value, action="append", dest="steps", metavar="STEP|all",
        help="restart step to plot (repeatable; applies to every diag drawn "
        "this run, overriding any [cases.NAME.<diag>] steps override; "
        "default: each diag's own steps, or the case's steps). "
        "'--step all': every step each diag already has cached, per case",
    )
    parser.add_argument("--dpi", type=int, default=None, help="override figure DPI")
    parser.add_argument(
        "--point-size", type=float, default=None,
        help="override the poincare marker area (matplotlib scatter s, in "
        "points^2; default: the case's poincare_point_size)",
    )
    parser.add_argument(
        "--n-workers", type=int, default=None,
        help="steps gathered concurrently (zeroD/q-profile top-ups, "
        "--analyse) and poincare steps rendered concurrently (default: "
        "site.toml's [diagnostics] n_workers; unset, gathers derive it from "
        "the core count as analyse does, and rendering is serial)",
    )
    parser.add_argument(
        "--analyse", action="store_true",
        help="first gather what the figures read, as `analyse` would (four, "
        "poincare, profiles, re_current), for the steps they draw; cached "
        "steps are kept unless --force",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="with --analyse: regather the steps even where a cache exists",
    )
    parser.add_argument(
        "--linear", action="store_true",
        help="connection_length, lc_theta, lc_nre, edge_connection, edge_theta: linear colour "
        "scale instead of the default log",
    )
    parser.add_argument(
        "--smooth", action="store_true",
        help="connection_length, lc_nre: smooth over time, ignoring confined (inf) cells",
    )
    parser.add_argument(
        "--psi-range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
        help="connection_length, lc_theta, lc_nre, edge_connection, edge_theta: restrict the "
        "plotted psi_n axis to [MIN, MAX] "
        "(applied on top of the case's lc_psi_n_in, or psi_n_in if unset)",
    )
    parser.add_argument(
        "--no-nre-contours", action="store_true",
        help="lc_theta, edge_theta: leave out the n_RE contours drawn over the map in a run "
        "with the RE fluid",
    )
    parser.add_argument(
        "--four-linear", action="store_true",
        help="four: linear amplitude scale instead of the default log on the "
        "time-series figures; also keeps the radial eigenfunction figures "
        "linear even under --four-radial-log / four_radial_log",
    )
    parser.add_argument(
        "--four-radial-log", action="store_true",
        help="four: log y-axis on the radial eigenfunction figures "
        "(four_quantities = [\"radial\"]), which are linear by default; "
        "turns this on for every case plotted, regardless of the case's own "
        "four_radial_log",
    )
    parser.add_argument(
        "--four-radial-quantity", choices=RADIAL_QUANTITIES, default=None,
        help="four: what the radial eigenfunction figures draw -- abs (|amp|), "
        "real (signed, phase-aligned to the |amp| peak per step) or phase "
        "(radians, relative to the peak); overrides each case's "
        "four_radial_quantity (default abs). real and phase are always linear",
    )
    parser.add_argument(
        "--ptrace-wetted-counts", "--ptrace_wetted_counts", "--wetted-counts",
        action="store_true", dest="wetted_counts",
        help="particle_wetted: draw how many particles hit each cell and bin, not "
        "fractions, as particle_wetted_counts.png (as each case's ptrace_wetted_counts)",
    )
    parser.add_argument(
        "--ptrace-wetted-cmap", "--ptrace_wetted_cmap", type=_colormap_name, default=None,
        dest="ptrace_wetted_cmap", metavar="CMAP",
        help="particle_wetted: the map's matplotlib colour map (overrides each "
        "case's ptrace_wetted_cmap, default viridis)",
    )
    parser.add_argument(
        "--ptrace-wetted-profiles", "--ptrace_wetted_profiles",
        action=argparse.BooleanOptionalAction, default=None, dest="ptrace_wetted_profiles",
        help="particle_wetted: draw the toroidal and poloidal profiles beside the "
        "map, or with --no-ptrace-wetted-profiles the map alone (overrides each "
        "case's ptrace_wetted_profiles, default on)",
    )
    parser.add_argument(
        "--ptrace-wetted-empty-color", "--ptrace_wetted_empty_color", type=_color_name,
        default=None, dest="ptrace_wetted_empty_color", metavar="COLOR",
        help="particle_wetted: the colour of map cells no particle hit (overrides "
        "each case's ptrace_wetted_empty_color, default white)",
    )
    parser.add_argument(
        "--peak-fraction", "--peak_fraction", type=float,
        default=None, dest="peak_fraction", metavar="X",
        help="particle_wetted: peak_density and peaking as the mean hit density over the "
        "densest X of the wall's area (0.05: the densest 5 %%; 0: the densest cell); "
        "overrides each case's peak_fraction, also on scan maps",
    )
    parser.add_argument(
        "--ptrace-wetted-cmap-range", "--ptrace_wetted_cmap_range", type=float, nargs=2,
        default=None, dest="ptrace_wetted_cmap_range", metavar=("LO", "HI"),
        help="particle_wetted: use only this part of the colour map, fractions "
        "0 <= LO < HI <= 1, stretched over the colourbar (0 0.9 of hot ends in "
        "light yellow); overrides each case's ptrace_wetted_cmap_range",
    )
    parser.add_argument(
        "--ptrace-wetted-end-step", "--ptrace_wetted_end_step", "--wetted-end-step",
        type=_step_int, default=None, dest="ptrace_wetted_end_step", metavar="STEP",
        help="particle_wetted: count wall hits only up to this restart step's "
        "time (overrides each case's ptrace_wetted_end_step); also for scan "
        "maps. Written beside the whole-trace figure, as particle_wetted_end<STEP>.png",
    )
    parser.add_argument(
        "--ptrace-exit-psi-n", "--ptrace_exit_psi_n", "--exit-psi-n",
        type=float, default=None, dest="exit_psi_n",
        help="particle_exits: the psi_n past which a particle has left the "
        "plasma (overrides each case's ptrace_exit_psi_n, default 1)",
    )
    parser.add_argument(
        "--ptrace-exit-bins", "--ptrace_exit_bins", type=_positive_int, default=None,
        dest="ptrace_exit_bins", metavar="N",
        help="particle_exits: bins over each of theta and phi (overrides each "
        "case's ptrace_exit_bins, default 72); also for --compare",
    )
    parser.add_argument(
        "--theta_target_psi", type=float, default=None,
        help="theta_hist: override case/comparison theta_target_psi",
    )
    parser.add_argument(
        "--theta_bins", type=int, default=None,
        help="theta_hist: override case/comparison theta_bins",
    )
    parser.add_argument(
        "--theta_psi_n_range", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
        help="theta_hist: override case/comparison theta_psi_n_range",
    )
    parser.add_argument(
        "--n-cols", type=int, default=None,
        help="theta_hist: panels per row (default: 4 for per-case "
        "mode, or the comparison's own n_cols for --compare)",
    )
    parser.add_argument(
        "--theta_wetted_threshold", type=float, default=None,
        help="wetted_fraction: bin-count threshold a theta_hist bin must "
        "exceed to count as 'wetted', overriding every case/comparison's "
        "theta_wetted_threshold (default per case: theta_wetted_threshold, "
        "or 1/theta_bins if that's unset -- the value a uniform distribution "
        "would put in every bin)",
    )
    parser.add_argument(
        "--mark_rational", action="store_true",
        help="profiles: mark case.modes' q=m/n rational surfaces as vertical "
        "lines (needs coords_var = 'Psi_N'); auto-gathers the qprofile cache "
        "for any step missing one, in parallel under --n-workers; turns this "
        "on for every case plotted, regardless of the case's own "
        "mark_rational setting",
    )
    parser.add_argument(
        "--profile-cmap", type=str, default=None,
        help="profiles: matplotlib colormap for the time/step colourbar "
        "(default: the case's profile_cmap, or 'turbo' if unset)",
    )
    parser.add_argument(
        "--animate", action="store_true",
        help="profiles, particles, particle_exits: also write an animated GIF "
        "of the time evolution alongside the static PNG, one frame per restart "
        "step (profiles), particle snapshot (particles), or 40 times over the "
        "trace as the exit histograms fill in (particle_exits) -- skipped, with "
        "a message, when there is nothing to animate; turns this on for every "
        "case plotted, regardless of the case's own animate setting",
    )
    parser.add_argument(
        "--delta-b-quantity", choices=("max", "mode", "deconfinement"), default="max",
        help="four (compare): which delta-B scalar to plot per case -- 'max' "
        "(domain-wide peak over every mode and step), 'mode' (peak of one "
        "(m, n) mode's own series, needs --delta-b-mode), or 'deconfinement' "
        "(value at the case's own four_deconfinement_step; a case without "
        "one set is skipped)",
    )
    parser.add_argument(
        "--delta-b-mode", type=str, default=None, metavar="M,N",
        help="four (compare): the (m, n) mode --delta-b-quantity=mode reads, "
        "e.g. '3,2' for m=3, n=2 (same convention as cases.toml's modes)",
    )
    parser.add_argument(
        "--delta-b-over-b", action="store_true",
        help="four (compare): plot delta_b_over_b (dimensionless) instead of "
        "delta_b (Tesla); needs the same step-0 Btor profile as the "
        "per-case delta_b_over_b figure",
    )
    parser.add_argument(
        "--compare", action="append", dest="comparisons", metavar="NAME|PATTERN",
        help="draw a [comparisons.NAME] figure instead of per-case figures "
        "(repeatable; only diags with a comparison renderer are valid here). "
        "Not the name of a comparison: the cases it selects, as --case would "
        "('qa2.1_g2.8/eta*0.1', quoted), compared as one; several, comma-separated "
        "('qa2.1_g2.8/eta1e-3, qa2.1_g2.8/eta1e-4'), are one comparison of them all",
    )
    parser.add_argument(
        "--color", "--colors", type=_color_list, default=None, dest="compare_colors",
        metavar="'C1, C2, ...'",
        help="particle_exits under --compare: one matplotlib colour per case, "
        "comma-separated, in the comparison's case order ('red, green')",
    )
    parser.add_argument(
        "--list-comparisons", action="store_true",
        help="list defined comparisons and exit",
    )
    parser.add_argument(
        "--dataset", action="append", dest="datasets_selected",
        help="wetted_fraction / four / scan_map: which dataset(s) to draw "
        "from a datasets-style comparison (repeatable; default: every dataset)",
    )
    parser.add_argument(
        "--x-quantity", type=str, default=None, metavar="NAME",
        help="scan_map: per-run scalar on the x axis, overriding the "
        "comparison's x_quantity (--list-quantities for the names)",
    )
    parser.add_argument(
        "--y-quantity", type=str, default=None, metavar="NAME",
        help="scan_map: per-run scalar on the y axis, overriding the "
        "comparison's y_quantity",
    )
    parser.add_argument(
        "--c-quantity", type=str, default=None, metavar="NAME",
        help="scan_map: the third per-run scalar, encoded as point colour "
        "or ring size (see --map-encoding), overriding the comparison's "
        "c_quantity; omit everywhere for a plain 2D scatter of runs",
    )
    parser.add_argument(
        "--map-encoding", choices=("color", "size"), default=None,
        help="scan_map: how --c-quantity is encoded -- 'color' (colourbar; "
        "datasets told apart by marker shape) or 'size' (ring radius; "
        "datasets told apart by colour); overrides the comparison's "
        "map_encoding (default: color)",
    )
    parser.add_argument(
        "--si", action="store_true",
        help="scan_map: quantities with a JOREK-units value in SI instead -- eta in "
        "ohm m, from the sqrt(mu0/rho0) each run's log printed; also a "
        "comparison's `si = true`",
    )
    parser.add_argument(
        "--map-log-x", choices=("auto", "on", "off"), default="auto",
        help="scan_map: x-axis scale -- 'auto' uses the chosen quantity's "
        "own default (log for eta and delta-B, linear for q95/li/edge_q), "
        "overriding the comparison's log_x",
    )
    parser.add_argument(
        "--map-log-y", choices=("auto", "on", "off"), default="auto",
        help="scan_map: y-axis scale; see --map-log-x",
    )
    parser.add_argument(
        "--map-log-c", choices=("auto", "on", "off"), default="auto",
        help="scan_map: scale of the colour/size-encoded quantity itself; "
        "see --map-log-x",
    )
    parser.add_argument(
        "--edge-q-psi-n", type=float, default=None, metavar="PSI_N",
        help="scan_map: psi_n the 'edge_q' quantity interpolates the "
        "q-profile at, overriding the comparison's edge_q_psi_n "
        "(default: 1.0, the separatrix)",
    )
    parser.add_argument(
        "--equilibrium-step", type=int, default=None, metavar="STEP",
        help="scan_map: restart step every equilibrium-type quantity "
        "(edge_q, q95, q99, li) is read at, overriding the comparison's "
        "equilibrium_step (default: each case's own first plotted step)",
    )
    parser.add_argument(
        "--annotate-points", action="store_true",
        help="scan_map: label each point with its case's x_tick_label "
        "(or name); turns this on regardless of the comparison's own "
        "map_annotate -- off by default, since a twenty-run scan "
        "annotates into illegibility",
    )
    parser.add_argument(
        "--list-quantities", action="store_true",
        help="list the per-run scalars --x-quantity/--y-quantity/"
        "--c-quantity accept, and exit",
    )
    parser.add_argument(
        "--tool-output", action="store_true",
        help="echo each jorek2_* tool's stdout and stderr to stderr as it "
        "runs (default: discarded unless the tool fails)",
    )
    parser.add_argument("--site", type=Path, default=None, help="explicit site.toml")
    parser.add_argument(
        "--show-config", action="store_true",
        help="print where site.toml was found and what each key resolved to",
    )
    return parser


def _render_poincare_step(
    step: int, records, highlight: dict[float, str] | None, *, paths: RunPaths, kwargs: dict
) -> Path:
    """Module-level so it can be pickled for :class:`ProcessPoolExecutor`."""
    out = paths.figures_dir / f"{step}_poincare.png"
    step_kwargs = dict(kwargs)
    if highlight:
        step_kwargs["highlight"] = highlight
    plot_poincare_step(records, out, title=f"t={step}", **step_kwargs)
    return out


def _rational_highlight_for_step(
    case: Case, paths: RunPaths, step: int, records
) -> dict[float, str] | None:
    """{psi_n: color} for traced field lines nearest case's rational
    surfaces at this step. None if highlighting off or no qprofile cache yet.

    DO NOT rescale by real_psi_edge here. Both sides are already JOREK-grid
    psi_n: LineKey.psi_n is what's handed to fluxsurface (exec_commands.f90:
    3063-3068, psi_axis+psi_n*(psi_bnd-psi_axis)); the q-profile's first
    column is get_psi_n(...), its exact inverse. real_psi_edge (plasma-
    fraction -> JOREK-grid, boundary.py::extend_psi) was already applied
    once in cli/analyse.py when tracing case.psi_n_in; applying it again
    here double-normalises and shifts every match -- same trap as
    KNOWN_ISSUES.md #7's connection-length threshold bug.
    """
    if not case.poincare_highlight:
        return None
    q_path = paths.qprofile(step)
    if not q_path.is_file():
        print(f"  step {step}: no qprofile cache, skipping rational-surface highlight "
              "(run analyse --diag poincare with poincare_highlight, or --diag four)")
        return None

    traced_psi_n = sorted({key.psi_n for key in records})
    if not traced_psi_n:
        return None

    psi_n_q, q = read_qprofile(q_path)
    colors = _mode_colors(case.modes, case.mode_colors)
    modes = [(n, m, colors[(n, m)]) for m, n in case.modes]
    return rational_surface_matches(psi_n_q, q, modes, traced_psi_n)


def _plot_poincare(
    case: Case, paths: RunPaths, steps: list[int], *, dpi: int | None,
    n_workers: int = 1, point_size: float | None = None,
) -> None:
    kwargs = _dpi_kwargs(dpi)
    # CLI flag beats the case field, same precedence --dpi already has.
    kwargs["s"] = case.poincare_point_size if point_size is None else point_size

    to_render: list[tuple[int, dict, dict[float, str] | None]] = []
    for step in steps:
        records = read_step(paths, step)
        if not records:
            print(f"  step {step}: no Poincare cache, skipped")
            continue
        highlight = _rational_highlight_for_step(case, paths, step, records)
        to_render.append((step, records, highlight))

    if not to_render:
        return

    if n_workers <= 1 or len(to_render) <= 1:
        for step, records, highlight in to_render:
            out = _render_poincare_step(step, records, highlight, paths=paths, kwargs=kwargs)
            print(f"  step {step}: {out}")
        return

    one = partial(_render_poincare_step, paths=paths, kwargs=kwargs)
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(one, step, records, highlight): step
            for step, records, highlight in to_render
        }
        outputs: dict[int, Path] = {}
        for future in as_completed(futures):
            outputs[futures[future]] = future.result()
    for step, _, _ in to_render:
        print(f"  step {step}: {outputs[step]}")


def _lc_psi_n_in(case: Case, psi_range: tuple[float, float] | None) -> list[float] | None:
    """The psi_n_in a connection-length figure plots: lc_psi_n_in (else
    psi_n_in), bounds-filtered by --psi-range. None (reported) if empty."""
    psi_n_in = case.lc_psi_n_in if case.lc_psi_n_in is not None else case.psi_n_in
    if psi_range is not None:
        lo, hi = psi_range
        psi_n_in = [p for p in psi_n_in if lo <= p <= hi]
        if not psi_n_in:
            print(f"  error: no psi_n_in within range {psi_range}")
            return None
    return psi_n_in


def _lc_theta_nre(paths: RunPaths, step: int, records, axis, real_psi_edge: float):
    """``((theta, psi_n, n_RE), phi)`` on the nodes of this step's restart,
    at the toroidal angle the lines started from (the Poincare section),
    or ``(None, 0.0)`` -- said why -- if there is no usable restart."""
    phis = {k.phi for k in records if not np.isnan(k.phi)}
    if len(phis) != 1:
        print(f"  step {step}: no n_RE contours, the lines do not share one start angle")
        return None, 0.0
    phi = phis.pop()
    restart = paths.restart(step)
    if not restart.is_file():
        print(f"  step {step}: no n_RE contours, no restart {restart.name}")
        return None, 0.0
    try:
        d = read_re_density(restart)
        return theta_psi_field(d, axis, phi, real_psi_edge=real_psi_edge), phi
    except (OSError, ValueError) as exc:
        print(f"  step {step}: no n_RE contours -- {exc}")
        return None, 0.0


def _restart_true_time(path: Path) -> float:
    """t_now in seconds from a restart, nan if it does not say."""
    import h5py

    with h5py.File(path, "r") as f:
        if "t_now" in f and "sqrt_mu0_rho0" in f:
            return float(f["t_now"][0]) * float(f["sqrt_mu0_rho0"][0])
    return float("nan")


def _true_times(case: Case, paths: RunPaths, steps: list[int], *, n_workers: int = 1):
    """Each step's time in seconds: from the zeroD cache, else from the
    restarts' own t_now (the same time). None unless every step has one."""
    times = _read_true_times(case, paths, steps, n_workers=n_workers)
    if times is not None:
        return times
    try:
        times = [_restart_true_time(paths.restart(s)) for s in steps]
    except OSError:
        return None
    return times if np.isfinite(times).all() else None


def _streaming_transit(paths: RunPaths, lengths: np.ndarray) -> str | None:
    """A title line: how long runaways streaming at Vlight_adv take over
    the median of ``lengths`` (finite ones). None if there are none or the
    run's streaming parameters cannot be read."""
    from ashen.diagnostics.re_balance import streaming_parameters

    finite = lengths[np.isfinite(lengths)]
    if not finite.size or not has_re_fluid(paths.in_main):
        return None
    try:
        p = streaming_parameters(paths.log, paths.in_main)
    except ValueError:
        return None
    speed = abs(p.re_adv_fact * p.vpar_re_sign) * 299792458.0 * math.sqrt(1 - 1 / p.gamma_rel**2)
    if speed <= 0:
        return None
    L = float(np.median(finite))
    return (f"streaming at {speed:.2g} m/s: median length {L:.3g} m "
            f"in {L / speed * 1e6:.3g} µs")


def _edge_targets(case: Case, paths: RunPaths, psi_range):
    """(psi_n_in, the scaled targets, R0), or None (reported)."""
    real_psi_edge = read_float(paths.real_psi_edge)
    try:
        R0 = r_axis(paths.log)
    except LogfileError as exc:
        print(f"  error: {exc}")
        return None
    psi_n_in = _lc_psi_n_in(case, psi_range)
    if psi_n_in is None:
        return None
    return psi_n_in, [p * real_psi_edge for p in psi_n_in], R0, real_psi_edge


def _plot_edge_connection(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    log: bool,
    dpi: int | None,
    psi_range: tuple[float, float] | None = None,
    n_workers: int = 1,
) -> None:
    """The LCedge figure: per surface and time, the share of field lines
    that reach the edge of the grid and the length along them to it -- the
    paths by which streaming could carry runaways out of the domain."""
    from ashen.diagnostics.poincare_cache import read_cache_summary

    resolved = _edge_targets(case, paths, psi_range)
    if resolved is None:
        return
    psi_n_in, targets, R0, _ = resolved
    summaries, kept = {}, []
    for step in sorted(steps):
        found = read_cache_summary(paths.poincare_cache(step))
        if not found:
            print(f"  edge_connection: step {step} skipped, no Poincare cache in the new format "
                  "(a legacy .npz cache does not record whether a line left the grid)")
            continue
        summaries[step] = found
        kept.append(step)
    if not kept:
        return
    times = _true_times(case, paths, kept, n_workers=n_workers)
    if times is None:
        print("  edge_connection: skipped, no zeroD cache or restart time for every step")
        return
    edge = edge_connection(summaries, kept, targets, R0=R0)
    out = plot_edge_connection_map(
        edge.fraction, edge.length, np.asarray(times), psi_n_in,
        paths.figures_dir / f"LCedge_{kept[0]}_{kept[-1]}.png",
        max_turns=edge.max_turns, transit=_streaming_transit(paths, edge.length[-1]),
        log=log, **_dpi_kwargs(dpi),
    )
    print(f"  {out}")


def _plot_edge_theta(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    log: bool,
    dpi: int | None,
    psi_range: tuple[float, float] | None = None,
    n_workers: int = 1,
    nre_contours: bool = True,
) -> None:
    """One LCedgetheta figure per step: each field line's length to the
    edge of the grid against the psi_n and poloidal angle it started at,
    with n_RE contoured over it in a run with the RE fluid."""
    resolved = _edge_targets(case, paths, psi_range)
    if resolved is None:
        return
    psi_n_in, targets, R0, real_psi_edge = resolved
    times = _true_times(case, paths, steps, n_workers=n_workers)
    with_nre = nre_contours and has_re_fluid(paths.in_main)
    for i, step in enumerate(steps):
        if not paths.poincare_cache(step).is_file():
            print(f"  edge_theta: step {step} skipped, no Poincare cache in the new format")
            continue
        records = read_step(paths, step)
        try:
            data = theta_connection_lengths(
                records, targets, real_psi_edge=real_psi_edge, R0=R0,
                length=lambda r: line_edge_length(r, R0),
            )
        except AxisRecoveryError as exc:
            print(f"  step {step}: skipped, cannot place start points in theta -- {exc}")
            continue
        nre, phi = (_lc_theta_nre(paths, step, records, data.axis, real_psi_edge)
                    if with_nre else (None, 0.0))
        turns = max(r.n_turns for r in records.values())
        finite = np.concatenate([L for L in data.length if L.size] or [np.empty(0)])
        note = f"length along each line to the grid edge; black: not within {turns} turns"
        transit = _streaming_transit(paths, finite)
        if transit:
            note += "\n" + transit
        out = plot_theta_connection_length_map(
            data, psi_n_in, step, paths.figures_dir,
            true_time=None if times is None else times[i],
            nre=nre, nre_phi=phi, log=log, prefix="LCedgetheta",
            label="Length to the grid edge [m]", note=note, **_dpi_kwargs(dpi),
        )
        print(f"  {out}" if out else f"  step {step}: no cached line of the requested psi_n_in")


def _plot_lc_nre(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    log: bool,
    smooth: bool,
    dpi: int | None,
    psi_range: tuple[float, float] | None = None,
    n_workers: int = 1,
    n_bins: int = 40,
) -> None:
    """The LCnRE figure: the LCTT map over the change in the surface-averaged
    n = 0 n_RE, sharing time and psi_n axes.

    The LC panel uses ``steps`` (Poincare caches). The n_RE panel reads
    every restart from the first of them to the last -- n_RE needs no
    gathering, so it gets the full time resolution the restarts allow --
    and is relative to the first of those restarts.
    """
    if not has_re_fluid(paths.in_main):
        print(f"  lc_nre: skipped, {paths.in_main.name} sets no RE-fluid field")
        return
    real_psi_edge = read_float(paths.real_psi_edge)
    try:
        R0 = r_axis(paths.log)
    except LogfileError as exc:
        print(f"  error: {exc}")
        return
    psi_n_in = _lc_psi_n_in(case, psi_range)
    if psi_n_in is None:
        return
    steps = sorted(steps)
    psi_n_targets = [p * real_psi_edge for p in psi_n_in]
    records_by_step = {step: read_step(paths, step) for step in steps}
    matrix = connection_length_matrix(
        records_by_step, steps, psi_n_targets, real_psi_edge=real_psi_edge, R0=R0
    )

    nre_steps = [s for s in _restart_steps(paths.run_dir) if steps[0] <= s <= steps[-1]]
    if not nre_steps:
        print(f"  lc_nre: skipped, no restart between steps {steps[0]} and {steps[-1]}")
        return
    psi_sorted = np.sort(np.asarray(psi_n_in, dtype=float))
    top = _row_edges(psi_sorted)[-1]
    edges = np.linspace(0.0, top, n_bins + 1)
    files = [paths.restart(s) for s in nre_steps]
    print(f"  lc_nre: n_RE from {len(files)} restart(s), steps {nre_steps[0]} to {nre_steps[-1]}")
    try:
        if n_workers > 1 and len(files) > 1:
            with ProcessPoolExecutor(max_workers=n_workers) as executor:
                profiles = list(executor.map(
                    read_surface_profile, files,
                    [edges] * len(files), [real_psi_edge] * len(files),
                ))
        else:
            profiles = [read_surface_profile(f, edges, real_psi_edge) for f in files]
    except ValueError as exc:
        print(f"  lc_nre: skipped -- {exc}")
        return
    nre_times = np.array([p.time for p in profiles])
    if not np.isfinite(nre_times).all():
        print("  lc_nre: skipped, a restart does not record its time (t_now)")
        return

    lc_times = _true_times(case, paths, steps, n_workers=n_workers)
    if lc_times is None:
        print("  lc_nre: skipped, no zeroD cache or restart time for every LC step")
        return

    values = np.array([p.values for p in profiles])
    ref = values[0]
    peak = np.nanmax(ref) if np.isfinite(ref).any() else np.nan
    if not peak > 0:
        print("  lc_nre: skipped, the reference restart has no positive n_RE in range")
        return
    change = (values - ref) / peak

    order = np.argsort(psi_n_in)
    front = np.full(len(steps), np.nan)
    for row in range(len(steps)):
        open_ = np.isfinite(matrix[row][order])
        if open_.any():
            front[row] = np.asarray(psi_n_in, dtype=float)[order][np.argmax(open_)]

    out = plot_lc_nre(
        matrix, np.asarray(lc_times), psi_n_in, nre_times, edges, change,
        paths.figures_dir / f"LCnRE_{steps[0]}_{steps[-1]}.png",
        front=front, ref_time=float(nre_times[0]), log=log, smooth=smooth,
        **_dpi_kwargs(dpi),
    )
    print(f"  {out}")


def _plot_lc_theta(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    log: bool,
    dpi: int | None,
    psi_range: tuple[float, float] | None = None,
    n_workers: int = 1,
    nre_contours: bool = True,
) -> None:
    """One LCtheta figure per step: each field line's own connection length
    against the psi_n and poloidal angle it started at -- the spread the
    LC map's per-surface harmonic mean averages away. In a run with the RE
    fluid, n_RE at the Poincare section is contoured over it."""
    real_psi_edge = read_float(paths.real_psi_edge)
    try:
        R0 = r_axis(paths.log)
    except LogfileError as exc:
        print(f"  error: {exc}")
        return
    psi_n_in = _lc_psi_n_in(case, psi_range)
    if psi_n_in is None:
        return
    psi_n_targets = [p * real_psi_edge for p in psi_n_in]

    true_times = _read_true_times(case, paths, steps, n_workers=n_workers)
    if true_times is None:
        # No zeroD cache: the restarts carry the same time, where present.
        true_times = [
            _restart_true_time(paths.restart(s)) if paths.restart(s).is_file() else None
            for s in steps
        ]
        true_times = [None if t is None or not np.isfinite(t) else t for t in true_times]
    kwargs = _dpi_kwargs(dpi)
    with_nre = nre_contours and has_re_fluid(paths.in_main)
    for i, step in enumerate(steps):
        records = read_step(paths, step)
        if not records:
            print(f"  step {step}: no Poincare cache, skipped (run analyse --diag poincare)")
            continue
        try:
            data = theta_connection_lengths(
                records, psi_n_targets, real_psi_edge=real_psi_edge, R0=R0,
            )
        except AxisRecoveryError as exc:
            print(f"  step {step}: skipped, cannot place start points in theta -- {exc}")
            continue
        nre, phi = (_lc_theta_nre(paths, step, records, data.axis, real_psi_edge)
                    if with_nre else (None, 0.0))
        out = plot_theta_connection_length_map(
            data, psi_n_in, step, paths.figures_dir,
            true_time=None if true_times is None else true_times[i],
            nre=nre, nre_phi=phi, log=log, **kwargs,
        )
        if out is None:
            print(f"  step {step}: no cached line of the requested psi_n_in has a "
                  "known start point, skipped (a legacy .npz cache records none)")
        else:
            print(f"  {out}")


def _plot_connection_length(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    log: bool,
    smooth: bool,
    dpi: int | None,
    psi_range: tuple[float, float] | None = None,
    n_workers: int = 1,
) -> None:
    real_psi_edge = read_float(paths.real_psi_edge)
    try:
        R0 = r_axis(paths.log)
    except LogfileError as exc:
        print(f"  error: {exc}")
        return

    psi_n_in = _lc_psi_n_in(case, psi_range)
    if psi_n_in is None:
        return

    psi_n_targets = [p * real_psi_edge for p in psi_n_in]
    records_by_step = {step: read_step(paths, step) for step in steps}
    matrix = connection_length_matrix(
        records_by_step, steps, psi_n_targets, real_psi_edge=real_psi_edge, R0=R0
    )

    true_times = _read_true_times(case, paths, steps, n_workers=n_workers)

    kwargs = _dpi_kwargs(dpi)
    for plot_true_times in (True, False):
        if plot_true_times and true_times is None:
            print("  skipping LCTT: no zeroD cache for one or more steps (run analyse --diag zerod)")
            continue
        out = plot_connection_length_map(
            matrix, steps, psi_n_in, paths.figures_dir,
            true_times=true_times, plot_true_times=plot_true_times,
            log=log, smooth=smooth, **kwargs,
        )
        print(f"  {out}")


def _ensure(
    label: str,
    report: str,
    run_one_for,
    is_current,
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    n_workers: int = 1,
) -> None:
    """Gather a per-step cache on demand for whichever `steps` lack one.

    Distinct from analyse's `_gather` in reporting, not mechanism: this is
    an unexpected top-up during plotting, so it says what was missing and
    why it is running, where analyse reports i/total over a batch it planned.
    Both share `run_steps` underneath.

    `report` is the noun phrase for the "missing" line -- zeroD says
    "missing or unreadable" (it validates by parsing), qprofile just
    "missing".

    A step whose restart doesn't exist, or whose jorek2_postproc call fails
    otherwise (no exe symlinked in, say), is reported and skipped rather
    than raised: one step's failure only drops that step from the eventual
    figure, it doesn't abort every other diag this invocation asked for.

    n_workers > 1 fans missing steps out across processes, same shape as
    _plot_poincare's rendering pool -- each call is its own jorek2_postproc
    invocation, independent of every other step.
    """
    missing = [step for step in steps if not is_current(step)]
    if not missing:
        return

    print(f"  {label}: {report} for step(s) {missing}, gathering")
    jrun = _jorek2_run(case, paths)
    run_steps(
        run_one_for(jrun),
        missing,
        n_workers=n_workers,
        on_done=lambda step: print(f"  {label}: step {step} done"),
        on_skip=lambda step, exc: print(f"  {label}: step {step} skipped ({exc})"),
    )


def _ensure_zero_d(
    case: Case, paths: RunPaths, steps: list[int], *, n_workers: int = 1
) -> None:
    """Gather the zeroD cache for whichever `steps` lack a usable one --
    absent or unparseable (postproc.zero_d_is_usable).

    Every true-time x-axis goes through _read_true_times, which used to
    just skip on "no zeroD cache", needing a separate `analyse --diag
    zerod` pass first. zeroD is cheap (one jorek2_postproc call/step, no
    tracing), so it's gathered here on demand instead, same precedent as
    ensure_edge_toroidal_field's Btor profile.
    """
    _ensure(
        "zerod", "missing or unreadable",
        lambda jrun: partial(run_zero_d, jrun, paths=paths),
        lambda step: zero_d_is_usable(paths.zero_d(step)),
        case, paths, steps, n_workers=n_workers,
    )


def _ensure_qprofile(
    case: Case, paths: RunPaths, steps: list[int], *, n_workers: int = 1
) -> None:
    """Gather the qprofile cache (jorek2_postproc) for whichever `steps`
    lack one -- same on-demand shape as _ensure_zero_d, swapping in
    qprofile.run_qprofile_step."""
    _ensure(
        "qprofile", "missing",
        lambda jrun: partial(run_qprofile_step, jrun, paths=paths),
        lambda step: paths.qprofile(step).is_file(),
        case, paths, steps, n_workers=n_workers,
    )


def _rational_lines_for_step(
    case: Case, paths: RunPaths, step: int
) -> list[tuple[float, str, str]] | None:
    """[(psi_n, color, label), ...] for case.modes' q=m/n crossings in this
    step's qprofile cache. None if the cache is missing (caller already
    tried _ensure_qprofile). n=0 entries are skipped (m/0 undefined) --
    `modes` is shared with `four`, where an n=0 axisymmetric component is
    valid.

    label is "n=<n>, m=<m>" (same convention as draw_mode_amplitudes'
    legend labels) -- draw_profile_family shows one legend entry per label,
    even though a reversed-shear q-profile can produce several crossings
    (and therefore several lines) for the same mode.
    """
    q_path = paths.qprofile(step)
    if not q_path.is_file():
        return None
    psi_n_q, q = read_qprofile(q_path)
    colors = _mode_colors(case.modes, case.mode_colors)
    lines: list[tuple[float, str, str]] = []
    for m, n in case.modes:
        if n == 0:
            continue
        color = colors[(n, m)]
        label = f"n={n}, m={m}"
        for crossing in find_rational_surfaces(psi_n_q, q, m / n):
            lines.append((crossing, color, label))
    return lines


def _rational_lines_by_step(
    case: Case, paths: RunPaths, steps: list[int]
) -> dict[int, list[tuple[float, str, str]]]:
    """{step: rational lines} for every step with a qprofile cache.

    q evolves through a run -- that is the point of the run -- so a resonant
    surface computed once at one step does not describe the others. Steps
    whose cache is missing are omitted rather than filled in from a
    neighbour; the caller reports how many were found.
    """
    by_step: dict[int, list[tuple[float, str, str]]] = {}
    for step in steps:
        lines = _rational_lines_for_step(case, paths, step)
        if lines is not None:
            by_step[step] = lines
    return by_step


def _rational_bands(
    lines_by_step: dict[int, list[tuple[float, str, str]]],
) -> list[RationalBand]:
    """Collapse per-step rational lines into one band per surface.

    A static profile figure overlays every step, so each surface becomes the
    span it swept plus a line where it finished (see RationalBand). Surfaces
    are followed across steps by position (qprofile.track_branches), not by
    their rank within a step, so a reversed-shear pair that merges partway
    through does not silently re-label the survivor.
    """
    if not lines_by_step:
        return []
    last_step = max(lines_by_step)

    # Regroup [(psi_n, color, label)] per step into per-mode crossing lists,
    # since a surface is only ever tracked against others of its own mode.
    by_label: dict[str, tuple[str, dict[int, list[float]]]] = {}
    for step, lines in lines_by_step.items():
        for psi_n, color, label in lines:
            _color, crossings = by_label.setdefault(label, (color, {}))
            crossings.setdefault(step, []).append(psi_n)

    bands: list[RationalBand] = []
    for label, (color, crossings_by_step) in by_label.items():
        for branch in track_branches(crossings_by_step):
            positions = list(branch.values())
            bands.append(
                RationalBand(
                    low=min(positions),
                    high=max(positions),
                    final=branch.get(last_step),
                    color=color,
                    label=label,
                )
            )
    return bands


def _read_true_times(
    case: Case, paths: RunPaths, steps: list[int], *, n_workers: int = 1
) -> list[float] | None:
    """Each step's true time (seconds) from the zeroD cache, gathering
    missing ones first (_ensure_zero_d, in parallel if n_workers > 1).
    Still None if any requested step's cache is missing/unreadable after
    that -- a genuinely-missing restart can't be gathered, and a partial
    time axis is worse than none.

    ValueError covers a cache that's empty/truncated or unparseable
    (postproc.read_zeroD) -- the same case zero_d_is_usable already tried
    to re-gather; kept here so a failed re-gather degrades to skipping the
    time axis rather than aborting every other diag.
    """
    _ensure_zero_d(case, paths, steps, n_workers=n_workers)
    true_times = []
    for step in steps:
        try:
            true_times.append(read_zeroD(paths.zero_d(step))["Time"])
        except (OSError, KeyError, ValueError):
            return None
    return true_times


#: _peak_of_variable/_value_at_step moved to ashen.quantities (they're pure
#: numpy reductions over a four_modes series with no CLI content, and that
#: module is their other caller via its delta_b_* quantities) -- imported
#: back here so _plot_four_modes' captions keep working unchanged.


def _plot_four_radial(
    case: Case, paths: RunPaths, steps: list[int], *,
    fetch_vars: list[str] | None, mode_filter: list[tuple[int, int]] | None,
    log: bool, dpi: int | None, n_workers: int = 1, quantity: str = "abs",
) -> None:
    """`four_quantities = ["radial"]`: each mode's |amp|(psi_n) eigenfunction
    (or its phase-aligned real part / phase, per `quantity`), one figure per
    variable, one panel per (n, m), one line per step.

    Deliberately independent of the amplitude-vs-time path in
    `_plot_four_modes`: this figure's x-axis is psi_n, so it needs no zeroD
    cache to convert steps to physical time, and a radial-only case must not
    be made to gather one. Steps colour the lines instead.
    """
    series = radial_amplitude_series(
        paths, steps, variables=fetch_vars, modes=mode_filter, quantity=quantity,
    )
    if quantity != "abs" and log:
        # A signed profile or an angle has no log form.
        print(f"  radial: {quantity} can be negative, drawing on a linear axis "
              "despite the log request")
        log = False
    if not series:
        print("  no jorek2_four cache found for any requested step/variable/mode "
              "(run analyse --diag four)")
        return

    # Same per-step treatment as _plot_profiles' mark_rational: every step's
    # curve is overlaid, so each surface is shaded over its excursion with a
    # line at the last step that has a q-profile. One shared set goes on every
    # panel, so a panel shows its neighbours' surfaces too; the per-mode colour
    # and legend label say which is which.
    rational_lines = None
    rational_bands = None
    if case.modes:
        _ensure_qprofile(case, paths, steps, n_workers=n_workers)
        lines_by_step = _rational_lines_by_step(case, paths, steps)
        if not lines_by_step:
            print("  radial: no qprofile cache for any requested step, drawing "
                  "without rational-surface markers")
        else:
            missing = [step for step in steps if step not in lines_by_step]
            if missing:
                print(f"  radial: no qprofile cache for step(s) {missing}, "
                      "marking the rest")
            rational_lines = lines_by_step[max(lines_by_step)]
            rational_bands = _rational_bands(lines_by_step)

    kwargs = _dpi_kwargs(dpi)
    for variable in sorted({var for var, _, _ in series}):
        per_var = {key: curves for key, curves in series.items() if key[0] == variable}
        # abs keeps its original filename; the others get their own so
        # switching quantity never overwrites the |amp| figure.
        suffix = "" if quantity == "abs" else f"_{quantity}"
        out = paths.four_dir / f"{variable}_eigenfunction{suffix}_psin.png"
        # four_ylim bounds an amplitude; an angle has fixed bounds.
        ylim = case.four_ylim.get(variable) if quantity != "phase" else (-np.pi, np.pi)
        ylabel = {
            "abs": None,
            "real": f"Re({variable}), phase-aligned",
            "phase": f"{variable} phase rel. to peak [rad]",
        }[quantity]
        plot_mode_radial(
            per_var, variable, out,
            ylabel=ylabel,
            rational_lines=rational_lines,
            rational_bands=rational_bands,
            log=log,
            ylim=(ylim[0], ylim[1]) if ylim else None,
            cmap=case.profile_cmap,
            **kwargs,
        )
        print(f"  {out}")


def _plot_four_modes(
    case: Case, paths: RunPaths, steps: list[int], *, log: bool, dpi: int | None,
    n_workers: int = 1, radial_log: bool = False, radial_quantity: str | None = None,
) -> None:
    want_max = "max" in case.four_quantities
    want_rational = "rational_surface" in case.four_quantities
    want_radial = "radial" in case.four_quantities

    # delta_b/delta_b_over_b are derived from the "Psi" cache variable, not a
    # raw jorek2_four output -- only computed when explicitly requested
    # (never picked up by an unrestricted four_vars = [] "plot everything").
    # "Psi" is added to the cache fetch if the caller didn't already ask for
    # it, then stripped back out below so it doesn't appear as its own panel.
    requested_vars = list(case.four_vars) if case.four_vars else None
    requested_derived = set(requested_vars or []) & PSI_DERIVED
    fetch_vars = requested_vars
    if requested_derived:
        fetch_vars = [v for v in requested_vars if v not in PSI_DERIVED]
        if "Psi" not in fetch_vars:
            fetch_vars.append("Psi")

    # case.modes entries are [m, n] pairs (user-facing); the diagnostics
    # layer's ModeKey/modes filter is (n, m), matching FourRecord's own
    # (variable, n, m) field order -- swap here, at the one point they meet.
    mode_filter = [(n, m) for m, n in case.modes] if case.modes else None

    # Radial eigenfunctions are their own figures on a psi_n axis, sharing
    # only the variable/mode selection with the amplitude-vs-time plots below
    # -- drawn first so a "radial"-only case never reaches the time-series
    # path's zeroD requirement. fetch_vars, not requested_vars: delta_b and
    # delta_b_over_b are drawn as scalar-vs-time quantities only, so asking
    # for one here falls back to the Psi eigenfunction.
    if want_radial:
        _plot_four_radial(
            case, paths, steps,
            fetch_vars=fetch_vars, mode_filter=mode_filter,
            # Radial is linear unless --four-radial-log or the case's
            # four_radial_log asks for log; --four-linear keeps it linear
            # regardless, as it does the time-series figures.
            log=log and (case.four_radial_log or radial_log),
            dpi=dpi, n_workers=n_workers,
            quantity=radial_quantity or case.four_radial_quantity,
        )
    if not (want_max or want_rational):
        return

    # Computed unconditionally from here: it's the only place mode/variable
    # keys are discovered from the cache (cheap -- just reading what's on
    # disk), and is itself the primary series whenever "max" is selected.
    series = max_amplitude_series(
        paths, steps, variables=fetch_vars, modes=mode_filter,
    )
    if not series:
        print("  no jorek2_four cache found for any requested step/variable/mode "
              "(run analyse --diag four)")
        return

    # Pin each n!=0 mode's amplitude to its q=m/n rational surface, using
    # whatever q-profile cache `analyse --diag four` already gathered
    # alongside it. Silently empty (not an error) if that cache is missing --
    # e.g. plotting a case gathered before this feature existed -- so a
    # "max"-only plot is unaffected, and a rational-only one just reports
    # nothing to draw (below).
    rational = {}
    if want_rational:
        rational_modes = {(n, m) for _, n, m in series if n != 0}
        if rational_modes:
            rational = rational_surface_series(
                paths, steps, sorted(rational_modes), variables=fetch_vars
            )

    # four_delta_b_at = "edge": delta_b at the outermost radial point rather
    # than its largest value. Its figures get their own names and labels.
    at_edge = case.four_delta_b_at == "edge"
    edge_note = " @ domain edge" if at_edge else ""
    if requested_derived:
        remaining = set(requested_derived)
        try:
            r0 = r_axis(paths.log)
            f0 = toroidal_f0(case, paths)
        except (LogfileError, NamelistError, OSError, TypeError, ValueError) as exc:
            print(f"  skipping {', '.join(sorted(remaining))}: {exc}")
            remaining = set()

        b_ref = None
        if DELTA_B_OVER_B in remaining:
            jrun = _jorek2_run(case, paths)
            try:
                b_ref = ensure_edge_toroidal_field(jrun, paths)
            except (FileNotFoundError, Jorek2Error) as exc:
                # FileNotFoundError also covers MissingRestartError (a
                # subclass) -- e.g. jorek2_postproc itself isn't symlinked
                # into this run folder. Caught here, not left to `main`'s
                # outer per-case handler, so this only skips
                # delta_b_over_b rather than aborting every other diag
                # this plot invocation was also asked to draw.
                print(f"  skipping {DELTA_B_OVER_B}: {exc}")
                remaining.discard(DELTA_B_OVER_B)
            else:
                if b_ref is None:
                    print(f"  skipping {DELTA_B_OVER_B}: could not gather the Btor "
                          "profile at the plasma edge for step 0 (jorek2_postproc "
                          "produced no output -- see the warning above)")
                    remaining.discard(DELTA_B_OVER_B)

        if remaining:
            # delta_b divides by each surface's minor radius, which comes
            # from the step's q-profile and zeroD caches.
            _ensure_qprofile(case, paths, steps, n_workers=n_workers)
            _ensure_zero_d(case, paths, steps, n_workers=n_workers)
            if at_edge:
                r_edge = edge_minor_radius(paths, steps, f0=f0, r_axis=r0)
                if r_edge is not None:
                    edge_note = f" @ domain edge (r = {r_edge:.3f} m)"
            for name in sorted(remaining):
                ref = b_ref if name == DELTA_B_OVER_B else None
                converted = delta_b_series(
                    paths, steps, r_axis=r0, f0=f0, modes=mode_filter, b_ref=ref,
                    edge=at_edge,
                )
                if converted and all(np.all(np.isnan(v)) for v in converted.values()):
                    print(f"  {name}: needs {DELTA_B_NEEDS}; nothing to draw")
                series.update(converted)
                if rational:
                    rational.update(delta_b_series(
                        paths, steps, r_axis=r0, f0=f0, modes=sorted(rational_modes),
                        b_ref=ref, rational=True,
                    ))

        # Drop the raw Psi keys unless Psi itself was explicitly requested --
        # they were only fetched as the input to the conversion above.
        if requested_vars is not None and "Psi" not in requested_vars:
            series = {k: v for k, v in series.items() if k[0] != "Psi"}
            rational = {k: v for k, v in rational.items() if k[0] != "Psi"}

    # Primary (solid) series is max whenever selected -- both-selected
    # reproduces the original solid-max/dashed-rational-overlay look;
    # rational-only makes rational itself the (solid) primary, with no
    # overlay, labelled to say what it actually is.
    primary_series = series if want_max else rational
    overlay_series = rational if (want_max and want_rational) else None
    if want_max:
        ylabel_suffix, label_suffix = None, ""
    else:
        ylabel_suffix, label_suffix = " @ rational surface", " @ rational surface"

    if not primary_series:
        print("  no rational-surface data to plot (need the qprofile cache "
              "and at least one n != 0 mode; run analyse --diag four)")
        return

    # Both x-axis variants are always written (unlike connection_length's
    # LC/LCTT, which are separate figures too, but this mirrors that split
    # rather than picking one): "step" always works, "time" only if the
    # zeroD cache covers every requested step.
    variants = [("step", list(steps), "Time step")]
    true_times = _read_true_times(case, paths, steps, n_workers=n_workers)
    if true_times is not None:
        variants.append(("time", [t * 1e6 for t in true_times], r"t [$\mu s$]"))
    else:
        print("  skipping time-axis four-mode plots: no zeroD cache for one or "
              "more steps (run analyse --diag zerod)")

    # Growth rate (gamma, 1/s) is a physical quantity fit against real time,
    # so it needs true_times regardless of which x-axis variant it ends up
    # labelled on -- fit against whichever series is primary, since gamma
    # should describe the quantity actually on the plot.
    growth_fits = {}
    if case.four_growth_rate:
        if true_times is None:
            print("  skipping growth-rate fit: no zeroD cache for one or more "
                  "steps (run analyse --diag zerod)")
        else:
            growth_fits = growth_rate_series(
                primary_series, true_times, steps,
                step_range=tuple(case.four_growth_steps) if case.four_growth_steps else None,
            )
            if growth_fits:
                growth_path = paths.four_dir / "growth_rates.txt"
                growth_path.parent.mkdir(parents=True, exist_ok=True)
                growth_path.write_text(format_growth_rates(growth_fits), encoding="utf-8")
                print(f"  {growth_path}")
            else:
                print("  no growth-rate fit possible (need >=2 positive-amplitude "
                      "points per mode in the fit window)")

    # The deconfinement step's real time, gathered on demand (same precedent
    # as delta_b_over_b's Btor profile above) -- it need not be one of the
    # requested `steps`, so it's resolved once here rather than threaded
    # through `variants`. None if unset, or if the step's zeroD cache can't
    # be gathered (e.g. its restart doesn't exist).
    deconfinement_time_us = None
    if case.four_deconfinement_step is not None:
        step_time = _read_true_times(
            case, paths, [case.four_deconfinement_step], n_workers=n_workers
        )
        if step_time is None:
            print(f"  skipping deconfinement-time marker: no zeroD cache for step "
                  f"{case.four_deconfinement_step} (run analyse --diag zerod)")
        else:
            deconfinement_time_us = step_time[0] * 1e6

    # Same per-mode colours as poincare_highlight/mark_rational, including
    # any mode_colors overrides. Empty case.modes means an unfiltered cache
    # (and mode_colors is necessarily empty), so leave the palette to
    # draw_mode_amplitudes.
    mode_colors = _mode_colors(case.modes, case.mode_colors) if case.modes else None

    kwargs = _dpi_kwargs(dpi)
    for suffix, x, xlabel in variants:
        vline = None
        if suffix == "step" and case.four_deconfinement_step is not None:
            vline = (case.four_deconfinement_step, "deconfinement step")
        elif suffix == "time" and deconfinement_time_us is not None:
            vline = (deconfinement_time_us, "deconfinement time")
        for variable in sorted({var for var, _, _ in primary_series}):
            derived_at_edge = at_edge and want_max and variable in PSI_DERIVED
            out_name = f"{variable}_edge" if derived_at_edge else variable
            out = paths.four_dir / f"{out_name}_modes_{suffix}.png"
            where = edge_note if derived_at_edge else ""
            caption_lines = []
            if variable == DELTA_B_OVER_B:
                ylabel = f"\N{GREEK SMALL LETTER DELTA}B/B{where}{ylabel_suffix or ''}"
                peak = _peak_of_variable(primary_series, variable)
                if case.four_max_delta_b and peak is not None:
                    caption_lines.append(f"max \N{GREEK SMALL LETTER DELTA}B/B = {peak:.3g}")
                if case.four_deconfinement_caption and case.four_deconfinement_step is not None:
                    at_deconf = _value_at_step(
                        primary_series, variable, steps, case.four_deconfinement_step
                    )
                    if at_deconf is not None and peak:
                        caption_lines.append(
                            f"\N{GREEK SMALL LETTER DELTA}B/B at deconfinement = "
                            f"{at_deconf / peak * 100:.3g}% of max"
                        )
            elif variable == DELTA_B:
                ylabel = f"\N{GREEK SMALL LETTER DELTA}B [T]{where}{ylabel_suffix or ''}"
                peak = _peak_of_variable(primary_series, variable)
                if case.four_max_delta_b and peak is not None:
                    caption_lines.append(f"max \N{GREEK SMALL LETTER DELTA}B = {peak:.3g} T")
                if case.four_deconfinement_caption and case.four_deconfinement_step is not None:
                    at_deconf = _value_at_step(
                        primary_series, variable, steps, case.four_deconfinement_step
                    )
                    if at_deconf is not None and peak:
                        caption_lines.append(
                            f"\N{GREEK SMALL LETTER DELTA}B at deconfinement = "
                            f"{at_deconf / peak * 100:.3g}% of max"
                        )
            else:
                ylabel = f"|{variable}|{ylabel_suffix}" if ylabel_suffix else None
            caption = "\n".join(caption_lines) if caption_lines else None
            ylim = case.four_ylim.get(variable)
            plot_mode_amplitudes(
                x, primary_series, variable, out, rational_series=overlay_series or None,
                growth_fits=growth_fits or None, log=log, xlabel=xlabel,
                ylabel=ylabel, label_suffix=label_suffix, caption=caption,
                ylim=(ylim[0], ylim[1]) if ylim else None, vline=vline,
                colors=mode_colors, **kwargs,
            )
            print(f"  {out}")


#: expand_compound_vars-produced var whose radial gradient is worth its own
#: figure by default -- q=2/1 tearing-mode onset shows up as a sharpening
#: peak in dcurrdens/dcoords_var well before it's obvious in currdens
#: itself, so it's drawn automatically alongside currdens rather than
#: needing a separate vars entry.
_AUTO_GRADIENT_VARS = ("currdens",)


def _gradient_series_by_mode(
    series_by_mode: Mapping[str, Mapping[int, tuple[np.ndarray, np.ndarray]]],
) -> dict[str, dict[int, tuple[np.ndarray, np.ndarray]]]:
    """|d(y)/d(x)| per step, via np.gradient on the same x grid already
    cached -- no new jorek2_postproc gather, just a derivative of what
    read_profile_series returned. Absolute value, same convention as the
    legacy gather_profiles.py::plot_postproc_profs Jgrad panel -- what
    matters here is the gradient's magnitude (how sharply peaked the
    current profile is), not its sign. A step with fewer than two points
    can't be differentiated and is dropped from that mode's series, not
    raised.
    """
    result: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {}
    for mode, series in series_by_mode.items():
        grad_series = {}
        for step, (x, y) in series.items():
            if len(x) < 2:
                continue
            grad_series[step] = (x, np.abs(np.gradient(y, x)))
        result[mode] = grad_series
    return result


def _draw_profile_variant(
    out_stem: Path,
    series_by_mode: Mapping[str, Mapping[int, tuple[np.ndarray, np.ndarray]]],
    ylabel: str,
    *,
    color_by: Mapping[int, float] | None,
    color_label: str,
    time_by_step: Mapping[int, float] | None,
    xlabel: str,
    rational_lines: list[tuple[float, str, str]] | None,
    cmap: str,
    animate: bool,
    kwargs: dict,
    ylim: tuple[float, float] | None = None,
    rational_bands: list[RationalBand] | None = None,
    rational_lines_by_step: dict[int, list[tuple[float, str, str]]] | None = None,
) -> None:
    """Draws one variable's static PNG (and, if animate, its GIF) -- the
    shared tail of _plot_profiles' per-variable rendering, reused for both
    a directly-cached variable and a derived one (_gradient_series_by_mode).
    """
    out = out_stem.with_suffix(".png")
    plot_profile_comparison(
        series_by_mode, ylabel, out,
        color_by=color_by, color_label=color_label,
        xlabel=xlabel, rational_lines=rational_lines,
        rational_bands=rational_bands,
        cmap=cmap, ylim=ylim, **kwargs,
    )
    print(f"  {out}")

    if animate:
        gif_out = out.with_suffix(".gif")
        animated = animate_profile_comparison(
            series_by_mode, ylabel, gif_out,
            color_by=color_by, color_label=color_label, time_by_step=time_by_step,
            xlabel=xlabel, rational_lines=rational_lines,
            rational_lines_by_step=rational_lines_by_step,
            cmap=cmap, ylim=ylim, **kwargs,
        )
        if animated is None:
            print(f"  {ylabel!r}: fewer than two steps, skipping animation")
        else:
            print(f"  {gif_out}")


def _plot_re_current(
    case: Case, paths: RunPaths, steps: list[int], *, dpi: int | None, n_workers: int = 1,
    explicit: bool = True,
) -> None:
    """Runaway and thermal current: totals against time, and the current
    densities against each of the case's re_current_coords at the last
    gathered step (diagnostics.re_current; ``profiles/re_current.png``,
    ``re_current_R.png`` for R, and the ratio maps beside them)."""
    for coords_var in case.re_current_coords:
        _plot_re_current_against(case, paths, steps, coords_var, dpi=dpi,
                                 n_workers=n_workers, explicit=explicit)


def _plot_re_current_against(
    case: Case, paths: RunPaths, steps: list[int], coords_var: str, *, dpi: int | None,
    n_workers: int = 1, explicit: bool = True,
) -> None:
    """_plot_re_current for one radial coordinate. Psi_N keeps the
    original file names; R adds "_R"."""
    from ashen.diagnostics import re_current as rc
    from ashen.diagnostics.equilibrium import li_series
    from ashen.plotting.re_current import plot_current_ratio_map, plot_re_current

    densities = rc.current_density_series(paths, steps, coords_var)
    suffix = "" if coords_var == rc.COORDS_VAR else f"_{coords_var}"
    if not densities:
        if not explicit:
            # a bare `plot --case X` asks for every diag: say nothing, gather
            # nothing and draw nothing for a case that never asked for this one
            return
        print(f"  no currdens/recurrdens profiles against {coords_var} cached "
              "(run analyse --diag re_current)")
    _ensure_zero_d(case, paths, steps, n_workers=n_workers)
    sign = rc.vpar_re_sign(paths)
    if sign is None:
        print(f"  vpar_re_sign not found in {paths.in_main}: total RE current not drawn")
    totals = rc.current_totals(paths, steps, sign)
    try:
        real_psi_edge = read_float(paths.real_psi_edge)
    except (OSError, ValueError):
        real_psi_edge = 1.0
    out = plot_re_current(
        totals, densities, paths.profile_figures_dir / f"re_current{suffix}.png",
        real_psi_edge=real_psi_edge, **_dpi_kwargs(dpi),
    )
    print(f"  saved {out}")
    if len(densities) >= 2:
        # the totals are on `steps`; the map only has the steps with profiles
        time_by_step = dict(zip(totals.steps, totals.time))
        ratio_map = rc.current_ratio_map(densities)
        try:
            f0 = toroidal_f0(case, paths)
        except (NamelistError, OSError, ValueError):
            f0 = None                    # then only JOREK's own li3 is drawn
        out = plot_current_ratio_map(
            ratio_map, paths.profile_figures_dir / f"re_current_ratio{suffix}.png",
            time=[time_by_step[step] for step in ratio_map.steps],
            real_psi_edge=real_psi_edge, li=li_series(paths, ratio_map.steps, f0=f0),
            **_dpi_kwargs(dpi),
        )
        print(f"  saved {out}")
    elif densities:
        print(f"  ratio map (thermal / runaway against time and {coords_var}) needs two "
              "steps or more")
    # the totals are the same whatever the coordinate: said once
    if densities and coords_var == case.re_current_coords[0] and np.isfinite(totals.re).any():
        last = int(np.flatnonzero(np.isfinite(totals.re))[-1])
        print(f"  step {totals.steps[last]}: total {totals.total[last] / 1e3:.2f} kA, "
              f"runaway {totals.re[last] / 1e3:.2f} kA, thermal {totals.thermal[last] / 1e3:.2f} kA")


def _plot_profiles(
    case: Case, paths: RunPaths, steps: list[int], *, dpi: int | None, n_workers: int = 1,
    mark_rational: bool = False, cmap: str | None = None, animate: bool = False,
) -> None:
    """One figure per variable: a panel per ``tor_mode``, a curve per step.

    Colour carries true time where the zeroD cache allows it, falling back to
    step index -- the same all-or-nothing rule as ``_plot_four_modes``' time
    axis, since a colour scale mixing seconds and step indices would be worse
    than one honest unit. When ``animate``, each GIF frame's title always
    states both the step and the true time as text (``time_by_step``,
    animate_profile_comparison), independent of which of the two the
    colourbar itself ended up keyed on.
    """
    variables = expand_compound_vars(case.vars)
    if not variables:
        print("  no vars configured for this case; nothing to plot")
        return

    true_times = _read_true_times(case, paths, steps, n_workers=n_workers)
    if true_times is not None:
        color_by = {step: t * 1e6 for step, t in zip(steps, true_times)}
        color_label = r"t [$\mu s$]"
        # Kept separately (seconds, not the display-unit color_by) so
        # animate's per-frame step+time text always has real time available,
        # even in the "colour by step index" branch below.
        time_by_step = dict(zip(steps, true_times))
    else:
        color_by = None
        color_label = "Time step"
        time_by_step = None
        print("  no zeroD cache for one or more steps (run analyse --diag zerod); "
              "colouring profiles by step index")

    # Rational surfaces are resolved per step, not once: q evolves through
    # the run, so a surface fixed at one step misrepresents every other.
    # The static figure overlays all steps, so each surface becomes a band
    # (its excursion) plus a line at the last step; the animation, one step
    # per frame, moves its lines with the frame.
    rational_lines: list[tuple[float, str, str]] | None = None
    rational_bands: list[RationalBand] | None = None
    lines_by_step: dict[int, list[tuple[float, str, str]]] | None = None
    if mark_rational:
        if case.coords_var != "Psi_N":
            print("  mark_rational needs coords_var = 'Psi_N', skipping "
                  f"(this case's coords_var is {case.coords_var!r})")
        elif not case.modes:
            print("  mark_rational is on but no modes configured, skipping")
        else:
            _ensure_qprofile(case, paths, steps, n_workers=n_workers)
            lines_by_step = _rational_lines_by_step(case, paths, steps)
            if not lines_by_step:
                print("  mark_rational: no qprofile cache for any requested step, "
                      "skipping")
                lines_by_step = None
            else:
                missing = [step for step in steps if step not in lines_by_step]
                if missing:
                    print(f"  mark_rational: no qprofile cache for step(s) {missing}, "
                          "marking the rest")
                last_step = max(lines_by_step)
                rational_lines = lines_by_step[last_step]
                rational_bands = _rational_bands(lines_by_step)
                moving = [b for b in rational_bands if not b.is_static]
                if moving:
                    widest = max(b.high - b.low for b in moving)
                    print(f"  mark_rational: lines at step {last_step}, shaded over "
                          f"{len(lines_by_step)} step(s) (largest excursion "
                          f"{widest:.3g} in psi_n)")

    kwargs = _dpi_kwargs(dpi)
    for var in variables:
        series_by_mode = {
            mode: read_profile_series(paths, steps, case.coords_var, var, mode)
            for mode in case.tor_mode
        }
        if not any(series_by_mode.values()):
            print(f"  no cached {var!r} profiles (run analyse --diag profiles)")
            continue

        resolved_cmap = cmap if cmap is not None else case.profile_cmap
        out_stem = paths.profile_figures_dir / f"{case.coords_var}_{var}_profile"
        var_ylim = case.profile_ylim.get(var)
        _draw_profile_variant(
            out_stem, series_by_mode, var,
            color_by=color_by, color_label=color_label, time_by_step=time_by_step,
            xlabel=case.coords_var, rational_lines=rational_lines,
            rational_bands=rational_bands, rational_lines_by_step=lines_by_step,
            cmap=resolved_cmap, animate=animate, kwargs=kwargs,
            ylim=(var_ylim[0], var_ylim[1]) if var_ylim else None,
        )

        if var in _AUTO_GRADIENT_VARS:
            grad_series_by_mode = _gradient_series_by_mode(series_by_mode)
            if any(grad_series_by_mode.values()):
                grad_var = f"{var}_grad"
                grad_ylim = case.profile_ylim.get(grad_var)
                grad_out_stem = (
                    paths.profile_figures_dir / f"{case.coords_var}_{var}_grad_profile"
                )
                _draw_profile_variant(
                    grad_out_stem, grad_series_by_mode, f"|d({var})/d({case.coords_var})|",
                    color_by=color_by, color_label=color_label, time_by_step=time_by_step,
                    xlabel=case.coords_var, rational_lines=rational_lines,
                    rational_bands=rational_bands, rational_lines_by_step=lines_by_step,
                    cmap=resolved_cmap, animate=animate, kwargs=kwargs,
                    ylim=(grad_ylim[0], grad_ylim[1]) if grad_ylim else None,
                )


def _plot_theta_hist(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    target_psi: float | None,
    bins: int | None,
    psi_range: tuple[float, float] | None,
    n_cols: int | None,
    dpi: int | None,
) -> None:
    """One panel per step, pooled into a single case's own figure."""
    real_psi_edge = read_float(paths.real_psi_edge)
    target = target_psi if target_psi is not None else case.theta_target_psi
    n_bins = bins if bins is not None else case.theta_bins
    if psi_range is not None:
        theta_range = psi_range
    elif case.theta_psi_n_range is not None:
        theta_range = tuple(case.theta_psi_n_range)
    else:
        theta_range = None

    panels = []
    for step in steps:
        records = read_step(paths, step)
        if not records:
            print(f"  step {step}: no Poincare cache, skipped")
            continue
        result = pooled_crossing_angles(
            {step: records}, [step],
            target_psi=target, real_psi_edge=real_psi_edge, psi_n_range=theta_range,
        )
        print(f"  step {step}: {result.n_crossed} of {result.n_considered} lines crossed")
        panels.append((f"t={step}", result.angles))

    if not panels:
        return

    kwargs = _dpi_kwargs(dpi)
    out = plot_theta_histogram_grid(
        panels, paths.figures_dir / "theta_hist.png",
        bins=n_bins, n_cols=n_cols or 4, **kwargs,
    )
    print(f"  {out}")


def _plot_wetted_fraction(
    case: Case,
    paths: RunPaths,
    steps: list[int],
    *,
    target_psi: float | None,
    bins: int | None,
    psi_range: tuple[float, float] | None,
    threshold: float | None,
    dpi: int | None,
) -> None:
    """A single case's own wetted fraction evolution: one point per step
    (not pooled across them), unlike the --compare renderer's one pooled
    point per case. x-axis is the step number, not log-scaled -- unlike
    plot_wetted_fraction_vs_x's default scan-parameter axis."""
    real_psi_edge = read_float(paths.real_psi_edge)
    target = target_psi if target_psi is not None else case.theta_target_psi
    n_bins = bins if bins is not None else case.theta_bins
    if psi_range is not None:
        theta_range = psi_range
    elif case.theta_psi_n_range is not None:
        theta_range = tuple(case.theta_psi_n_range)
    else:
        theta_range = None
    case_threshold = threshold if threshold is not None else case.theta_wetted_threshold
    if case_threshold is None:
        case_threshold = 1.0 / n_bins

    xs: list[float] = []
    ys: list[float] = []
    for step in steps:
        records = read_step(paths, step)
        if not records:
            print(f"  step {step}: no Poincare cache, skipped")
            continue
        result = pooled_crossing_angles(
            {step: records}, [step],
            target_psi=target, real_psi_edge=real_psi_edge, psi_n_range=theta_range,
        )
        counts, _ = theta_histogram(result.angles, bins=n_bins)
        fraction = wetted_fraction(counts, threshold=case_threshold)
        print(f"  step {step}: wetted fraction = {fraction:.3g}")
        xs.append(step)
        ys.append(fraction)

    if not xs:
        return

    kwargs = _dpi_kwargs(dpi)
    out = plot_wetted_fraction_vs_x(
        xs, ys, paths.figures_dir / "wetted_fraction.png",
        xlabel="Step", log_x=False, **kwargs,
    )
    print(f"  {out}")


def _first_not_none(*values):
    """The first non-``None`` value -- the shared shape of every "CLI flag >
    comparison setting > case setting > built-in default" precedence chain
    used under ``--compare``."""
    for v in values:
        if v is not None:
            return v
    return None


def _resolve_theta_range(
    cli_range: tuple[float, float] | None,
    comparison_range: list[float] | None,
    case_range: list[float] | None,
) -> tuple[float, float] | None:
    chosen = _first_not_none(cli_range, comparison_range, case_range)
    return tuple(chosen) if chosen is not None else None


def _resolve_log(cli_choice: str, comparison_value: bool | None, quantity_default: bool) -> bool:
    """CLI "auto"/"on"/"off" > the comparison's own log_* > the quantity's
    Quantity.log_scale -- the same precedence shape as _first_not_none,
    spelled with an explicit "auto" because a store_true flag cannot say
    "leave it alone" and a store_false one cannot say "force it on"."""
    if cli_choice == "on":
        return True
    if cli_choice == "off":
        return False
    return comparison_value if comparison_value is not None else quantity_default


#: Each theta_* field's declared default, read off Case itself rather than
#: hardcoded a second time here -- used only to detect "this case explicitly
#: set a non-default value that a comparison override is about to shadow".
_CASE_THETA_DEFAULTS = {
    f.name: f.default
    for f in dataclasses.fields(Case)
    if f.name in (
        "theta_target_psi", "theta_bins", "theta_psi_n_range", "theta_wetted_threshold",
    )
}


def _warn_if_case_value_shadowed(
    field_name: str, *, cli_value, comparison: Comparison, case: Case, case_name: str,
) -> None:
    """Warn when a case's own non-default setting for `field_name` is about
    to be silently overridden by `comparison`'s setting for the same field.

    Only fires when no CLI flag was given for this field: a CLI flag already
    outranks both the comparison and the case, so it overriding either is
    the documented, unsurprising behaviour -- nothing to warn about there.
    """
    if cli_value is not None:
        return
    comparison_value = getattr(comparison, field_name)
    if comparison_value is None:
        return
    case_value = getattr(case, field_name)
    if case_value == _CASE_THETA_DEFAULTS[field_name]:
        return
    print(
        f"  {case_name}: comparison {comparison.name!r} sets {field_name}="
        f"{comparison_value!r}, overriding this case's own {field_name}={case_value!r}"
    )


def _compare_theta_hist(
    comparison: Comparison,
    cases: dict[str, Case],
    *,
    target_psi: float | None,
    bins: int | None,
    psi_range: tuple[float, float] | None,
    n_cols: int | None,
    dpi: int | None,
    steps: list[int] | str | None,
) -> None:
    """One panel per member case, each pooling that case's own theta_hist
    steps (or `--step`, if given, applied uniformly across every member).

    `target_psi`/`bins`/`psi_range` are already the CLI's values (or None);
    each resolves through `comparison`'s own setting, then the member case's,
    before falling back to a default -- see `Comparison`'s docstring for why
    the comparison tier exists (a scan is only apples-to-apples if every
    point was computed the same way).

    `datasets`-style comparisons aren't supported here -- reported and
    skipped rather than silently drawing an empty grid.
    """
    if comparison.datasets:
        print(
            f"  comparison {comparison.name!r} uses 'datasets'; theta_hist "
            "doesn't support grouped datasets, use a flat 'cases' comparison "
            "instead, skipped"
        )
        return

    panels = []
    for label, case_name in comparison.labelled_cases():
        case = cases[case_name]
        run_dir = Path.cwd() / case.name
        if not run_dir.is_dir():
            print(f"  {case_name}: no such folder {run_dir}, skipped")
            continue
        paths = RunPaths.detect(run_dir)
        real_psi_edge = read_float(paths.real_psi_edge)

        _warn_if_case_value_shadowed(
            "theta_target_psi", cli_value=target_psi, comparison=comparison,
            case=case, case_name=case_name,
        )
        _warn_if_case_value_shadowed(
            "theta_psi_n_range", cli_value=psi_range, comparison=comparison,
            case=case, case_name=case_name,
        )
        target = _first_not_none(
            target_psi, comparison.theta_target_psi, case.theta_target_psi
        )
        theta_range = _resolve_theta_range(
            psi_range, comparison.theta_psi_n_range, case.theta_psi_n_range
        )

        case_steps = _diag_steps(steps, case, paths, "theta_hist")
        records_by_step = {step: read_step(paths, step) for step in case_steps}
        result = pooled_crossing_angles(
            records_by_step, case_steps,
            target_psi=target, real_psi_edge=real_psi_edge, psi_n_range=theta_range,
        )
        print(f"  {case_name}: {result.n_crossed} of {result.n_considered} lines crossed")
        panels.append((label, result.angles))

    if not panels:
        return

    n_bins = _first_not_none(bins, comparison.theta_bins) or 500
    out_dir = Path.cwd() / "figures"
    kwargs = _dpi_kwargs(dpi)
    out = plot_theta_histogram_grid(
        panels, out_dir / f"{comparison.name}_theta_hist.png",
        bins=n_bins, n_cols=n_cols or comparison.n_cols, **kwargs,
    )
    print(f"  {out}")


def _x_by_case(case_names: list[str], x_values: list[float]) -> dict[str, float]:
    """{case name -> its x value}, refusing a comparison that lists one case
    twice.

    Lengths already match 1:1 (validated in ashen.comparisons), but the
    mapping is keyed by name, so a case repeated at two different x
    positions would silently collapse to whichever came last -- one point
    quietly plotted at the wrong x. Rare, and a configuration mistake rather
    than a plotting one, so it is reported rather than guessed at.
    """
    seen: dict[str, float] = {}
    for name, x in zip(case_names, x_values):
        if name in seen and seen[name] != x:
            raise CasesError(
                f"case {name!r} appears more than once with different x_values "
                f"({seen[name]} and {x}); each case needs one x position"
            )
        seen[name] = x
    return seen


def _wetted_fraction_xy(
    labelled_cases: list[tuple[str, str]],
    x_by_case: dict[str, float],
    cases: dict[str, Case],
    comparison: Comparison,
    *,
    target_psi: float | None,
    bins: int | None,
    psi_range: tuple[float, float] | None,
    threshold: float | None,
    steps: list[int] | str | None,
) -> tuple[list[float], list[float]]:
    """One (x, wetted fraction) point per case in `labelled_cases` -- the
    per-case computation shared by both a flat comparison's single series
    and each dataset's series within a `datasets`-style comparison.

    `target_psi`/`bins`/`psi_range`/`threshold` are the CLI's values (or
    None); each resolves through `comparison`'s own setting, then the member
    case's, before falling back to a default -- see `Comparison`'s
    docstring. A scan is only a meaningful comparison if every point was
    computed with the same target/bins/threshold, which is exactly what the
    comparison tier is for.
    """
    xs: list[float] = []
    ys: list[float] = []
    for _, case_name in labelled_cases:
        case = cases[case_name]
        run_dir = Path.cwd() / case.name
        if not run_dir.is_dir():
            print(f"  {case_name}: no such folder {run_dir}, skipped")
            continue
        paths = RunPaths.detect(run_dir)
        real_psi_edge = read_float(paths.real_psi_edge)

        _warn_if_case_value_shadowed(
            "theta_target_psi", cli_value=target_psi, comparison=comparison,
            case=case, case_name=case_name,
        )
        _warn_if_case_value_shadowed(
            "theta_bins", cli_value=bins, comparison=comparison,
            case=case, case_name=case_name,
        )
        _warn_if_case_value_shadowed(
            "theta_psi_n_range", cli_value=psi_range, comparison=comparison,
            case=case, case_name=case_name,
        )
        _warn_if_case_value_shadowed(
            "theta_wetted_threshold", cli_value=threshold, comparison=comparison,
            case=case, case_name=case_name,
        )
        target = _first_not_none(
            target_psi, comparison.theta_target_psi, case.theta_target_psi
        )
        n_bins = _first_not_none(bins, comparison.theta_bins, case.theta_bins)
        theta_range = _resolve_theta_range(
            psi_range, comparison.theta_psi_n_range, case.theta_psi_n_range
        )

        case_steps = _diag_steps(steps, case, paths, "theta_hist")
        records_by_step = {step: read_step(paths, step) for step in case_steps}
        result = pooled_crossing_angles(
            records_by_step, case_steps,
            target_psi=target, real_psi_edge=real_psi_edge, psi_n_range=theta_range,
        )
        counts, _ = theta_histogram(result.angles, bins=n_bins)
        case_threshold = _first_not_none(
            threshold, comparison.theta_wetted_threshold, case.theta_wetted_threshold,
        )
        if case_threshold is None:
            case_threshold = 1.0 / n_bins
        fraction = wetted_fraction(counts, threshold=case_threshold)
        print(f"  {case_name}: wetted fraction = {fraction:.3g}")
        xs.append(x_by_case[case_name])
        ys.append(fraction)

    return xs, ys


def _chosen_datasets(
    comparison: Comparison, dataset_names: list[str] | None
) -> dict[str, Dataset] | None:
    """The datasets a --dataset selection asks for, or None if it names one
    that does not exist (already reported).

    Shared by _compare_scan_vs_x and _compare_scan_map so the selection and
    its error message can't drift apart between the two renderers.
    """
    chosen = comparison.datasets
    if dataset_names is not None:
        unknown = [n for n in dataset_names if n not in comparison.datasets]
        if unknown:
            print(
                f"  comparison {comparison.name!r} has no dataset(s) {unknown}; "
                f"known: {list(comparison.datasets)}"
            )
            return None
        chosen = {n: comparison.datasets[n] for n in dataset_names}
    return chosen


def _compare_scan_vs_x(
    comparison: Comparison,
    xy_for: Callable[[list[tuple[str, str]], dict[str, float]], tuple[list[float], list[float]]],
    *,
    what: str,
    out_stem: str,
    dpi: int | None,
    dataset_names: list[str] | None,
    ylabel: str | None = None,
) -> None:
    """Draw one "scalar per case vs. a numeric scan parameter" figure.

    The shape every such comparison shares -- wetted fraction vs. eta,
    delta-B vs. eta, and whatever comes next. `xy_for(labelled_cases,
    x_by_case)` supplies the points for one series; everything around it
    (dataset selection, x_values resolution and its skip messages, the
    flat-vs-datasets split, the output path) is the same either way and
    lives here.

    A `datasets` comparison draws one overlaid, legend-labelled series per
    dataset, optionally restricted to `dataset_names`; a flat comparison
    draws its single series. Both need `x_values` configured somewhere --
    unlike a theta_hist grid there is no meaningful figure without one, so a
    series missing it is skipped with a note naming `what`.
    """
    out_dir = Path.cwd() / "figures"
    kwargs = _dpi_kwargs(dpi)
    if ylabel is not None:
        kwargs["ylabel"] = ylabel

    if comparison.datasets:
        chosen = _chosen_datasets(comparison, dataset_names)
        if chosen is None:
            return

        series: list[tuple[str, list[float], list[float]]] = []
        colors: list[str | None] = []
        for ds_name, ds in chosen.items():
            if ds.x_values is None:
                print(
                    f"  dataset {ds_name!r} of comparison {comparison.name!r} has no "
                    "x_values (and the comparison sets none to fall back on); "
                    f"{what} needs one numeric value per case, skipped"
                )
                continue
            xs, ys = xy_for(ds.labelled_cases(), _x_by_case(ds.cases, ds.x_values))
            if not xs:
                continue
            series.append((ds.series_label, xs, ys))
            colors.append(ds.color)

        if not series:
            return
        out = plot_wetted_fraction_datasets(
            series, out_dir / f"{out_stem}.png",
            xlabel=comparison.x_label, colors=colors, **kwargs,
        )
        print(f"  {out}")
        return

    if comparison.x_values is None:
        print(
            f"  comparison {comparison.name!r} has no x_values configured; "
            f"{what} needs one numeric value per case, skipped"
        )
        return

    xs, ys = xy_for(
        comparison.labelled_cases(),
        _x_by_case(comparison.cases, comparison.x_values),
    )
    if not xs:
        return

    out = plot_wetted_fraction_vs_x(
        xs, ys, out_dir / f"{out_stem}.png", xlabel=comparison.x_label, **kwargs,
    )
    print(f"  {out}")


def _compare_wetted_fraction(
    comparison: Comparison,
    cases: dict[str, Case],
    *,
    target_psi: float | None,
    bins: int | None,
    psi_range: tuple[float, float] | None,
    threshold: float | None,
    dpi: int | None,
    steps: list[int] | str | None,
    dataset_names: list[str] | None = None,
) -> None:
    """The fraction of each case's (pooled) theta_hist bins exceeding a
    threshold, against a numeric x-axis -- e.g. wetted fraction vs. eta.
    See :func:`_compare_scan_vs_x` for the shared scan-vs-x machinery."""
    _compare_scan_vs_x(
        comparison,
        lambda labelled, x_by_case: _wetted_fraction_xy(
            labelled, x_by_case, cases, comparison,
            target_psi=target_psi, bins=bins, psi_range=psi_range,
            threshold=threshold, steps=steps,
        ),
        what="wetted_fraction",
        out_stem=f"{comparison.name}_wetted_fraction",
        dpi=dpi,
        dataset_names=dataset_names,
    )


def _delta_b_xy(
    labelled_cases: list[tuple[str, str]],
    x_by_case: dict[str, float],
    cases: dict[str, Case],
    *,
    variable: str,
    quantity: str,
    mode: tuple[int, int] | None,
    steps: list[int] | str | None,
    n_workers: int = 1,
) -> tuple[list[float], list[float]]:
    """One (x, delta-B) point per case in `labelled_cases` -- the per-case
    computation shared by both a flat comparison's single series and each
    dataset's series within a `datasets`-style comparison.

    `quantity` selects which scalar per case: the domain-wide peak over
    every mode and step ("max"), one (n, m) mode's own peak ("mode", needs
    `mode` -- an (m, n) pair, cases.toml's convention), or the value at the
    case's own `four_deconfinement_step` ("deconfinement"; a case without
    one set is skipped). `variable` is DELTA_B or DELTA_B_OVER_B, same
    conversion _plot_four_modes applies to a single case's Psi cache.
    """
    xs: list[float] = []
    ys: list[float] = []
    for _, case_name in labelled_cases:
        case = cases[case_name]
        run_dir = Path.cwd() / case.name
        if not run_dir.is_dir():
            print(f"  {case_name}: no such folder {run_dir}, skipped")
            continue
        paths = RunPaths.detect(run_dir)

        case_steps = _diag_steps(steps, case, paths, "four")
        modes_filter = (
            [(mode[1], mode[0])] if mode is not None
            else ([(n, m) for m, n in case.modes] if case.modes else None)
        )
        try:
            r0 = r_axis(paths.log)
            f0 = toroidal_f0(case, paths)
        except (LogfileError, NamelistError, OSError, TypeError, ValueError) as exc:
            print(f"  {case_name}: skipping ({exc})")
            continue

        b_ref = None
        if variable == DELTA_B_OVER_B:
            jrun = _jorek2_run(case, paths)
            try:
                b_ref = ensure_edge_toroidal_field(jrun, paths)
            except (FileNotFoundError, Jorek2Error) as exc:
                print(f"  {case_name}: skipping {DELTA_B_OVER_B} ({exc})")
                continue
            if b_ref is None:
                print(f"  {case_name}: skipping {DELTA_B_OVER_B} (could not gather "
                      "the Btor profile at the plasma edge for step 0)")
                continue

        _ensure_qprofile(case, paths, case_steps, n_workers=n_workers)
        _ensure_zero_d(case, paths, case_steps, n_workers=n_workers)
        converted = delta_b_series(
            paths, case_steps, r_axis=r0, f0=f0, modes=modes_filter, b_ref=b_ref,
            edge=case.four_delta_b_at == "edge",
        )
        if case.four_delta_b_at == "edge":
            print(f"  {case_name}: {variable} taken at the domain edge (four_delta_b_at)")
        if not converted:
            print(f"  {case_name}: no jorek2_four Psi cache found, skipped "
                  "(run analyse --diag four)")
            continue
        if all(np.all(np.isnan(v)) for v in converted.values()):
            print(f"  {case_name}: {variable} needs {DELTA_B_NEEDS}, skipped")
            continue

        if quantity == "max":
            value = _peak_of_variable(converted, variable)
        elif quantity == "deconfinement":
            if case.four_deconfinement_step is None:
                print(f"  {case_name}: no four_deconfinement_step set, skipped")
                continue
            value = _value_at_step(
                converted, variable, case_steps, case.four_deconfinement_step
            )
        else:  # "mode"
            n, m = mode[1], mode[0]
            arr = converted.get((variable, n, m))
            finite = arr[np.isfinite(arr)] if arr is not None else np.array([])
            value = float(np.max(finite)) if finite.size else None

        if value is None:
            print(f"  {case_name}: no {variable} value for the requested "
                  f"quantity ({quantity}), skipped")
            continue

        print(f"  {case_name}: {variable} ({quantity}) = {value:.3g}")
        xs.append(x_by_case[case_name])
        ys.append(value)

    return xs, ys


def _compare_delta_b(
    comparison: Comparison,
    cases: dict[str, Case],
    *,
    variable: str,
    quantity: str,
    mode: tuple[int, int] | None,
    dpi: int | None,
    steps: list[int] | str | None,
    dataset_names: list[str] | None = None,
    n_workers: int = 1,
) -> None:
    """Delta-B (or delta-B/B), one scalar per case (see _delta_b_xy),
    plotted against a numeric x-axis -- e.g. max delta-B vs. eta. Needs
    `x_values` configured somewhere; unlike `four`'s own per-case
    time-evolution figure there is no meaningful figure without one, so a
    series missing it is skipped.

    A `datasets` comparison draws one overlaid, legend-labelled series per
    dataset (`plot_wetted_fraction_datasets`), optionally restricted to
    `dataset_names`; a flat comparison draws its one series as before
    (`plot_wetted_fraction_vs_x`) -- same split as _compare_wetted_fraction,
    reusing the same generic scan-vs-x plotting functions.
    """
    if quantity == "mode" and mode is None:
        print("  --delta-b-quantity=mode needs --delta-b-mode M,N, skipped")
        return

    if variable == DELTA_B_OVER_B:
        ylabel = f"\N{GREEK SMALL LETTER DELTA}B/B ({quantity})"
    else:
        ylabel = f"\N{GREEK SMALL LETTER DELTA}B [T] ({quantity})"

    _compare_scan_vs_x(
        comparison,
        lambda labelled, x_by_case: _delta_b_xy(
            labelled, x_by_case, cases,
            variable=variable, quantity=quantity, mode=mode, steps=steps,
            n_workers=n_workers,
        ),
        what=variable,
        out_stem=f"{comparison.name}_{variable}_{quantity}",
        dpi=dpi,
        dataset_names=dataset_names,
        ylabel=ylabel,
    )


def _b_ref_for(case: Case, paths: RunPaths) -> float | None:
    """Btor at the plasma edge for this run, gathering the profile if
    needed -- the ensure_b_ref callback ashen.quantities' delta_b_over_b_*
    quantities call. Lifted from _delta_b_xy's own try/except reporting,
    which stays there until that function moves onto the registry too
    (see quantities.py's module docstring)."""
    jrun = _jorek2_run(case, paths)
    try:
        return ensure_edge_toroidal_field(jrun, paths)
    except (FileNotFoundError, Jorek2Error):
        return None


def _quantity_context(
    case: Case,
    paths: RunPaths,
    quantity_name: str,
    *,
    comparison: Comparison,
    cli_steps: list[int] | str | None,
    n_workers: int,
    edge_q_psi_n: float | None,
    equilibrium_step: int | None,
    theta_target_psi: float | None,
    theta_bins: int | None,
    theta_psi_range: tuple[float, float] | None,
    theta_wetted_threshold: float | None,
    delta_b_mode: tuple[int, int] | None,
    si: bool = False,
) -> QuantityContext:
    """Resolve every setting one quantity might read, for one case, and bind
    the cache top-up callbacks.

    Precedence is the project's usual one throughout -- CLI flag >
    comparison setting > member case setting > the quantity's or
    diagnostic's own default (_first_not_none) -- so a scan map computes
    each point exactly the way the comparison's own wetted_fraction and
    four figures already do.

    The step list comes from Quantity.steps_diag: --step if given, else the
    case's [cases.NAME.<diag>] override for the diag that quantity reduces
    over, else the case's plain steps. That is what keeps delta_b_over_b_max
    on a scan map identical to the same number on the --diag four figure,
    which reads steps_for("four").
    """
    q = quantity(quantity_name)
    if cli_steps == ALL_STEPS:
        # each quantity's own diag's cached steps; one that reduces over no
        # diag (eta, q95, ...) reads the zeroD-cached steps
        steps = _diag_steps(cli_steps, case, paths, q.steps_diag or "zerod")
    else:
        steps = cli_steps or (case.steps_for(q.steps_diag) if q.steps_diag else case.steps)

    # Only warn about theta_* shadowing for a quantity that actually reads
    # them -- otherwise a scan map of eta vs. q95 would print four
    # irrelevant "comparison overrides this case's theta_*" notes per case.
    if q.steps_diag == "theta_hist":
        for field_name, cli_value in (
            ("theta_target_psi", theta_target_psi),
            ("theta_bins", theta_bins),
            ("theta_psi_n_range", theta_psi_range),
            ("theta_wetted_threshold", theta_wetted_threshold),
        ):
            _warn_if_case_value_shadowed(
                field_name, cli_value=cli_value, comparison=comparison,
                case=case, case_name=case.name,
            )

    target = _first_not_none(theta_target_psi, comparison.theta_target_psi, case.theta_target_psi)
    n_bins = _first_not_none(theta_bins, comparison.theta_bins, case.theta_bins)
    resolved_theta_range = _resolve_theta_range(
        theta_psi_range, comparison.theta_psi_n_range, case.theta_psi_n_range
    )
    threshold = _first_not_none(
        theta_wetted_threshold, comparison.theta_wetted_threshold, case.theta_wetted_threshold,
    )

    resolved_edge_q_psi_n = _first_not_none(edge_q_psi_n, comparison.edge_q_psi_n, 1.0)
    resolved_equilibrium_step = _first_not_none(equilibrium_step, comparison.equilibrium_step)

    return QuantityContext(
        case=case, paths=paths, steps=steps,
        equilibrium_step=resolved_equilibrium_step,
        edge_q_psi_n=resolved_edge_q_psi_n,
        theta_target_psi=target, theta_bins=n_bins,
        theta_psi_n_range=resolved_theta_range,
        theta_wetted_threshold=threshold,
        delta_b_mode=delta_b_mode,
        si=si,
        ensure_zero_d=partial(_ensure_zero_d, case, paths, n_workers=n_workers),
        ensure_qprofile=partial(_ensure_qprofile, case, paths, n_workers=n_workers),
        ensure_b_ref=partial(_b_ref_for, case, paths),
        particle_wetted=partial(_wetted_numbers_once, case, paths),
    )


#: Each case's particle_wetted numbers, computed once per run of plot: a
#: scan map asks for up to three measures and their errors per case.
_WETTED_NUMBERS: dict[tuple[str, str], dict | None] = {}


def _wetted_numbers_once(case: Case, paths: RunPaths) -> dict | None:
    """_particle_wetted_numbers' numbers for one case, computed on first
    use and said once: how many hits they rest on and the binning, since
    f_tot is biased low with few hits per bin."""
    key = (str(paths.run_dir), case.name)
    if key not in _WETTED_NUMBERS:
        done = _particle_wetted_numbers(case, paths, explicit=True)
        numbers = None if done is None else done.numbers
        if numbers is not None:
            n_l, n_phi = numbers["bins"]
            print(f"  {case.name}: particle_wetted from {numbers['n_hits']} hits of "
                  f"{numbers['n_considered']} particles, {n_l} x {n_phi} bins")
        _WETTED_NUMBERS[key] = numbers
    return _WETTED_NUMBERS[key]


def _scan_points(
    labelled_cases: list[tuple[str, str]],
    cases: dict[str, Case],
    comparison: Comparison,
    *,
    x_quantity: str,
    y_quantity: str,
    c_quantity: str | None,
    **context_kwargs,
) -> list[ScanPoint]:
    """One ScanPoint per case that yielded all of its quantities.

    A case whose folder is missing, or any of whose quantities has no
    value, is dropped with a note naming the quantity -- never plotted at a
    partial position. A point at (eta, <missing>) is not a point, and
    silently substituting 0 or nan would put a run somewhere it has never
    been, which is worse than a nine-point scan.
    """
    points: list[ScanPoint] = []
    for label, case_name in labelled_cases:
        case = cases[case_name]
        run_dir = Path.cwd() / case.name
        if not run_dir.is_dir():
            print(f"  {case_name}: no such folder {run_dir}, skipped")
            continue
        paths = RunPaths.detect(run_dir)

        def _value(name: str) -> float | None:
            ctx = _quantity_context(
                case, paths, name, comparison=comparison, **context_kwargs,
            )
            return quantity(name).extract(ctx)

        def _error(name: str | None) -> float | None:
            if not name or quantity(name).error is None:
                return None
            ctx = _quantity_context(
                case, paths, name, comparison=comparison, **context_kwargs,
            )
            return quantity(name).error(ctx)

        x = _value(x_quantity)
        y = _value(y_quantity)
        c = _value(c_quantity) if c_quantity else None

        missing = [
            name for name, value in (
                (x_quantity, x), (y_quantity, y), (c_quantity, c),
            )
            if name and value is None
        ]
        if missing:
            print(f"  {case_name}: dropped from the scan map (missing {missing})")
            continue

        x_err, y_err = _error(x_quantity), _error(y_quantity)

        def shown(name, value, err=None):
            return f"{name}={value:.3g}" + (f" ± {err:.2g}" if err is not None else "")

        summary = f"{shown(x_quantity, x, x_err)}, {shown(y_quantity, y, y_err)}"
        if c_quantity:
            summary += f", {shown(c_quantity, c)}"
        print(f"  {case_name}: {summary}")
        points.append(ScanPoint(x=x, y=y, c=c, label=label, x_err=x_err, y_err=y_err))
    return points


def _compare_scan_map(
    comparison: Comparison,
    cases: dict[str, Case],
    *,
    x_quantity: str | None,
    y_quantity: str | None,
    c_quantity: str | None,
    encoding: str | None,
    log_x_choice: str,
    log_y_choice: str,
    log_c_choice: str,
    edge_q_psi_n: float | None,
    equilibrium_step: int | None,
    annotate: bool,
    theta_target_psi: float | None,
    theta_bins: int | None,
    theta_psi_range: tuple[float, float] | None,
    theta_wetted_threshold: float | None,
    delta_b_mode: tuple[int, int] | None,
    dpi: int | None,
    steps: list[int] | str | None,
    n_workers: int,
    dataset_names: list[str] | None,
    explicit: bool,
    si: bool = False,
) -> None:
    """One point per member run, x and y each a named per-run scalar
    (ashen.quantities), a third encoded as point colour or ring size.

    Deliberately NOT built on _compare_scan_vs_x: that helper's whole job is
    resolving x_values, which a scan map does not have (x comes from the
    run itself). What the two do share -- dataset selection -- is
    _chosen_datasets, called by both.

    Needs no x_values and no x_label: axis labels default to each chosen
    quantity's own Quantity.label, so the figure is self-describing with
    zero configuration beyond naming the quantities.
    """
    x_name = _first_not_none(x_quantity, comparison.x_quantity or None)
    y_name = _first_not_none(y_quantity, comparison.y_quantity or None)
    if not x_name or not y_name:
        if explicit:
            print(
                f"  comparison {comparison.name!r} has no x_quantity/y_quantity "
                "configured; scan_map needs both, skipped"
            )
        return
    c_name = _first_not_none(c_quantity, comparison.c_quantity or None)

    encode = _first_not_none(encoding, comparison.map_encoding)
    resolved_annotate = annotate or comparison.map_annotate

    x_q, y_q = quantity(x_name), quantity(y_name)
    c_q = quantity(c_name) if c_name else None

    log_x = _resolve_log(log_x_choice, comparison.log_x, x_q.log_scale)
    log_y = _resolve_log(log_y_choice, comparison.log_y, y_q.log_scale)
    log_c = _resolve_log(log_c_choice, comparison.log_c, c_q.log_scale if c_q else False)

    si = si or comparison.si
    xlabel = comparison.x_label or x_q.label_for(si)
    ylabel = comparison.y_label or y_q.label_for(si)
    clabel = comparison.c_label or (c_q.label_for(si) if c_q else "")

    out_dir = Path.cwd() / "figures"
    out_stem = f"{comparison.name}_scan_map_{y_name}_vs_{x_name}"
    if c_name:
        out_stem += f"_{c_name}"
    kwargs = _dpi_kwargs(dpi)

    context_kwargs = dict(
        cli_steps=steps, n_workers=n_workers, edge_q_psi_n=edge_q_psi_n,
        equilibrium_step=equilibrium_step, theta_target_psi=theta_target_psi,
        theta_bins=theta_bins, theta_psi_range=theta_psi_range,
        theta_wetted_threshold=theta_wetted_threshold, delta_b_mode=delta_b_mode,
        si=si,
    )

    if comparison.datasets:
        chosen = _chosen_datasets(comparison, dataset_names)
        if chosen is None:
            return

        series: list[tuple[str, list[ScanPoint]]] = []
        colors: list[str | None] = []
        markers: list[str | None] = []
        for ds_name, ds in chosen.items():
            if encode == "size" and ds.marker is not None:
                print(
                    f"  dataset {ds_name!r}: marker is ignored under "
                    "map_encoding='size' (colour tells datasets apart there)"
                )
            if encode == "color" and ds.color is not None and c_name:
                print(
                    f"  dataset {ds_name!r}: color is ignored under "
                    "map_encoding='color' (marker tells datasets apart there)"
                )
            points = _scan_points(
                ds.labelled_cases(), cases, comparison,
                x_quantity=x_name, y_quantity=y_name, c_quantity=c_name,
                **context_kwargs,
            )
            if not points:
                continue
            series.append((ds.series_label, points))
            colors.append(ds.color)
            markers.append(ds.marker)

        if not series:
            return
        out = plot_scan_map_datasets(
            series, out_dir / f"{out_stem}.png", encode=encode,
            xlabel=xlabel, ylabel=ylabel, clabel=clabel,
            log_x=log_x, log_y=log_y, log_c=log_c,
            colors=colors, markers=markers, annotate=resolved_annotate,
            **kwargs,
        )
        print(f"  {out}")
        return

    points = _scan_points(
        comparison.labelled_cases(), cases, comparison,
        x_quantity=x_name, y_quantity=y_name, c_quantity=c_name,
        **context_kwargs,
    )
    if not points:
        return
    out = plot_scan_map(
        points, out_dir / f"{out_stem}.png", encode=encode,
        xlabel=xlabel, ylabel=ylabel, clabel=clabel,
        log_x=log_x, log_y=log_y, log_c=log_c, annotate=resolved_annotate,
        **kwargs,
    )
    print(f"  {out}")


def _resolve_n_workers(args) -> int:
    """--n-workers if given, else site.toml's [diagnostics] n_workers if
    explicitly set, else 1 (serial).

    Unlike cli/analyse.py's _resolve_parallelism, an unset [diagnostics]
    (or no site.toml) does NOT derive a worker count from core count --
    rendering a handful of PNGs is cheap enough that auto-parallelising by
    default would spawn processes for no measurable benefit.
    """
    if args.n_workers is not None:
        return max(1, args.n_workers)
    try:
        diagnostics = load_site(args.site).diagnostics
    except SiteConfigError:
        return 1
    return max(1, diagnostics.n_workers) if diagnostics.n_workers else 1


def _resolve_gather_workers(args) -> int:
    """Steps gathered at once by plot's on-demand top-ups (_ensure_zero_d,
    _ensure_qprofile): resolved as analyse resolves its own -- --n-workers,
    else site.toml's [diagnostics] n_workers, else derived from the core
    count (config.Diagnostics.resolve) -- since each is a jorek2_postproc
    call per step, which is what analyse fans out. Poincare rendering keeps
    _resolve_n_workers' serial default."""
    from ashen.config import Diagnostics

    try:
        diagnostics = load_site(args.site).diagnostics
    except SiteConfigError:
        diagnostics = Diagnostics()
    if args.n_workers is not None:
        diagnostics = Diagnostics(
            n_workers=max(1, args.n_workers), omp_threads=diagnostics.omp_threads,
        )
    return diagnostics.resolve()[0]


def _run_case(
    case: Case,
    *,
    diags: list[str],
    steps: list[int] | str | None,
    log: bool,
    smooth: bool,
    dpi: int | None,
    n_workers: int = 1,
    render_workers: int = 1,
    psi_range: tuple[float, float] | None = None,
    four_log: bool = True,
    four_radial_log: bool = False,
    four_radial_quantity: str | None = None,
    theta_target_psi: float | None = None,
    theta_bins: int | None = None,
    theta_psi_range: tuple[float, float] | None = None,
    theta_wetted_threshold: float | None = None,
    n_cols: int | None = None,
    point_size: float | None = None,
    mark_rational: bool = False,
    profile_cmap: str | None = None,
    animate: bool = False,
    explicit_diags: bool = False,
    exit_psi_n: float | None = None,
    wetted_counts: bool = False,
    ptrace_exit_bins: int | None = None,
    ptrace_wetted_cmap: str | None = None,
    ptrace_wetted_profiles: bool | None = None,
    ptrace_wetted_empty_color: str | None = None,
    ptrace_wetted_cmap_range: list[float] | None = None,
    nre_contours: bool = True,
) -> None:
    run_dir = Path.cwd() / case.name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"case {case.name!r}: no such folder {run_dir}")
    paths = RunPaths.detect(run_dir)

    # --step (CLI) outranks everything below it in the default -> case ->
    # case+diag tree -- an explicit runtime request wins over any configured
    # override. Absent that, each diag falls back to its own steps_for(diag)
    # override (a [cases.NAME.<diag>] table) before the case's plain steps.
    # --step all with nothing cached for a diag skips it rather than drawing
    # an empty figure.
    step_lists = {
        diag: _diag_steps(steps, case, paths, diag)
        for diag in diags if diag in CACHED_STEP_DIAGS
    }
    if steps == ALL_STEPS:
        diags = [d for d in diags if d not in step_lists or step_lists[d]]

    if "poincare" in diags:
        _plot_poincare(
            case, paths, step_lists["poincare"], dpi=dpi,
            n_workers=render_workers, point_size=point_size,
        )
    if "connection_length" in diags:
        # --psi-range (if given) further bounds-filters whichever list is
        # already in effect (case.lc_psi_n_in, or case.psi_n_in if unset).
        # connection_length's own steps only select which already-gathered
        # poincare steps to plot (same "no interpolation" rule lc_psi_n_in
        # already has) -- it never gathers new data on its own.
        _plot_connection_length(
            case, paths, step_lists["connection_length"],
            log=log, smooth=smooth, dpi=dpi, psi_range=psi_range, n_workers=n_workers,
        )
    if "lc_theta" in diags:
        _plot_lc_theta(
            case, paths, step_lists["lc_theta"],
            log=log, dpi=dpi, psi_range=psi_range, n_workers=n_workers,
            nre_contours=nre_contours,
        )
    if "edge_connection" in diags:
        _plot_edge_connection(
            case, paths, step_lists["edge_connection"],
            log=log, dpi=dpi, psi_range=psi_range, n_workers=n_workers,
        )
    if "edge_theta" in diags:
        _plot_edge_theta(
            case, paths, step_lists["edge_theta"],
            log=log, dpi=dpi, psi_range=psi_range, n_workers=n_workers,
            nre_contours=nre_contours,
        )
    if "lc_nre" in diags:
        _plot_lc_nre(
            case, paths, step_lists["lc_nre"],
            log=log, smooth=smooth, dpi=dpi, psi_range=psi_range, n_workers=n_workers,
        )
    if "four" in diags:
        _plot_four_modes(
            case, paths, step_lists["four"], log=four_log, dpi=dpi,
            n_workers=n_workers, radial_log=four_radial_log,
            radial_quantity=four_radial_quantity,
        )
    if "re_current" in diags:
        _plot_re_current(
            case, paths, step_lists["re_current"], dpi=dpi, n_workers=n_workers,
            explicit=explicit_diags,
        )
    if "profiles" in diags:
        _plot_profiles(
            case, paths, step_lists["profiles"], dpi=dpi, n_workers=n_workers,
            mark_rational=mark_rational or case.mark_rational, cmap=profile_cmap,
            animate=animate or case.animate,
        )
    if "theta_hist" in diags:
        _plot_theta_hist(
            case, paths, step_lists["theta_hist"],
            target_psi=theta_target_psi, bins=theta_bins, psi_range=theta_psi_range,
            n_cols=n_cols, dpi=dpi,
        )
    if "wetted_fraction" in diags:
        _plot_wetted_fraction(
            case, paths, step_lists["wetted_fraction"],
            target_psi=theta_target_psi, bins=theta_bins, psi_range=theta_psi_range,
            threshold=theta_wetted_threshold, dpi=dpi,
        )
    if "particles" in diags:
        # Snapshots are times the tracer chose, not restart steps: --step
        # and [cases.NAME.particles] steps don't apply.
        _plot_particles(
            case, paths, dpi=dpi, n_cols=n_cols, animate=animate or case.animate,
            explicit=explicit_diags, point_size=point_size, n_workers=n_workers,
        )
    if "particle_exits" in diags:
        _plot_particle_exits(
            case, paths, dpi=dpi, psi_n=exit_psi_n, explicit=explicit_diags,
            bins=ptrace_exit_bins,
            animate=animate or case.animate,
        )
    if "particle_wetted" in diags:
        _plot_particle_wetted(case, paths, dpi=dpi, explicit=explicit_diags,
                              counts=wetted_counts or case.ptrace_wetted_counts,
                              cmap=ptrace_wetted_cmap or case.ptrace_wetted_cmap,
                              profiles=case.ptrace_wetted_profiles if ptrace_wetted_profiles is None
                              else ptrace_wetted_profiles,
                              empty_color=ptrace_wetted_empty_color
                              or case.ptrace_wetted_empty_color,
                              cmap_range=ptrace_wetted_cmap_range
                              or case.ptrace_wetted_cmap_range)
    if "particle_loss" in diags:
        _plot_particle_loss(case, paths, dpi=dpi, psi_n=exit_psi_n, explicit=explicit_diags)
    comparison_only = [d for d in diags if d in COMPARISON_ONLY_DIAGS]
    if comparison_only and explicit_diags:
        # Gated on explicit_diags: a bare `plot --case X` (no --diag) asks
        # for every DIAG_CHOICES entry by default, which would otherwise
        # print this on *every* per-case invocation once scan_map joined
        # DIAG_CHOICES -- it didn't ask for scan_map, it got it by default.
        print(f"  diag(s) {comparison_only} are comparison-only (use --compare), skipped")


#: The last diagnostics file _read_diag read: (its path, size and mtime), history.
_LAST_DIAG: list = []


def _read_diag(path: Path):
    """read_particle_diag, once per file for all the particle diags of a
    case: the history is kept until another file is asked for, or this one
    changes on disk (size or modification time). Its arrays are made
    read-only, so no diag can change what the next one sees."""
    stat = path.stat()
    key = (path.resolve(), stat.st_size, stat.st_mtime_ns)
    if _LAST_DIAG and _LAST_DIAG[0] == key:
        return _LAST_DIAG[1]
    _LAST_DIAG.clear()                  # let the old one go before reading
    history = read_particle_diag(path)
    for name in ("time", "psi_n", "R", "Z", "phi", "theta", "lost"):
        array = getattr(history, name)
        if array is not None:
            array.flags.writeable = False
    _LAST_DIAG[:] = [key, history]
    return history


def _original_boundary(case: Case, paths: RunPaths, *, diag: str = "particles"):
    """The plasma boundary before extend_bnd (original_bnd.dat, written by
    run_jorek), or None -- with a note -- when there isn't one."""
    path = paths.run_dir / "original_bnd.dat"
    if not path.is_file():
        print(f"  {diag}: no {path.name} (the run was not prepared with "
              "extend_bnd), original boundary not used")
        return None
    return load_two_col_data(path)


#: How far past the plasma boundary's bounding box the particle plots look:
#: further for a run whose grid was extended beyond it (extend_bnd).
PARTICLES_MARGIN_EXTENDED = 0.25
PARTICLES_MARGIN = 0.10


def _particles_view(case: Case, paths: RunPaths):
    """The R and Z limits of `--diag particles`: the plasma boundary's
    bounding box, grown about its centre by 25 % for a run prepared with
    extend_bnd (the boundary is original_bnd.dat; the grid reaches beyond
    it) and by 10 % otherwise (the boundary is in_bnd's, else the
    namelist's). So a few particles far away don't shrink the plasma to a
    dot; they are simply off the plot. None, with a note, without a boundary
    -- the plot then fits everything drawn."""
    original = paths.run_dir / "original_bnd.dat"
    if original.is_file():
        return boundary_view(load_two_col_data(original), PARTICLES_MARGIN_EXTENDED)
    for source in (paths.in_bnd, paths.run_dir / case.namelist):
        if source.is_file():
            points = read_boundary_points(source)
            if len(points) >= 3:
                return boundary_view(np.array(points), PARTICLES_MARGIN)
    print("  particles: no plasma boundary (original_bnd.dat, in_bnd or the namelist's) "
          "to frame the plot on; fitted to everything drawn")
    return None


#: ptrace_gc's restart table in ptrace.log: "ptrace_gc: restart step N at t = T s".
_LOGGED_RESTART = re.compile(r"ptrace_gc: restart step (\d+) at t =\s*(\S+) s")


def _logged_restart_times(folder: Path) -> dict[int, float]:
    """{step: time [s]} of the restarts a trace was given, from ptrace_gc's
    table in ptrace.log -- written when it starts, so there for a trace
    that never finished too. Empty without a log or a table."""
    times: dict[int, float] = {}
    log = folder / LOG_FILE
    if log.is_file():
        for match in _LOGGED_RESTART.finditer(log.read_text(encoding="utf-8", errors="replace")):
            try:
                times.setdefault(int(match.group(1)), float(match.group(2)))
            except ValueError:
                continue
    return times


#: ptrace_gc's log lines when it ends a trace itself, and what to call each.
_EARLY_STOPS = (
    ("ptrace_gc: NOTE: losses stalled -- stopped", "losses stalled"),
    ("ptrace_gc: NOTE: every marker is off the grid -- stopped", "every marker off the grid"),
)

#: t_span as ashen wrote it into a trace's settings file.
_WRITTEN_T_SPAN = re.compile(r"^\s*t_span\s*=\s*([^\s,!]+)", re.MULTILINE)


def _unfinished_trace(
    case: Case, folder: Path, window, history, *, diag: str, end_label: str | None = None,
):
    """For a trace that stopped before its end -- still running, out of
    time, killed -- the plots draw what was traced, and say so: a note for
    the captions, and how far it got as a fraction of start..end; printed
    too, with any row the trace was cut off while writing. (None, None) for
    one that got there, or whose end is not known.

    The end is ptrace_end_step's time; without one, the last restart the
    trace was given (ptrace.log), unless it traced a t_span instead.
    end_label names window's end when that is some other step's time
    (particle_wetted's ptrace_wetted_end_step).
    """
    if history.dropped_rows:
        print(f"  {diag}: the last {history.dropped_rows} row(s) of {history.path.name} were "
              "cut off mid-write (the trace was stopped while writing) and are left out")
    if window is None or history.time.size == 0:
        return None, None
    t_min, t_max = window
    to = end_label or f"ptrace_end_step {case.ptrace_end_step}"
    if t_max is None:
        settings = folder / SETTINGS_FILE
        match = _WRITTEN_T_SPAN.search(settings.read_text(encoding="utf-8", errors="replace")) \
            if settings.is_file() else None
        try:
            t_span = float(match.group(1).lower().replace("d", "e")) if match else 0.0
        except ValueError:
            t_span = 0.0
        logged = _logged_restart_times(folder)
        if t_span > 0 or not logged:
            return None, None
        step, t_max = max(logged.items(), key=lambda item: item[1])
        to = f"the last restart, step {step}"
    last = float(history.time[-1])
    spacing = last - float(history.time[-2]) if history.time.size > 1 else 0.0
    if not t_max > t_min or t_max - last <= spacing * 1.01 + abs(t_max) * 1e-6:
        return None, None
    fraction = (last - t_min) / (t_max - t_min)
    # ptrace_gc stopping itself (its early-stop rules) is a trace that is
    # done, not one that broke off: say which.
    log = folder / LOG_FILE
    text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
    why = next((reason for marker, reason in _EARLY_STOPS if marker in text), None)
    if why is not None:
        note = f"stopped early, {why}: {100 * fraction:.3g} % of the way to {to}"
        print(f"  {diag}: the tracer stopped itself at t = {last * 1e3:.6g} ms, "
              f"{100 * fraction:.3g} % of the way to {to} (t = {t_max * 1e3:.6g} ms): {why}")
    else:
        note = f"trace unfinished: {100 * fraction:.3g} % of the way to {to}"
        print(f"  {diag}: the trace stops at t = {last * 1e3:.6g} ms, {100 * fraction:.3g} % of "
              f"the way to {to} (t = {t_max * 1e3:.6g} ms) -- plotting what was traced")
    return note, fraction


def _restart_times(paths: RunPaths, folder: Path, steps) -> dict[int, float]:
    """{step: time [s]} for those of steps whose time is known: from
    ptrace_gc's restart table in ptrace.log, else an existing zeroD cache
    (never gathered here: that would run JOREK's tools)."""
    times = _logged_restart_times(folder)
    for step in steps:
        if step not in times and zero_d_is_usable(paths.zero_d(step)):
            try:
                times[step] = float(read_zeroD(paths.zero_d(step))["Time"])
            except (OSError, KeyError, ValueError):
                pass
    return {step: times[step] for step in steps if step in times}


def _wetted_window(case: Case, paths: RunPaths, folder: Path, window):
    """window (_traced_window's) with its end moved to the time of the
    case's ptrace_wetted_end_step: (window, note, suffix, end label for
    _unfinished_trace). Without the key, window unchanged and no note.
    None, with a message, when the cut can't be made as asked -- the
    figure is skipped rather than drawn over a different span."""
    end_step = case.ptrace_wetted_end_step
    if end_step is None:
        return window, None, "", None
    if window is None:
        print(f"  particle_wetted: ptrace_wetted_end_step {end_step} is set but the "
              "trace's window is unknown (above); skipped")
        return None
    t_min, t_max = window
    t_end = _restart_times(paths, folder, [end_step]).get(end_step)
    if t_end is None:
        print(f"  particle_wetted: no time for ptrace_wetted_end_step {end_step} in "
              f"{LOG_FILE} or the zeroD cache (analyse --diag zerod gathers it); skipped")
        return None
    tol = 1e-9
    if t_end <= t_min + abs(t_min) * tol:
        print(f"  particle_wetted: ptrace_wetted_end_step {end_step} (t = {t_end * 1e3:.6g} ms) "
              f"is not after the trace's start (t = {t_min * 1e3:.6g} ms); skipped")
        return None
    if t_max is not None and t_end > t_max + abs(t_max) * tol:
        print(f"  particle_wetted: ptrace_wetted_end_step {end_step} (t = {t_end * 1e3:.6g} ms) "
              f"is past ptrace_end_step {case.ptrace_end_step} (t = {t_max * 1e3:.6g} ms); "
              "the wetted area counts only the traced window; skipped")
        return None
    note = f"hits up to step {end_step}, t = {t_end * 1e3:.6g} ms (ptrace_wetted_end_step)"
    print(f"  particle_wetted: {note}")
    return (t_min, t_end), note, f"_end{end_step}", f"ptrace_wetted_end_step {end_step}"


def _traced_window(
    case: Case, paths: RunPaths, folder: Path, *, diag: str,
) -> tuple[float, float | None] | None:
    """The times [s] of ptrace_start_step and ptrace_end_step (None without
    one), which the particle plots are clipped to -- a trace can run past
    ptrace_end_step (t_span, hold_last_field). From ptrace_gc's restart
    table in ptrace.log, else an existing zeroD cache; None, with a note,
    when neither has them (not gathered: that would run JOREK's tools).
    A case without ptrace_start_step starts at traced_start's step."""
    start = traced_start(case, paths.run_dir)
    if start is None:
        print(f"  {diag}: the run has no restarts; not clipped to "
              "ptrace_start_step..ptrace_end_step")
        return None
    wanted = [start]
    if case.ptrace_end_step is not None:
        wanted.append(case.ptrace_end_step)
    times = _restart_times(paths, folder, wanted)
    missing = [step for step in wanted if step not in times]
    if missing:
        print(f"  {diag}: no time for step(s) {missing} in {LOG_FILE} or the zeroD cache; "
              "not clipped to ptrace_start_step..ptrace_end_step")
        return None
    return times[start], times.get(case.ptrace_end_step)


def _clip_snapshots(snapshots, window, *, diag: str):
    """The snapshots inside window (see _traced_window), saying how many
    were left out."""
    if window is None:
        return snapshots
    t_min, t_max = window
    tol = 1e-9
    kept = [
        snap for snap in snapshots
        if snap.time >= t_min - abs(t_min) * tol
        and (t_max is None or snap.time <= t_max + abs(t_max) * tol)
    ]
    if len(kept) < len(snapshots):
        print(f"  {diag}: {len(snapshots) - len(kept)} snapshot(s) outside "
              f"ptrace_start_step..ptrace_end_step left out")
    return kept


def _boundary_exits(case: Case, folder: Path, snapshots, boundary, window=None):
    """When each particle first left boundary, from the program's
    diagnostics file when it has one for the same particles -- every
    diag_step, finer than the snapshots -- else None, for particle_panels
    to judge from the snapshots."""
    diag = find_diag_file(folder)
    if diag is None:
        print("  particles: boundary exits judged from the snapshots only "
              "(no diagnostics file), as fine as their spacing")
        return None
    try:
        history = _read_diag(diag)
    except ParticleFileError as exc:
        print(f"  particles: boundary exits judged from the snapshots only ({exc})")
        return None
    if history.n != snapshots[0].n:
        print(f"  particles: {diag.name} has {history.n} particles, the snapshots "
              f"{snapshots[0].n}; boundary exits judged from the snapshots only")
        return None
    if window is not None:
        history = history.within(*window)
    return exits_from_history(history, boundary)


def _poincare_overlays(
    case: Case, paths: RunPaths, snapshots, *, point_size: float | None, n_workers: int,
) -> list[PoincareOverlay | None] | None:
    """The Poincare punctures to draw under each snapshot: those cached
    (`analyse --diag poincare`) at the traced restart closest to it in time
    -- the step in a ptrace_gc snapshot's name when that step is cached,
    else the nearest cached step by the zeroD time. Lines are picked by
    case.ptrace_poincare_psi_n and cut to ptrace_poincare_n_turns. None, with
    a note, when no traced step has a cache."""
    start, end = traced_start(case, paths.run_dir), case.ptrace_end_step
    if start is None:
        print("  particles: the run has no restarts, so no Poincare cache to draw under")
        return None
    cached = sorted(
        step for step in (
            int(match.group(1)) for match in (
                re.match(r"poinc_s(\d+)\.h5$", f.name)
                for f in paths.poinc_dir.glob("poinc_s*.h5")
            ) if match
        )
        if step >= start and (end is None or step <= end)
    ) if paths.poinc_dir.is_dir() else []
    if not cached:
        span = f"{start}..{end}" if end is not None else f"{start} on"
        print(f"  particles: no Poincare cache for the traced steps ({span}); put "
              f"step {start} in the case's poincare steps and run `analyse --case "
              f"{case.name} --diag poincare` first. Drawing particles only")
        return None

    def step_for(snapshot) -> int | None:
        named = named_step(snapshot.path)
        return named if named in cached else None

    chosen = [step_for(snap) for snap in snapshots]
    if any(step is None for step in chosen):
        times = _read_true_times(case, paths, cached, n_workers=n_workers)
        if times is None:
            print(f"  particles: no zeroD times for the cached Poincare steps; "
                  f"drawing step {cached[0]}'s under every snapshot without one in its name")
            chosen = [step if step is not None else cached[0] for step in chosen]
        else:
            chosen = [
                step if step is not None
                else cached[int(np.argmin([abs(t - snap.time) for t in times]))]
                for step, snap in zip(chosen, snapshots)
            ]

    real_psi_edge = read_float(paths.real_psi_edge) if paths.real_psi_edge.is_file() else 1.0
    targets = (
        None if case.ptrace_poincare_psi_n is None
        else [p * real_psi_edge for p in case.ptrace_poincare_psi_n]
    )
    s = case.poincare_point_size if point_size is None else point_size
    by_step: dict[int, PoincareOverlay] = {}
    for step in sorted(set(chosen)):
        records, missing = select_lines(
            read_step(paths, step), targets, case.ptrace_poincare_n_turns,
        )
        if missing:
            have = sorted({round(key.psi_n / real_psi_edge, 6) for key in read_step(paths, step)})
            print(f"  particles: step {step}'s Poincare cache has no line at psi_n "
                  f"{[round(p / real_psi_edge, 6) for p in missing]} (it has {have})")
        by_step[step] = PoincareOverlay(step=step, records=records, s=s)
    return [by_step[step] for step in chosen]


def _note_other_traces(case: Case, paths: RunPaths, *, diag: str) -> None:
    """When the case's current settings have no trace yet, say what is
    there instead: its traces at another energy or marker count, and one
    from before traces were kept apart, loose in the folder above."""
    folder = ptrace_dir(case, paths.run_dir)
    others = other_traces(case, paths.run_dir)
    if others:
        print(f"  {diag}: this case has traces for {', '.join(others)}; the plots read the "
              "one matching its ptrace_E_kin_eV and ptrace_n_markers")
    if ptrace_label(case) is not None and find_diag_file(folder.parent) is not None:
        print(f"  {diag}: {folder.parent} holds a trace from before they were kept per "
              f"energy and marker count; to plot it, move its files into {folder.name}/")


def _plot_particles(
    case: Case, paths: RunPaths, *, dpi: int | None, n_cols: int | None,
    animate: bool, explicit: bool, point_size: float | None = None, n_workers: int = 1,
) -> None:
    """Particle positions on R-Z, from the particle files in the case's
    ptrace folder (bin/ptrace): the last one as particles.png, over the
    first in grey; under --animate also every one of them, a frame each, as
    particles.gif. Over the Poincare punctures under ptrace_poincare, and
    with the pre-extension boundary under ptrace_original_boundary. Written
    next to the data."""
    if case.ptrace_exe is None:
        # A default (no --diag) run asks every case for every diag; one
        # that doesn't trace has nothing to say here.
        if explicit:
            print("  particles: case sets no ptrace_exe, skipped")
        return
    folder = ptrace_dir(case, paths.run_dir)
    snapshots = find_snapshots(folder) if folder.is_dir() else []
    if not snapshots:
        print(f"  particles: no part_restart*.h5 in {folder} (run bin/ptrace first), skipped")
        _note_other_traces(case, paths, diag="particles")
        return
    window = _traced_window(case, paths, folder, diag="particles")
    snapshots = _clip_snapshots(snapshots, window, diag="particles")
    if not snapshots:
        print("  particles: no snapshot within ptrace_start_step..ptrace_end_step, skipped")
        return

    boundary = _original_boundary(case, paths) if case.ptrace_original_boundary else None
    exits = (
        _boundary_exits(case, folder, snapshots, boundary, window)
        if boundary is not None else None
    )
    poincare = None
    if case.ptrace_poincare:
        # Only the frames that get drawn need their punctures read.
        drawn = snapshots if animate else snapshots[-1:]
        overlays = _poincare_overlays(
            case, paths, drawn, point_size=point_size, n_workers=n_workers,
        )
        if overlays is not None:
            poincare = [None] * (len(snapshots) - len(drawn)) + list(overlays)
    panels = particle_panels(
        snapshots, boundary=boundary, exits=exits, poincare=poincare,
        color=case.ptrace_particle_color,
    )
    kwargs = _dpi_kwargs(dpi)
    kwargs["view"] = _particles_view(case, paths)
    kwargs["caption"] = particle_caption(
        snapshots, boundary=boundary is not None, poincare=poincare is not None,
        color=case.ptrace_particle_color,
    )
    # The picture is where the particles ended up; how they got there is
    # the animation. Still judged over every snapshot: a particle that left
    # the boundary earlier is drawn where it left.
    out = plot_rz_panels(
        panels[-1:], folder / "particles.png", figsize_per_panel=(5.0, 5.6), **kwargs,
    )
    print(f"  particles: the last of {len(snapshots)} snapshot(s) -> {out}")
    if len(snapshots) == 1:
        print(
            "  particles: only one snapshot -- the program writes one every "
            "write_step (re_gc) or snapshot_step (ptrace_gc), which may be longer than its run"
        )
    if animate:
        # No caption on the animation: the frames speak for themselves.
        gif = animate_rz_panels(
            panels, folder / "particles.gif",
            **{k: v for k, v in kwargs.items() if k != "caption"},
        )
        if gif is None:
            print("  particles: fewer than two snapshots, no animation written")
        else:
            print(f"  particles: {gif}")


def _log_axis(paths: RunPaths) -> tuple[float, float] | None:
    """The magnetic axis (R, Z) the run's log gives first, or None."""
    try:
        return (
            extract_from_file(paths.log, "R_axis", occurrence=1),
            extract_from_file(paths.log, "Z_axis", occurrence=1),
        )
    except LogfileError:
        return None


def _initial_psi_selection(case: Case, history, *, diag: str):
    """The history cut to the markers that started inside the case's
    ptrace_initial_psi_n_range, with a note for the captions and a suffix
    for the file names -- so a range's figures sit beside the all-marker
    ones instead of replacing them. (history, None, "") without a range;
    None, with a message, when no marker started inside it."""
    start = history.psi_n[0] if history.time.size else np.array([])
    selection = _initial_psi_mask(case, start, history.n, diag=diag)
    if selection is None:
        return None
    mask, note, suffix = selection
    return (history if mask is None else history.select(mask)), note, suffix


def _initial_psi_mask(case: Case, start: np.ndarray, n: int, *, diag: str):
    """_initial_psi_selection on the n markers' psi_n at the first
    diagnostics time (start; empty without one): (mask, note, suffix), the
    mask None for every marker; None, with a message, for none."""
    span = case.ptrace_initial_psi_n_range
    if span is None:
        return None, None, ""
    low, high = span
    if not start.size:
        # No first time to judge by: every marker, as starting_within does.
        mask, chosen = None, n
    else:
        mask = (start >= low) & (start <= high)
        chosen = int(np.count_nonzero(mask))
    if chosen == 0:
        have = (f"; they start at psi_n {float(np.nanmin(start)):.3g} to "
                f"{float(np.nanmax(start)):.3g}" if start.size else "")
        print(f"  {diag}: none of {n} markers start with psi_n in "
              f"{low:g}..{high:g} (ptrace_initial_psi_n_range){have}, skipped")
        return None
    note = (f"markers starting at psi_n {low:g} to {high:g}: "
            f"{chosen} of {n}")
    return mask, note, f"_psi{low:g}-{high:g}"


@dataclasses.dataclass(frozen=True)
class _ExitsDone:
    """A case's particle_exits angles and what the figures say about them."""

    result: object        # ashen.diagnostics.particle_exits.ExitResult
    caption: str
    folder: Path
    suffix: str
    history: object       # the windowed, selected ParticleHistory
    psi_n: float


def _particle_exits_result(
    case: Case, paths: RunPaths, *, psi_n: float | None, explicit: bool,
) -> _ExitsDone | None:
    """Where each traced particle of the case first goes past psi_n (or the
    case's ptrace_exit_psi_n), as the per-case figure and --compare both draw
    it. None, with the reason printed, when there is nothing to draw."""
    if case.ptrace_exe is None:
        if explicit:
            print("  particle_exits: case sets no ptrace_exe, skipped")
        return
    folder = ptrace_dir(case, paths.run_dir)
    diag = find_diag_file(folder)
    if diag is None:
        print(f"  particle_exits: no particle diagnostics file ({', '.join(DIAG_FILES)}) "
              f"in {folder} (run bin/ptrace first), skipped")
        _note_other_traces(case, paths, diag="particle_exits")
        return

    threshold = case.ptrace_exit_psi_n if psi_n is None else psi_n
    history = _read_diag(diag)
    window = _traced_window(case, paths, folder, diag="particle_exits")
    if window is not None:
        n_times = history.time.size
        history = history.within(*window)
        if history.time.size < n_times:
            print(f"  particle_exits: {n_times - history.time.size} diagnostics time(s) outside "
                  "ptrace_start_step..ptrace_end_step left out")
    unfinished, _ = _unfinished_trace(case, folder, window, history, diag="particle_exits")
    selection = _initial_psi_selection(case, history, diag="particle_exits")
    if selection is None:
        return
    history, selected, suffix = selection
    axis = None
    if history.theta is None:
        axis = _log_axis(paths)
        if axis is None:
            print(f"  particle_exits: {diag.name} has no theta and {paths.log} gives no "
                  "R_axis/Z_axis to compute it from, skipped (a rebuilt ptrace_gc writes theta)")
            return
        print(f"  particle_exits: {diag.name} has no theta; computing it about the "
              f"logged axis (R, Z) = ({axis[0]:.4g}, {axis[1]:.4g}) m")
    boundary = (
        _original_boundary(case, paths, diag="particle_exits")
        if case.ptrace_original_boundary else None
    )
    result = exit_angles(history, psi_n=threshold, axis=axis, boundary=boundary)
    caption = exit_caption(result, psi_n=threshold, boundary=boundary is not None)
    for note in (selected, unfinished):
        if note:
            caption += f"\n{note}"
    return _ExitsDone(result=result, caption=caption, folder=folder, suffix=suffix,
                      history=history, psi_n=threshold)


def _plot_particle_exits(
    case: Case, paths: RunPaths, *, dpi: int | None, psi_n: float | None, explicit: bool,
    animate: bool = False, bins: int | None = None,
) -> None:
    """Histograms of the poloidal and toroidal angle where each traced
    particle first goes past psi_n (or leaves the grid), from the program's
    diagnostics file. Written into the ptrace folder as particle_exits.png,
    and under --animate as particle_exits.gif, filling in over the trace.
    bins (--ptrace-exit-bins) overrides the case's ptrace_exit_bins."""
    done = _particle_exits_result(case, paths, psi_n=psi_n, explicit=explicit)
    if done is None:
        return
    result, caption, folder, suffix, history = (
        done.result, done.caption, done.folder, done.suffix, done.history)
    n_bins = case.ptrace_exit_bins if bins is None else bins
    out = plot_exit_histograms(
        result, folder / f"particle_exits{suffix}.png", bins=n_bins,
        caption=caption, **_dpi_kwargs(dpi),
    )
    print(f"  particle_exits: {caption.replace(chr(10), '; ')} -> {out}")
    if animate:
        gif = animate_exit_histograms(
            result, folder / f"particle_exits{suffix}.gif", bins=n_bins,
            t_range=(float(history.time[0]), float(history.time[-1])) if history.time.size
            else (0.0, 0.0),
            caption=caption, **_dpi_kwargs(dpi),
        )
        if gif is None:
            print("  particle_exits: no exits, or a trace with no time span -- no animation written")
        else:
            print(f"  particle_exits: {gif}")


def _plot_particle_loss(
    case: Case, paths: RunPaths, *, dpi: int | None, psi_n: float | None, explicit: bool,
) -> None:
    """The connection-length map's layout with particle loss as its colour:
    time against the psi_n the traced particles started at, coloured by the
    fraction of them that has left -- by particle_exits' rule (past psi_n,
    outside the original boundary under ptrace_original_boundary, or off
    the grid). Written into the ptrace folder as particle_loss.png."""
    if case.ptrace_exe is None:
        if explicit:
            print("  particle_loss: case sets no ptrace_exe, skipped")
        return
    folder = ptrace_dir(case, paths.run_dir)
    diag = find_diag_file(folder)
    if diag is None:
        print(f"  particle_loss: no particle diagnostics file ({', '.join(DIAG_FILES)}) "
              f"in {folder} (run bin/ptrace first), skipped")
        _note_other_traces(case, paths, diag="particle_loss")
        return

    threshold = case.ptrace_exit_psi_n if psi_n is None else psi_n
    history = _read_diag(diag)
    window = _traced_window(case, paths, folder, diag="particle_loss")
    if window is not None:
        history = history.within(*window)
    if history.time.size < 2:
        print(f"  particle_loss: {diag.name} has fewer than two diagnostics times within "
              "ptrace_start_step..ptrace_end_step, skipped")
        return
    unfinished, _ = _unfinished_trace(case, folder, window, history, diag="particle_loss")
    selection = _initial_psi_selection(case, history, diag="particle_loss")
    if selection is None:
        return
    history, selected, suffix = selection
    boundary = (
        _original_boundary(case, paths, diag="particle_loss")
        if case.ptrace_original_boundary else None
    )
    result = loss_map(
        history, psi_n=threshold, boundary=boundary, n_psi=case.ptrace_loss_bins,
        psi_range=tuple(case.ptrace_initial_psi_n_range)
        if case.ptrace_initial_psi_n_range else None,
    )
    if result.n_considered == 0:
        print("  particle_loss: no particle was on the grid at the first diagnostics time, skipped")
        return
    how = f"past psi_n = {threshold:g}" + (
        ", outside the original boundary" if boundary is not None else "") + " or off the grid"
    caption = (
        f"{result.n_lost} of {result.n_considered} particles lost ({how}) over "
        f"{(history.time[-1] - history.time[0]) * 1e6:.4g} µs of trace"
        + "".join(f"\n{note}" for note in (selected, unfinished) if note)
    )
    out = plot_loss_map(
        result, folder / f"particle_loss{suffix}.png", caption=caption, **_dpi_kwargs(dpi),
    )
    print(f"  particle_loss: {caption.replace(chr(10), '; ')} -> {out}")


#: Where _plot_particle_wetted writes its numbers, in the ptrace folder.
WETTED_RESULTS_FILE = "particle_wetted.json"


def _wetted_inputs(folder: Path, diag: Path, boundary, window, wall: Wall) -> WettedInputs:
    """Each particle's first wall hit within window, and the times and
    starting psi_n beside them: from the ptrace folder's cache when the
    diagnostics file, wall and window are the ones it was made from (see
    ashen.diagnostics.wetted_cache), else read and found, and cached."""
    path = folder / WETTED_CACHE_FILE
    key = wetted_cache_key(diag, boundary, window)
    cached = read_wetted_cache(path, key)
    if cached is not None:
        print(f"  particle_wetted: wall hits from {path.name} ({diag.name} unchanged)")
        return cached
    history = _read_diag(diag)
    if window is not None:
        history = history.within(*window)
    inputs = WettedInputs(
        time=history.time,
        start_psi_n=history.psi_n[0] if history.time.size else np.array([]),
        dropped_rows=history.dropped_rows, hits=particle_hits(history, wall),
    )
    try:
        write_wetted_cache(path, key, inputs)
    except OSError as exc:
        print(f"  particle_wetted: could not write {path.name} ({exc}); not cached")
    return inputs


def _particle_wetted_numbers(
    case: Case, paths: RunPaths, *, explicit: bool,
) -> SimpleNamespace | None:
    """The particle_wetted measures of one case's trace, as its figure
    shows them: the hits on the wall (the plasma boundary before
    extend_bnd), within the traced window and the case's
    ptrace_initial_psi_n_range, binned at ptrace_wetted_bins. None, with a
    note, when there is no trace, no wall or no hit. Shared by the figure
    and the scan-map quantities, so the two cannot disagree."""
    if case.ptrace_exe is None:
        if explicit:
            print("  particle_wetted: case sets no ptrace_exe, skipped")
        return None
    folder = ptrace_dir(case, paths.run_dir)
    diag = find_diag_file(folder)
    if diag is None:
        print(f"  particle_wetted: no particle diagnostics file ({', '.join(DIAG_FILES)}) "
              f"in {folder} (run bin/ptrace first), skipped")
        _note_other_traces(case, paths, diag="particle_wetted")
        return None
    boundary = _original_boundary(case, paths, diag="particle_wetted")
    if boundary is None:
        print("  particle_wetted: the wall is the boundary before extend_bnd; skipped")
        return None

    window = _traced_window(case, paths, folder, diag="particle_wetted")
    cut = _wetted_window(case, paths, folder, window)
    if cut is None:
        return None
    window, cut_note, cut_suffix, end_label = cut
    wall = Wall.from_points(boundary)
    inputs = _wetted_inputs(folder, diag, boundary, window, wall)
    unfinished, trace_fraction = _unfinished_trace(
        case, folder, window,
        SimpleNamespace(path=diag, time=inputs.time, dropped_rows=inputs.dropped_rows),
        diag="particle_wetted", end_label=end_label,
    )
    selection = _initial_psi_mask(case, inputs.start_psi_n, inputs.n, diag="particle_wetted")
    if selection is None:
        return None
    n_markers = inputs.n
    mask, selected, suffix = selection
    suffix += cut_suffix
    n_selected = n_markers if mask is None else int(np.count_nonzero(mask))
    notes = "\n".join(note for note in (selected, cut_note, unfinished) if note) or None
    hits = inputs.hits.wall_hits(mask)
    if hits.n == 0:
        print(f"  particle_wetted: none of {hits.n_considered} particles hit the wall"
              + (f" ({selected})" if selected else "") + ", skipped")
        return None
    n_l, n_phi = case.ptrace_wetted_bins
    result = wetted_area(hits, wall, n_l=n_l, n_phi=n_phi,
                         peak_fraction=case.peak_fraction)
    # How much of the trace the hits were collected over: the diagnostics
    # times used, i.e. within ptrace_start_step..ptrace_end_step (or
    # ptrace_wetted_end_step). The
    # fractions grow with it, so numbers from different spans don't compare.
    t_start, t_end = float(inputs.time[0]), float(inputs.time[-1])
    duration = t_end - t_start
    numbers = {
        **result.as_dict(),
        "n_hits": hits.n, "n_considered": hits.n_considered, "n_left_grid": hits.n_left_grid,
        "wall_area": wall.area, "wall_length": wall.length, "bins": [n_l, n_phi],
        "t_start": t_start, "t_end": t_end, "duration": duration,
        "duration_microseconds": duration * 1e6,
        # Which markers were counted: all of them (null), or those that
        # started inside this psi_n range.
        "initial_psi_n_range": case.ptrace_initial_psi_n_range,
        "n_markers": n_markers, "n_selected": n_selected,
        # How far an unfinished trace got, as a fraction of start..end; null
        # for one that got to its end (or whose end is not known).
        "trace_fraction": trace_fraction,
        # The step whose time the hits were counted up to, when not the
        # whole trace (ptrace_wetted_end_step); null for the whole trace.
        "wetted_end_step": case.ptrace_wetted_end_step,
    }
    return SimpleNamespace(result=result, hits=hits, numbers=numbers, folder=folder,
                           suffix=suffix, notes=notes, duration=duration)


def _plot_particle_wetted(
    case: Case, paths: RunPaths, *, dpi: int | None, explicit: bool, counts: bool = False,
    cmap: str = "viridis", profiles: bool = True, empty_color: str | None = None,
    cmap_range: list[float] | None = None,
) -> None:
    """How widely the traced particles wet the wall -- the plasma boundary
    before extend_bnd -- poloidally, toroidally and in total (see
    ashen.diagnostics.particle_wetted). Written into the ptrace folder as
    particle_wetted.png, and the numbers as particle_wetted.json."""
    done = _particle_wetted_numbers(case, paths, explicit=explicit)
    if done is None:
        return
    # counts: a version of its own, so the fraction figure is kept beside it,
    # and a colour range of its own, in particles rather than 1/m^2
    out = plot_wetted_area(
        done.result, done.hits,
        done.folder / f"particle_wetted{'_counts' if counts else ''}{done.suffix}.png",
        density_range=case.ptrace_wetted_count_range if counts
        else case.ptrace_wetted_density_range, duration=done.duration,
        note=done.notes, counts=counts, cmap=cmap, profiles=profiles,
        empty_color=empty_color, cmap_range=cmap_range, **_dpi_kwargs(dpi),
    )
    results_file = Path(WETTED_RESULTS_FILE)
    (done.folder / f"{results_file.stem}{done.suffix}{results_file.suffix}").write_text(
        json.dumps(done.numbers, indent=2) + "\n", encoding="utf-8"
    )
    caption = wetted_caption(done.result, done.hits, duration=done.duration, note=done.notes)
    print(f"  particle_wetted: {caption.replace(chr(10), '; ')} -> {out}")


def _compare_particle_exits(
    comparison: Comparison,
    cases: dict[str, Case],
    *,
    psi_n: float | None,
    bins: int | None,
    dpi: int | None,
    colors: list[str] | None = None,
) -> None:
    """Every member case's theta and phi exit histograms on one pair of axes,
    a colour each, as figures/<name>_particle_exits.png. Each case's angles
    are computed exactly as its own particle_exits figure computes them;
    the bins are --ptrace-exit-bins, else the members' ptrace_exit_bins
    (the first member's, with a note, when they differ). colors (--color)
    gives one colour per member case, in order; it stays with its case when
    another is skipped."""
    if comparison.datasets:
        print(f"  comparison {comparison.name!r} uses 'datasets'; particle_exits "
              "doesn't support grouped datasets, use a flat 'cases' comparison instead, skipped")
        return
    members = comparison.labelled_cases()
    if colors is not None and len(colors) != len(members):
        print(f"  particle_exits: --color gives {len(colors)} colour(s) for {len(members)} "
              f"case(s) ({', '.join(name for _, name in members)}); give one per case, skipped")
        return

    series = []
    series_colors = []
    thresholds = set()
    case_bins = []
    for index, (label, case_name) in enumerate(members):
        case = cases[case_name]
        run_dir = Path.cwd() / case.name
        if not run_dir.is_dir():
            print(f"  {case_name}: no such folder {run_dir}, skipped")
            continue
        print(f"  {case_name}:")
        done = _particle_exits_result(case, RunPaths.detect(run_dir), psi_n=psi_n, explicit=True)
        if done is None:
            continue
        print(f"    {done.caption.replace(chr(10), '; ')}")
        series.append((label, done.result))
        if colors is not None:
            series_colors.append(colors[index])
        thresholds.add(done.psi_n)
        case_bins.append(case.ptrace_exit_bins)

    if not series:
        print("  particle_exits: no member case has exits to draw, nothing written")
        return

    n_bins = bins
    if n_bins is None:
        n_bins = case_bins[0]
        if len(set(case_bins)) > 1:
            print(f"  particle_exits: the cases set different ptrace_exit_bins "
                  f"({sorted(set(case_bins))}); drawing all at {n_bins} (--ptrace-exit-bins sets it)")
    caption = f"exits past psi_n = {', '.join(f'{t:g}' for t in sorted(thresholds))}"
    if len(thresholds) > 1:
        print(f"  particle_exits: the cases set different ptrace_exit_psi_n; "
              "--exit-psi-n draws them all at one")
    out = plot_exit_histograms_compare(
        series, Path.cwd() / "figures" / f"{comparison.name}_particle_exits.png",
        bins=n_bins, caption=caption, colors=series_colors or None, **_dpi_kwargs(dpi),
    )
    print(f"  {out}")


def _comparison_from_cases(selector: str, cases: dict[str, Case]) -> Comparison | None:
    """A one-off flat comparison of the cases ``selector`` selects, as a
    --case value would (cli._common.matching_cases); None if it selects
    none. A selector with commas is a list of them, each selecting cases as
    above, taken together in the order given (a case once, at its first
    place); None if any one of them selects none. Each case is labelled by its path below the folder all of them
    share, and the figures are named after the selector with every
    character a file name can't hold made "_" (runs of them one)."""
    parts = [part.strip() for part in selector.split(",")]
    parts = [part for part in parts if part]
    matched = []
    for part in parts:
        found = matching_cases(part, cases)
        if not found:
            return None
        matched += [name for name in found if name not in matched]
    if not matched:
        return None
    shared = posixpath.commonpath(matched) if len(matched) > 1 else posixpath.dirname(matched[0])
    labels = [posixpath.relpath(name, shared) if shared else name for name in matched]
    slug = re.sub(r"_+", "_", re.sub(r"[^A-Za-z0-9._+-]", "_", selector)).strip("_") or "cases"
    return Comparison(
        name=slug, cases=matched, x_tick_labels=labels,
        note=f"the cases matching {selector!r}",
    )


#: {case name: {analyse diag: steps}} -- what --analyse gathers.
GatherPlan = dict[str, dict[str, set[int]]]


def _plan_add(
    plan: GatherPlan, case: Case, steps_key: str, steps: list[int] | str | None,
) -> None:
    """Add to `plan` the steps a figure reading `steps_key`'s steps draws for
    `case`: --step's numbers if given, else the case's [cases.NAME.<key>]
    steps or its plain steps -- the same resolution _diag_steps and
    _quantity_context make when drawing, so what is gathered is what is
    read. A key no analyse diag serves adds nothing."""
    analyse_diag = ANALYSE_FOR_DIAG.get(steps_key)
    if analyse_diag is None:
        return
    wanted = steps if isinstance(steps, list) else case.steps_for(steps_key)
    plan.setdefault(case.name, {}).setdefault(analyse_diag, set()).update(wanted)


def _case_gather_plan(
    names: list[str], cases: dict[str, Case], diags: list[str],
    steps: list[int] | str | None,
) -> GatherPlan:
    """What the per-case figures in `diags` read, for --analyse."""
    plan: GatherPlan = {}
    for name in names:
        for diag in diags:
            _plan_add(plan, cases[name], diag, steps)
    return plan


def _comparison_gather_plan(
    chosen: list[Comparison],
    cases: dict[str, Case],
    diags: list[str],
    steps: list[int] | str | None,
    *,
    dataset_names: list[str] | None,
    x_quantity: str | None,
    y_quantity: str | None,
    c_quantity: str | None,
) -> GatherPlan:
    """What the --compare figures in `diags` read, for --analyse: theta_hist
    and wetted_fraction read theta_hist's steps, four reads four's, and a
    scan map reads each of its quantities' Quantity.steps_diag (the CLI's
    quantity, else the comparison's)."""
    plan: GatherPlan = {}
    for comparison in chosen:
        if comparison.datasets:
            members = [
                name for ds_name, ds in comparison.datasets.items()
                if not dataset_names or ds_name in dataset_names
                for name in ds.cases
            ]
        else:
            members = list(comparison.cases)
        keys: list[str] = []
        for diag in diags:
            if diag == "scan_map":
                for cli_value, own in (
                    (x_quantity, comparison.x_quantity),
                    (y_quantity, comparison.y_quantity),
                    (c_quantity, comparison.c_quantity),
                ):
                    name = _first_not_none(cli_value, own or None)
                    if name and quantity(name).steps_diag:
                        keys.append(quantity(name).steps_diag)
            else:
                keys.append(COMPARE_STEPS_KEY.get(diag, diag))
        for name in members:
            for key in keys:
                _plan_add(plan, cases[name], key, steps)
    return plan


def _analyse_first(plan: GatherPlan, cases: dict[str, Case], args) -> list[str]:
    """Gather `plan` with analyse's own per-case gather (cli.analyse.
    _run_case), so --analyse gathers exactly as `analyse --diag ...` does --
    the same caches, the same cache-gating and --force, the same
    q-profile beside four and zeroD beside poincare. Each analyse diag
    gathers the steps the plan names for it, which may differ from the
    case's own [cases.NAME.<diag>] steps (a theta_hist override, --step).

    Returns the cases whose gather failed; each is reported, and plotting
    goes on without it, as analyse's loop does."""
    # analyse imports this module (its -plot chain), so it is imported here
    from ashen.cli import analyse as analyse_cli

    if not plan:
        print("--analyse: these figures read nothing analyse gathers")
        return []
    n_workers, omp_threads = analyse_cli._resolve_parallelism(SimpleNamespace(
        site=args.site, n_workers=args.n_workers, omp_threads=None,
        tool_output=args.tool_output,
    ))
    failed: list[str] = []
    for name, by_diag in plan.items():
        wanted = {diag: sorted(steps) for diag, steps in by_diag.items() if steps}
        if not wanted:
            continue
        summary = ", ".join(f"{diag} {len(steps)} step(s)" for diag, steps in wanted.items())
        print(f"==== analyse: {name} ({summary}) ====")
        case = cases[name]
        case = dataclasses.replace(case, diag_steps={**case.diag_steps, **wanted})
        try:
            analyse_cli._run_case(
                case, diags=[d for d in analyse_cli.DIAG_CHOICES if d in wanted],
                force=args.force, n_workers=n_workers, omp_threads=omp_threads,
            )
        except CASE_ERRORS as exc:
            error(f"{name}: {exc}")
            failed.append(name)
    if failed:
        error(f"--analyse: {len(failed)} case(s) failed to gather: {', '.join(failed)}")
    return failed


def _run_comparisons(
    names: list[str],
    comparisons: dict[str, Comparison],
    cases: dict[str, Case],
    *,
    diags: list[str],
    steps: list[int] | str | None,
    dpi: int | None,
    theta_target_psi: float | None,
    theta_bins: int | None,
    theta_psi_range: tuple[float, float] | None,
    n_cols: int | None,
    wetted_threshold: float | None,
    dataset_names: list[str] | None,
    delta_b_variable: str,
    delta_b_quantity: str,
    delta_b_mode: tuple[int, int] | None,
    n_workers: int = 1,
    x_quantity: str | None = None,
    y_quantity: str | None = None,
    c_quantity: str | None = None,
    map_encoding: str | None = None,
    map_log_x: str = "auto",
    map_log_y: str = "auto",
    map_log_c: str = "auto",
    edge_q_psi_n: float | None = None,
    equilibrium_step: int | None = None,
    annotate_points: bool = False,
    explicit_diags: bool = False,
    si: bool = False,
    exit_psi_n: float | None = None,
    ptrace_exit_bins: int | None = None,
    compare_colors: list[str] | None = None,
    gather: Callable[[list[Comparison], list[str]], list[str]] | None = None,
) -> int:
    """`gather(chosen, comparable)`, if given (--analyse), runs once the
    comparisons are resolved and before any is drawn; it returns the cases
    that failed to gather, which makes the exit status 1."""
    # A defined [comparisons.NAME] wins; any other value is a case selector.
    chosen: list[Comparison] = []
    unknown = []
    for name in names:
        if name in comparisons:
            chosen.append(comparisons[name])
            continue
        made = _comparison_from_cases(name, cases)
        if made is None:
            unknown.append(name)
            continue
        print(f"compare {name!r}: no [comparisons.{name}], so the {len(made.cases)} "
              f"case(s) it selects: {', '.join(made.cases)} (figures named {made.name}_*)")
        chosen.append(made)
    if unknown:
        print(f"error: {unknown} name no comparison and select no case; "
              "--list-comparisons and --list show what there is")
        return 1

    comparable = [d for d in diags if d in COMPARABLE_DIAGS]
    not_comparable = [d for d in diags if d not in COMPARABLE_DIAGS]
    if not_comparable:
        print(f"  diag(s) {not_comparable} have no comparison renderer, skipped")
    if not comparable:
        return 0

    gather_failed = gather(chosen, comparable) if gather is not None else []

    for comparison in chosen:
        print(f"==== compare: {comparison.name} ====")
        if "theta_hist" in comparable:
            _compare_theta_hist(
                comparison, cases,
                target_psi=theta_target_psi, bins=theta_bins, psi_range=theta_psi_range,
                n_cols=n_cols, dpi=dpi, steps=steps,
            )
        if "wetted_fraction" in comparable:
            _compare_wetted_fraction(
                comparison, cases,
                target_psi=theta_target_psi, bins=theta_bins, psi_range=theta_psi_range,
                threshold=wetted_threshold, dpi=dpi, steps=steps,
                dataset_names=dataset_names,
            )
        if "four" in comparable:
            _compare_delta_b(
                comparison, cases,
                variable=delta_b_variable, quantity=delta_b_quantity, mode=delta_b_mode,
                dpi=dpi, steps=steps, dataset_names=dataset_names,
                n_workers=n_workers,
            )
        if "particle_exits" in comparable:
            _compare_particle_exits(
                comparison, cases, psi_n=exit_psi_n, bins=ptrace_exit_bins, dpi=dpi,
                colors=compare_colors,
            )
        if "scan_map" in comparable:
            _compare_scan_map(
                comparison, cases,
                x_quantity=x_quantity, y_quantity=y_quantity, c_quantity=c_quantity,
                encoding=map_encoding,
                log_x_choice=map_log_x, log_y_choice=map_log_y, log_c_choice=map_log_c,
                edge_q_psi_n=edge_q_psi_n, equilibrium_step=equilibrium_step,
                annotate=annotate_points,
                theta_target_psi=theta_target_psi, theta_bins=theta_bins,
                theta_psi_range=theta_psi_range, theta_wetted_threshold=wetted_threshold,
                delta_b_mode=delta_b_mode,
                dpi=dpi, steps=steps, n_workers=n_workers,
                dataset_names=dataset_names, explicit=explicit_diags, si=si,
            )
    return 1 if gather_failed else 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # Before any work, and via the environment, so the per-step workers
    # run_steps fans out to inherit it (see jorek2.TOOL_OUTPUT_ENV).
    if args.tool_output:
        enable_tool_output()

    if args.show_config:
        return show_config(args.site)

    if args.compare_colors is not None and not args.comparisons:
        error("--color colours the cases of a --compare particle_exits figure; add --compare")
        return 1

    if args.peak_fraction is not None \
            and not 0 <= args.peak_fraction <= 1:
        error("--peak-fraction is a fraction of the wall's area, 0 <= X <= 1 "
              f"(0.05: the densest 5 %), got {args.peak_fraction:g}")
        return 1

    if args.ptrace_wetted_cmap_range is not None:
        lo, hi = args.ptrace_wetted_cmap_range
        if not 0 <= lo < hi <= 1:
            error(f"--ptrace-wetted-cmap-range takes fractions of the colour map with "
                  f"0 <= LO < HI <= 1, got {lo:g} {hi:g}")
            return 1

    # Unlike --list and --list-comparisons below, this needs no cases.toml
    # at all -- deliberately ordered here, ahead of load_cases_or_exit, so
    # it works from anywhere, which is the point of an introspection flag
    # reached for while *writing* a cases.toml.
    if args.list_quantities:
        for name, scale, note in describe_quantities():
            suffix = f" -- {note}" if note else ""
            print(f"{name} ({scale}){suffix}")
        print(
            f"{ZEROD_PREFIX}<COLUMN> (linear) -- any zeroD column, at the "
            "equilibrium step"
        )
        return 0

    cases = load_cases_or_exit(args.cases)
    if cases is None:
        return 1
    # set on every case, so the scan map's numbers (computed per case,
    # deep in the quantity machinery) and the per-case figure both see it
    if args.peak_fraction is not None:
        cases = {
            name: dataclasses.replace(
                case, peak_fraction=args.peak_fraction)
            for name, case in cases.items()
        }
    if args.ptrace_wetted_end_step is not None:
        cases = {
            name: dataclasses.replace(
                case, ptrace_wetted_end_step=args.ptrace_wetted_end_step)
            for name, case in cases.items()
        }

    try:
        comparisons = load_comparisons(args.cases, cases)
    except CasesError as exc:
        error(str(exc))
        return 1

    if args.list:
        return print_case_list(cases)

    if args.list_comparisons:
        for name, comparison in comparisons.items():
            note = f" -- {comparison.note}" if comparison.note else ""
            if comparison.datasets:
                n_cases = sum(len(ds.cases) for ds in comparison.datasets.values())
                size = f"{len(comparison.datasets)} datasets, {n_cases} cases"
            else:
                size = f"{len(comparison.cases)} cases"
            print(f"{name} ({size}){note}")
        return 0

    try:
        args.steps = _resolve_step_flag(args.steps)
    except ValueError as exc:
        error(str(exc))
        return 1

    if args.force and not args.analyse:
        error("--force regathers under --analyse; add --analyse "
              "(or run `analyse --force`)")
        return 1
    if args.analyse and args.steps == ALL_STEPS:
        error("--step all draws only what is already cached, so there is "
              "nothing for --analyse to gather; name the steps, or leave --step out")
        return 1

    diags = args.diags or list(DIAG_CHOICES)
    # Whether the user named diags explicitly. A default-everything run must
    # not print a "scan_map is comparison-only" or "no x_quantity configured"
    # note for every case and every comparison in the file -- it did not ask
    # for scan_map, it got it by default.
    explicit_diags = args.diags is not None
    dpi = args.dpi
    theta_target_psi = args.theta_target_psi
    theta_bins = args.theta_bins
    theta_psi_range = (
        tuple(args.theta_psi_n_range) if args.theta_psi_n_range is not None else None
    )
    n_cols = args.n_cols

    delta_b_mode = None
    if args.delta_b_mode is not None:
        parts = args.delta_b_mode.split(",")
        if len(parts) != 2 or not all(p.strip().lstrip("-").isdigit() for p in parts):
            error(f"--delta-b-mode must be 'M,N', got {args.delta_b_mode!r}")
            return 1
        delta_b_mode = (int(parts[0]), int(parts[1]))

    # A CLI-given quantity name is a typo, not data -- fatal here rather than
    # report-and-skip mid-figure like a missing per-run value is.
    for flag, value in (
        ("--x-quantity", args.x_quantity), ("--y-quantity", args.y_quantity),
        ("--c-quantity", args.c_quantity),
    ):
        if value is not None and not is_known_quantity(value):
            error(f"{flag}: unknown quantity {value!r}; --list-quantities to see them")
            return 1

    # Steps the on-demand zeroD/qprofile top-ups gather at once, defaulting
    # as analyse's do (_resolve_gather_workers). Resolved before the
    # --compare branch too: a scan map's top-up needs it. Poincare rendering
    # resolves its own (_resolve_n_workers, serial by default).
    n_workers = _resolve_gather_workers(args)

    if args.comparisons:
        return _run_comparisons(
            args.comparisons, comparisons, cases,
            diags=diags, steps=args.steps, dpi=dpi,
            theta_target_psi=theta_target_psi, theta_bins=theta_bins,
            theta_psi_range=theta_psi_range, n_cols=n_cols,
            wetted_threshold=args.theta_wetted_threshold,
            dataset_names=args.datasets_selected,
            delta_b_variable=DELTA_B_OVER_B if args.delta_b_over_b else DELTA_B,
            delta_b_quantity=args.delta_b_quantity,
            delta_b_mode=delta_b_mode,
            n_workers=n_workers,
            x_quantity=args.x_quantity, y_quantity=args.y_quantity,
            c_quantity=args.c_quantity, map_encoding=args.map_encoding,
            map_log_x=args.map_log_x, map_log_y=args.map_log_y,
            map_log_c=args.map_log_c,
            edge_q_psi_n=args.edge_q_psi_n, equilibrium_step=args.equilibrium_step,
            annotate_points=args.annotate_points,
            explicit_diags=explicit_diags,
            si=args.si,
            exit_psi_n=args.exit_psi_n,
            ptrace_exit_bins=args.ptrace_exit_bins,
            compare_colors=args.compare_colors,
            gather=(
                (lambda chosen, comparable: _analyse_first(
                    _comparison_gather_plan(
                        chosen, cases, comparable, args.steps,
                        dataset_names=args.datasets_selected,
                        x_quantity=args.x_quantity, y_quantity=args.y_quantity,
                        c_quantity=args.c_quantity,
                    ),
                    cases, args,
                ))
                if args.analyse else None
            ),
        )

    selected = resolve_selection(args.selected, cases)
    if selected is None:
        return 1

    gather_failed: list[str] = []
    if args.analyse:
        gather_failed = _analyse_first(
            _case_gather_plan(selected, cases, diags, args.steps), cases, args,
        )

    psi_range = tuple(args.psi_range) if args.psi_range is not None else None

    # One bad case is reported and skipped, not fatal -- same reasoning as
    # analyse's loop. PaddingError (a run folder with no jorek*.h5 in it) is
    # the one a new user hits first; it used to escape as a raw traceback.
    failed: list[str] = []
    for name in selected:
        print(f"==== {name} ====")
        try:
            _run_case(
                cases[name],
                diags=diags,
                steps=args.steps,
                log=not args.linear,
                smooth=args.smooth,
                dpi=dpi,
                n_workers=n_workers,
                render_workers=_resolve_n_workers(args),
                psi_range=psi_range,
                nre_contours=not args.no_nre_contours,
                four_log=not args.four_linear,
                four_radial_log=args.four_radial_log,
                four_radial_quantity=args.four_radial_quantity,
                theta_target_psi=theta_target_psi,
                theta_bins=theta_bins,
                theta_psi_range=theta_psi_range,
                theta_wetted_threshold=args.theta_wetted_threshold,
                n_cols=n_cols,
                point_size=args.point_size,
                mark_rational=args.mark_rational,
                profile_cmap=args.profile_cmap,
                animate=args.animate,
                explicit_diags=explicit_diags,
                exit_psi_n=args.exit_psi_n,
                wetted_counts=args.wetted_counts,
                ptrace_exit_bins=args.ptrace_exit_bins,
                ptrace_wetted_cmap=args.ptrace_wetted_cmap,
                ptrace_wetted_profiles=args.ptrace_wetted_profiles,
                ptrace_wetted_empty_color=args.ptrace_wetted_empty_color,
                ptrace_wetted_cmap_range=args.ptrace_wetted_cmap_range,
            )
        except CASE_ERRORS as exc:
            error(f"{name}: {exc}")
            failed.append(name)

    if failed:
        error(f"{len(failed)} of {len(selected)} case(s) failed: {', '.join(failed)}")
        return 1

    return 1 if gather_failed else 0
