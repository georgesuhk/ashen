"""ashen.diagnostics.re_current -- the runaway / thermal split of the current."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from ashen.diagnostics import re_current as rc  # noqa: E402
from ashen.paths import RunPaths  # noqa: E402

STEPS = [0, 100, 200]


def _folder(tmp_path, *, sign="1", re_share=(1.0, 0.6, 0.2), with_r=False):
    """A run folder with both profiles and a zeroD file per step. The total
    current is 400 kA throughout; the runaways carry ``re_share`` of it.
    ``with_r``: the profiles against R too, on R = 1.4 .. 1.9 m."""
    run = tmp_path / "run"
    (run / "postproc").mkdir(parents=True)
    if sign is not None:
        (run / "in_main").write_text(f" &in1\n vpar_re_sign = {sign}\n&end\n")
    paths = RunPaths(run, pad_width=6)
    psi_n = np.linspace(0.0, 1.0, 41)
    j_total = 2e6 * (1 - psi_n**2)
    for step, share in zip(STEPS, re_share):
        np.savez(paths.profile_cache("Psi_N", "currdens", step, rc.TOR_MODE), x=psi_n, y=j_total)
        # written back to front: the reader must not rely on the order
        np.savez(paths.profile_cache("Psi_N", "recurrdens", step, rc.TOR_MODE),
                 x=psi_n[::-1], y=(share * j_total)[::-1])
        if with_r:
            R = 1.4 + 0.5 * np.sqrt(psi_n)
            np.savez(paths.profile_cache("R", "currdens", step, rc.TOR_MODE), x=R, y=j_total)
            np.savez(paths.profile_cache("R", "recurrdens", step, rc.TOR_MODE),
                     x=R, y=share * j_total)
        ipre = -float(sign or 1) * share * 4e5       # JOREK's own sign for Ipre_tot
        paths.zero_d(step).write_text(
            f"Time Ip_tot Ipre_tot\n{step * 1e-6} 4.0e5 {ipre}\n"
        )
    return run, paths


def test_thermal_density_is_total_minus_runaway(tmp_path):
    _, paths = _folder(tmp_path)
    series = rc.current_density_series(paths, STEPS)
    assert sorted(series) == STEPS
    for step, share in zip(STEPS, (1.0, 0.6, 0.2)):
        d = series[step]
        assert np.all(np.diff(d.x) > 0) and d.coords_var == "Psi_N"
        np.testing.assert_allclose(d.re, share * d.total)
        np.testing.assert_allclose(d.thermal, (1 - share) * d.total, atol=1e-6)
    assert series[0].total[0] == pytest.approx(2e6)


def test_a_step_missing_one_profile_is_left_out(tmp_path):
    _, paths = _folder(tmp_path)
    paths.profile_cache("Psi_N", "recurrdens", 100, rc.TOR_MODE).unlink()
    assert sorted(rc.current_density_series(paths, STEPS)) == [0, 200]


@pytest.mark.parametrize("sign", ["1", "-1"])
def test_total_runaway_current_is_put_in_ip_tot_s_sign_convention(tmp_path, sign):
    """Ipre_tot carries -sign(vpar_re_sign) relative to Ip_tot (see the
    module docstring): a run that is all runaway current has re == total,
    whichever way the runaways go."""
    _, paths = _folder(tmp_path, sign=sign)
    assert rc.vpar_re_sign(paths) == float(sign)
    totals = rc.current_totals(paths, STEPS, rc.vpar_re_sign(paths))
    np.testing.assert_allclose(totals.total, 4e5)
    np.testing.assert_allclose(totals.re, [4e5, 2.4e5, 0.8e5])
    np.testing.assert_allclose(totals.thermal, [0.0, 1.6e5, 3.2e5], atol=1e-6)
    np.testing.assert_allclose(totals.time, [0.0, 1e-4, 2e-4])


def test_the_real_run_s_numbers():
    """qa3.3_g3.2/eta1e-3_adv0.1, step 26000 (vpar_re_sign = 1): Ip_tot =
    439827.87 A, Ipre_tot = -437498.51 A. The runaways carry all but 2.3 kA."""
    assert rc.total_re_current(-437498.5103886531, 1.0) == pytest.approx(437498.51, abs=0.01)
    assert 439827.8748655455 - rc.total_re_current(-437498.5103886531, 1.0) == pytest.approx(
        2329.36, abs=0.01)


def test_without_vpar_re_sign_the_runaway_total_is_not_guessed(tmp_path):
    _, paths = _folder(tmp_path, sign=None)
    assert rc.vpar_re_sign(paths) is None
    totals = rc.current_totals(paths, STEPS, None)
    assert np.isfinite(totals.total).all()
    assert np.isnan(totals.re).all() and np.isnan(totals.thermal).all()


def test_a_step_without_zerod_is_nan(tmp_path):
    _, paths = _folder(tmp_path)
    paths.zero_d(100).unlink()
    totals = rc.current_totals(paths, STEPS, 1.0)
    assert np.isnan(totals.total[1]) and np.isfinite(totals.total[[0, 2]]).all()


def test_gather_asks_for_both_expressions_on_the_outer_midplane(tmp_path, monkeypatch):
    asked = {}

    def fake(run, paths, steps, variables, **kwargs):
        asked.update(steps=steps, variables=variables, **kwargs)
        return {rc.TOR_MODE: 6}

    monkeypatch.setattr(rc, "gather_profiles", fake)
    assert rc.gather_re_current("run", "paths", STEPS, n_points=80, n_workers=1) == 6
    assert asked["variables"] == ["currdens", "recurrdens"]
    assert (asked["coords_var"], asked["tor_modes"], asked["n_points"]) == (
        "Psi_N", ["midplane outer"], 80)


# --- figure, CLI, viewer ----------------------------------------------------------


def test_figure_draws_three_species_in_both_panels(tmp_path):
    from matplotlib.figure import Figure

    from ashen.plotting.re_current import COLORS, plot_re_current, re_current_figure

    _, paths = _folder(tmp_path)
    totals = rc.current_totals(paths, STEPS, 1.0)
    densities = rc.current_density_series(paths, STEPS)
    fig = re_current_figure(Figure(), totals, densities, step=100, real_psi_edge=0.8)
    ax_t, ax_j = fig.axes
    for ax in (ax_t, ax_j):
        colours = {line.get_color() for line in ax.get_lines()}
        assert set(COLORS.values()) <= colours
    assert "step 100" in ax_j.get_title(loc="left") and ax_t.get_xlabel() == "t [ms]"
    thermal = next(l for l in ax_j.get_lines() if l.get_color() == COLORS["thermal"])
    np.testing.assert_allclose(thermal.get_ydata(), densities[100].thermal / 1e6)

    out = plot_re_current(totals, densities, tmp_path / "figs" / "re_current.png")
    assert out.is_file() and out.stat().st_size > 1000


def test_figure_draws_only_the_species_asked_for(tmp_path):
    from matplotlib.figure import Figure

    from ashen.plotting.re_current import COLORS, re_current_figure

    _, paths = _folder(tmp_path)
    totals = rc.current_totals(paths, STEPS, 1.0)
    densities = rc.current_density_series(paths, STEPS)
    fig = re_current_figure(Figure(), totals, densities, step=100, show=["re", "thermal"])
    for ax in fig.axes:
        colours = {line.get_color() for line in ax.get_lines()}
        assert {COLORS["re"], COLORS["thermal"]} <= colours and COLORS["total"] not in colours
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [
            "runaway", "thermal (total $-$ runaway)"]

    # with a selection the y range follows the drawn curves, not the zero
    # line: the total current here is 400 kA at every step
    full = re_current_figure(Figure(), totals, densities, step=100)
    one = re_current_figure(Figure(), totals, densities, step=100, show=["total"])
    lo, hi = one.axes[0].get_ylim()
    assert 0.0 < lo < 400.0 < hi
    lo, hi = full.axes[0].get_ylim()
    assert lo < 0.0 < 400.0 < hi                    # all three: zero stays in view

    # nothing ticked: empty panels, no legend, no error
    fig = re_current_figure(Figure(), totals, densities, step=100, show=[])
    for ax in fig.axes:
        assert ax.get_legend() is None
        assert not set(COLORS.values()) & {line.get_color() for line in ax.get_lines()}


def test_figure_says_what_is_missing(tmp_path):
    from matplotlib.figure import Figure

    from ashen.plotting.re_current import re_current_figure

    _, paths = _folder(tmp_path, sign=None)
    fig = re_current_figure(Figure(), rc.current_totals(paths, STEPS, None), {})
    ax_t, ax_j = fig.axes
    assert "vpar_re_sign" in ax_t.texts[0].get_text()
    assert "no currdens / recurrdens profile" in ax_j.texts[0].get_text()


def test_viewer_section(tmp_path, monkeypatch):
    w = pytest.importorskip("ipywidgets")
    pytest.importorskip("h5py")
    from ashen import viewer

    run, paths = _folder(tmp_path)
    assert viewer.re_current_steps(run) == STEPS
    assert len(viewer.re_current_figure(run, 100).axes) == 2

    button, _, holder = viewer.re_current_view(run).children
    assert button.description == "Run analyse --diag re_current"
    controls, canvas, _ = holder.children[0].children
    coords, region, step, *boxes = controls.children
    assert coords.value == "Psi_N"
    before = bytes(canvas.children[0].value)
    step.value = 0
    assert bytes(canvas.children[0].value) != before

    # a checkbox per current: unticking one redraws without it
    assert [box.description for box in boxes] == ["total", "runaway", "thermal"]
    assert all(box.value for box in boxes)
    before = bytes(canvas.children[0].value)
    boxes[0].value = False
    assert bytes(canvas.children[0].value) != before
    assert any("re_current" in title for title, _, _ in viewer._SECTIONS)

    empty = tmp_path / "empty"
    empty.mkdir()
    assert isinstance(viewer.re_current_view(empty).children[2].children[0], w.HTML)


# --- thermal / runaway against time and psi_N ---------------------------------------


def test_ratio_map_is_thermal_over_runaway_on_one_grid(tmp_path):
    _, paths = _folder(tmp_path, re_share=(0.8, 0.5, 0.2))
    ratio_map = rc.current_ratio_map(rc.current_density_series(paths, STEPS), n_psi=50)
    assert ratio_map.steps == STEPS and ratio_map.ratio.shape == (3, 50)
    inside = ratio_map.x < 0.9
    for row, share in zip(ratio_map.ratio, (0.8, 0.5, 0.2)):
        np.testing.assert_allclose(row[inside], (1 - share) / share)
    # j_total = 0 at psi_N = 1: no current to take a ratio of
    assert np.isnan(ratio_map.ratio[:, -1]).all()


def test_ratio_map_special_values():
    psi_n = np.linspace(0, 1, 11)
    one = np.ones(11)
    densities = {
        0: rc.CurrentDensity(psi_n, one, 0 * one, one),                  # no runaways at all
        1: rc.CurrentDensity(psi_n, one, 2 * one, -one),                 # thermal runs against
        2: rc.CurrentDensity(psi_n[:6], one[:6], one[:6] / 2, one[:6] / 2),   # reaches 0.5 only
    }
    ratio_map = rc.current_ratio_map(densities, n_psi=11)
    assert np.isposinf(ratio_map.ratio[0]).all()
    np.testing.assert_allclose(ratio_map.ratio[1], -0.5)
    np.testing.assert_allclose(ratio_map.ratio[2, :6], 1.0)
    assert np.isnan(ratio_map.ratio[2, 6:]).all()                        # not extrapolated
    assert rc.current_ratio_map({}).ratio.shape[0] == 0


def test_ratio_map_figure_colours_red_for_runaway_and_green_for_thermal(tmp_path):
    from matplotlib.figure import Figure

    from ashen.plotting.re_current import (
        RATIO_RANGE, plot_current_ratio_map, ratio_map_figure,
    )

    _, paths = _folder(tmp_path, re_share=(0.999, 0.5, 0.001))
    ratio_map = rc.current_ratio_map(rc.current_density_series(paths, STEPS), n_psi=40)
    fig = ratio_map_figure(Figure(), ratio_map, [0.0, 1e-4, 2e-4], real_psi_edge=0.8)
    ax = fig.axes[0]
    mesh = ax.collections[0]
    assert (mesh.norm.vmin, mesh.norm.vmax) == RATIO_RANGE and ax.get_xlabel() == "t [ms]"
    colour = lambda ratio: mesh.cmap(mesh.norm(ratio))        # noqa: E731
    r, g, _, _ = colour(1e-3)
    assert r > 0.6 and g < 0.3                                # all runaway: red
    r, g, _, _ = colour(1e3)
    assert g > 0.3 and r < 0.2                                # all thermal: green
    values = mesh.get_array().reshape(40, 3)
    assert values[5, 0] < 0.01 and values[5, 1] == pytest.approx(1.0) and values[5, 2] > 100

    out = plot_current_ratio_map(ratio_map, tmp_path / "f" / "ratio.png", time=None)
    assert out.is_file()

    one_step = rc.current_ratio_map({0: rc.current_density_series(paths, STEPS)[0]})
    assert "two steps" in ratio_map_figure(Figure(), one_step).axes[0].texts[0].get_text()


def test_viewer_shows_the_ratio_map_under_the_profiles(tmp_path):
    pytest.importorskip("ipywidgets")
    pytest.importorskip("h5py")
    from ashen import viewer

    run, _ = _folder(tmp_path)
    assert len(viewer.re_current_ratio_figure(run).axes) == 3          # map, l_i, colour bar
    _, _, holder = viewer.re_current_view(run).children
    assert len(holder.children[0].children) == 3
    assert bytes(holder.children[0].children[2].children[0].value[:4]) == b"\x89PNG"


# --- against R as well as psi_N ------------------------------------------------------


def test_profiles_against_r_are_the_same_split_on_an_r_grid(tmp_path):
    _, paths = _folder(tmp_path, with_r=True)
    on_r = rc.current_density_series(paths, STEPS, "R")
    on_psi = rc.current_density_series(paths, STEPS)
    for step in STEPS:
        assert on_r[step].coords_var == "R" and on_r[step].x[0] == pytest.approx(1.4)
        np.testing.assert_allclose(on_r[step].thermal, on_psi[step].thermal)
    ratio = rc.current_ratio_map(on_r)
    assert ratio.coords_var == "R"
    assert (ratio.x[0], ratio.x[-1]) == pytest.approx((1.4, 1.9))   # R starts where the data do
    assert rc.current_ratio_map(on_psi).x[0] == 0.0                 # psi_N still from 0


def test_figures_against_r_are_labelled_r_and_have_no_psi_edge(tmp_path):
    from matplotlib.figure import Figure

    from ashen.plotting.re_current import re_current_figure, ratio_map_figure

    _, paths = _folder(tmp_path, with_r=True)
    densities = rc.current_density_series(paths, STEPS, "R")
    fig = re_current_figure(Figure(), rc.current_totals(paths, STEPS, 1.0), densities,
                            step=100, real_psi_edge=0.8)
    ax_j = fig.axes[1]
    assert ax_j.get_xlabel() == "$R$ [m], outer midplane"
    assert not [l for l in ax_j.get_lines() if list(l.get_xdata()) == [0.8, 0.8]]
    fig = ratio_map_figure(Figure(), rc.current_ratio_map(densities), real_psi_edge=0.8)
    assert fig.axes[0].get_ylabel() == "$R$ [m], outer midplane"


def test_case_key_and_plot_draw_each_coordinate(tmp_path, monkeypatch, capsys):
    from ashen.cases import CasesError, load_cases
    from ashen.cli import plot as plot_cli

    run, paths = _folder(tmp_path, with_r=True)
    (run / "jorek000000.h5").write_bytes(b"")              # plot reads the padding off it
    cases = tmp_path / "cases.toml"
    cases.write_text('[cases.run]\nsteps = [0, 100, 200]\nre_current_coords = ["Psi_N", "R"]\n')
    assert load_cases(cases, run_root=tmp_path)["run"].re_current_coords == ["Psi_N", "R"]
    monkeypatch.chdir(tmp_path)
    assert plot_cli.main(["--case", "run", "--diag", "re_current", "--dpi", "40"]) == 0
    for name in ("re_current.png", "re_current_ratio.png", "re_current_R.png",
                 "re_current_ratio_R.png"):
        assert (paths.profile_figures_dir / name).is_file(), name
    assert capsys.readouterr().out.count("step 200: total") == 1      # totals said once

    cases.write_text('[cases.run]\nsteps = [0]\nre_current_coords = "R"\n')
    assert load_cases(cases, run_root=tmp_path)["run"].re_current_coords == ["R"]
    cases.write_text('[cases.run]\nsteps = [0]\nre_current_coords = ["rho"]\n')
    with pytest.raises(CasesError, match="re_current_coords must be one or more of"):
        load_cases(cases, run_root=tmp_path)


def test_case_key_values_match_the_diagnostic():
    from ashen.cases import RE_CURRENT_COORDS

    assert RE_CURRENT_COORDS == rc.COORDS


def test_analyse_gathers_each_coordinate(tmp_path, monkeypatch):
    from ashen.cases import Case
    from ashen.cli import analyse as analyse_cli

    run, _ = _folder(tmp_path)
    (run / "jorek000000.h5").write_bytes(b"")
    monkeypatch.chdir(tmp_path)
    asked = []
    monkeypatch.setattr(analyse_cli, "_gather_zero_d", lambda *a, **k: None)
    monkeypatch.setattr(analyse_cli, "_gather_qprofile", lambda *a, **k: None)
    monkeypatch.setattr(analyse_cli.re_current_diag, "gather_re_current",
                        lambda jrun, paths, steps, **k: asked.append(k["coords_var"]) or 2)
    case = Case(name="run", steps=[0], re_current_coords=["Psi_N", "R"])
    analyse_cli._run_case(case, diags=["re_current"], force=False, n_workers=1, omp_threads=1)
    assert asked == ["Psi_N", "R"]


def test_viewer_switches_between_psi_n_and_r(tmp_path):
    w = pytest.importorskip("ipywidgets")
    from ashen import viewer

    run, _ = _folder(tmp_path, with_r=True)
    assert viewer.re_current_steps(run, "R") == STEPS
    _, _, holder = viewer.re_current_view(run).children
    controls, canvas, ratio = holder.children[0].children
    coords, region, step, *_ = controls.children
    shown = bytes(canvas.children[0].value)
    coords.value = "R"
    assert bytes(canvas.children[0].value) != shown and step.value == STEPS[-1]
    assert bytes(ratio.children[0].value[:4]) == b"\x89PNG"

    # a coordinate with no profiles says how to get them
    only_psi, _ = _folder(tmp_path / "other")
    _, _, holder = viewer.re_current_view(only_psi).children
    controls, canvas, ratio = holder.children[0].children
    controls.children[0].value = "R"
    assert isinstance(canvas.children[0], w.HTML) and "re_current_coords" in canvas.children[0].value
    assert ratio.children == ()


# --- l_i under the ratio map --------------------------------------------------------


def test_li_series_reads_li3_and_the_plasma_s_own_where_it_can(tmp_path):
    from ashen.diagnostics.equilibrium import achieved_q_li, li_series

    run = tmp_path / "run"
    (run / "postproc").mkdir(parents=True)
    paths = RunPaths(run, pad_width=6)
    psi_n = np.linspace(0.01, 0.99, 50)
    for step, li3 in ((0, 1.5), (100, 1.2)):
        paths.zero_d(step).write_text(f"psi_axis psi_bnd R_axis li3\n-1.0 0.0 1.5 {li3}\n")
    lines = ["# Psi_n q", "# time step #000000"] + [f"{p} {1 + 2.5 * p}" for p in psi_n]
    paths.qprofile(0).write_text("\n".join(lines) + "\n")       # step 100 has no q-profile

    li = li_series(paths, [0, 100, 200], f0=3.0)
    np.testing.assert_allclose(li.li3[:2], [1.5, 1.2])
    assert np.isnan(li.li3[2])                                  # no zeroD
    assert li.li_plasma[0] == pytest.approx(achieved_q_li(paths, 0, f0=3.0).li)
    assert np.isnan(li.li_plasma[1:]).all()
    assert np.isnan(li_series(paths, [0], f0=None).li_plasma).all()   # no F0: li3 only


def test_li_series_reads_the_edge_q_from_the_q_profile_and_q95_from_zeroD(tmp_path):
    from ashen.diagnostics.equilibrium import achieved_q_li, li_series

    run = tmp_path / "run"
    (run / "postproc").mkdir(parents=True)
    paths = RunPaths(run, pad_width=6)
    psi_n = np.linspace(0.01, 0.99, 50)
    paths.zero_d(0).write_text("psi_axis psi_bnd R_axis li3 q95\n-1.0 0.0 1.5 1.4 -3.1\n")
    paths.zero_d(100).write_text("psi_axis psi_bnd R_axis li3\n-1.0 0.0 1.5 1.2\n")   # no q95
    lines = ["# Psi_n q", "# time step #000000"] + [f"{p} {-(1 + 2.5 * p)}" for p in psi_n]
    paths.qprofile(0).write_text("\n".join(lines) + "\n")       # step 100 has no q-profile

    li = li_series(paths, [0, 100], f0=None)                     # the edge q needs no F0
    assert li.q_edge[0] == pytest.approx(1 + 2.5 * 0.99)         # |q| at the last point (edge 1.0)
    assert np.isnan(li.q_edge[1])
    assert li.q95[0] == pytest.approx(3.1) and np.isnan(li.q95[1])

    paths.real_psi_edge.write_text("0.8\n")                    # a real plasma edge inside the domain
    li = li_series(paths, [0], f0=3.0)
    assert li.q_edge[0] == pytest.approx(1 + 2.5 * 0.8)
    assert li.q_edge[0] == pytest.approx(achieved_q_li(paths, 0, f0=3.0).q_edge)


def test_ratio_map_figure_puts_li_under_the_map_on_the_same_time_axis(tmp_path):
    from matplotlib.figure import Figure

    from ashen.diagnostics.equilibrium import LiSeries
    from ashen.plotting.re_current import plot_current_ratio_map, ratio_map_figure

    _, paths = _folder(tmp_path)
    ratio_map = rc.current_ratio_map(rc.current_density_series(paths, STEPS))
    li = LiSeries(STEPS, np.array([1.5, 1.4, 1.2]), np.array([1.3, np.nan, 1.1]))
    fig = ratio_map_figure(Figure(layout="constrained"), ratio_map, [0.0, 1e-4, 2e-4], li=li)
    ax_map, ax_li, _bar = fig.axes
    assert ax_li.get_xlabel() == "t [ms]" and ax_map.get_xlabel() == ""
    assert ax_map.get_shared_x_axes().joined(ax_map, ax_li)
    by_label = {line.get_label(): line for line in ax_li.get_lines()}
    assert len(by_label) == 2
    li3 = next(l for name, l in by_label.items() if "zeroD" in name)
    np.testing.assert_allclose(li3.get_ydata(), [1.5, 1.4, 1.2])
    np.testing.assert_allclose(li3.get_xdata(), [0.0, 0.1, 0.2])

    only_li3 = LiSeries(STEPS, np.array([1.5, 1.4, 1.2]), np.full(3, np.nan))
    fig = ratio_map_figure(Figure(layout="constrained"), ratio_map, None, li=only_li3)
    assert len(fig.axes[1].get_lines()) == 1 and fig.axes[1].get_xlabel() == "Time step"

    assert plot_current_ratio_map(ratio_map, tmp_path / "f" / "r.png", li=li).is_file()
    assert len(ratio_map_figure(Figure(), ratio_map).axes) == 2      # without li: as before


def test_ratio_map_figure_puts_the_edge_q_under_li_when_there_is_one(tmp_path):
    from matplotlib.figure import Figure

    from ashen.diagnostics.equilibrium import LiSeries
    from ashen.plotting.re_current import plot_current_ratio_map, ratio_map_figure

    _, paths = _folder(tmp_path)
    ratio_map = rc.current_ratio_map(rc.current_density_series(paths, STEPS))
    li = LiSeries(STEPS, np.array([1.5, 1.4, 1.2]), np.full(3, np.nan),
                  np.array([3.1, 3.0, np.nan]), np.array([3.4, 3.3, 3.2]))
    fig = ratio_map_figure(Figure(layout="constrained"), ratio_map, [0.0, 1e-4, 2e-4], li=li)
    ax_map, ax_li, ax_q, _bar = fig.axes
    assert ax_q.get_xlabel() == "t [ms]" and ax_li.get_xlabel() == "" and ax_map.get_xlabel() == ""
    assert ax_map.get_shared_x_axes().joined(ax_map, ax_q)
    lines = {line.get_label(): line for line in ax_q.get_lines()}
    assert len(lines) == 2
    q95 = next(l for name, l in lines.items() if "q_{95}" in name)
    np.testing.assert_allclose(q95.get_ydata(), [3.4, 3.3, 3.2])
    np.testing.assert_allclose(q95.get_xdata(), [0.0, 0.1, 0.2])

    no_q = LiSeries(STEPS, np.array([1.5, 1.4, 1.2]), np.full(3, np.nan), np.full(3, np.nan), np.full(3, np.nan))
    assert len(ratio_map_figure(Figure(layout="constrained"), ratio_map, None, li=no_q).axes) == 3   # map, l_i, bar
    assert plot_current_ratio_map(ratio_map, tmp_path / "f" / "q.png", li=li).is_file()


# --- the current inside the plasma edge only ---------------------------------------


def _restart(path, *, index, zj, n_re, n_rho=41, n_theta=64):
    """A polar-grid restart around (1.5, 0) with radius 0.4, psi_N = rho^2
    (psi_axis_t / psi_bnd_t set so), toroidal current zj(R, Z) and runaway
    density n_re(R, Z) (n = 0 only)."""
    h5py = pytest.importorskip("h5py")
    rho, theta = np.meshgrid(np.linspace(0, 1, n_rho),
                             np.linspace(0, 2 * np.pi, n_theta, endpoint=False), indexing="ij")
    R, Z = (1.5 + 0.4 * rho * np.cos(theta)).ravel(), (0.4 * rho * np.sin(theta)).ravel()
    node = np.arange(n_rho * n_theta).reshape(n_rho, n_theta)
    quads = np.array([
        [node[i, j], node[i + 1, j], node[i + 1, (j + 1) % n_theta], node[i, (j + 1) % n_theta]]
        for i in range(n_rho - 1) for j in range(n_theta)
    ])
    values = np.zeros((8, 4, 1, R.size))
    values[0, 0, 0] = -1.0 + rho.ravel() ** 2
    values[2, 0, 0] = zj(R, Z)
    values[7, 0, 0] = n_re(R, Z) * R * 1e-20          # any positive scale: shares only
    x = np.zeros((2, 4, 1, R.size))
    x[0, 0, 0], x[1, 0, 0] = R, Z
    with h5py.File(path, "w") as f:
        f["values"], f["x"] = values, x
        f["central_density"], f["central_mass"] = [0.01], [2.0]
        f["index_now"], f["n_period"] = [index], [1]
        f["psi_axis_t"], f["psi_bnd_t"] = np.full(max(index, 1), -1.0), np.zeros(max(index, 1))
        f["vertex"], f["n_elements"] = quads.T + 1, [len(quads)]


def test_plasma_share_matches_the_analytic_integral(tmp_path):
    """Uniform zj: the share of -zj/R inside psi_N <= e is, over a circle of
    radius a around R0, (R0 - sqrt(R0^2 - a^2 e)) / (R0 - sqrt(R0^2 - a^2))."""
    _restart(tmp_path / "r.h5", index=1, zj=lambda R, Z: -np.ones_like(R),
             n_re=lambda R, Z: np.ones_like(R))
    for edge in (0.3, 0.6833):
        share = rc.plasma_share(tmp_path / "r.h5", edge)
        exact = (1.5 - np.sqrt(2.25 - 0.16 * edge)) / (1.5 - np.sqrt(2.25 - 0.16))
        assert share.total == pytest.approx(exact, rel=0.03)
        # n_RE uniform, F0/(|B| R) taken as 1: the plain area share, e
        assert share.re == pytest.approx(edge, rel=0.03)


def test_plasma_share_of_current_only_outside_or_only_inside(tmp_path):
    psi = lambda R, Z: ((R - 1.5) ** 2 + Z ** 2) / 0.16
    _restart(tmp_path / "r.h5", index=1,
             zj=lambda R, Z: np.where(psi(R, Z) >= 0.8, -1.0, 0.0),
             n_re=lambda R, Z: np.where(psi(R, Z) <= 0.3, 1.0, 0.0))
    share = rc.plasma_share(tmp_path / "r.h5", 0.6, F0=3.0)
    assert share.total == pytest.approx(0.0, abs=1e-12)
    assert share.re == pytest.approx(1.0, abs=1e-12)


def test_totals_inside_the_plasma(tmp_path):
    run, paths = _folder(tmp_path)
    psi = lambda R, Z: ((R - 1.5) ** 2 + Z ** 2) / 0.16
    # runaways only on rings well inside the edge (psi_N <= 0.45; the next ring
    # out, 0.49, carries none), so every triangle carrying them is inside 0.5
    for step in STEPS[:2]:                       # step 200 has no restart
        _restart(paths.restart(step), index=step + 1,
                 zj=lambda R, Z: np.where(psi(R, Z) <= 0.5, -2.0, -1.0),
                 n_re=lambda R, Z: np.where(psi(R, Z) <= 0.45, 1.0, 0.0))
    whole = rc.current_totals(paths, STEPS, 1.0)
    inside = rc.current_totals(paths, STEPS, 1.0, region="plasma", real_psi_edge=0.5)
    share = rc.plasma_share(paths.restart(0), 0.5)
    assert 0.5 < share.total < 1.0 and share.re == pytest.approx(1.0)
    np.testing.assert_allclose(inside.total[:2], whole.total[:2] * share.total)
    np.testing.assert_allclose(inside.re[:2], whole.re[:2])
    np.testing.assert_allclose(inside.thermal[:2], inside.total[:2] - inside.re[:2])
    assert np.isnan(inside.total[2]) and np.isnan(inside.re[2])
    with pytest.raises(ValueError, match="region must be"):
        rc.current_totals(paths, STEPS, 1.0, region="core")


def test_viewer_toggles_between_the_whole_domain_and_the_plasma(tmp_path):
    w = pytest.importorskip("ipywidgets")
    from ashen import viewer

    run, paths = _folder(tmp_path)
    for step in STEPS:
        _restart(paths.restart(step), index=step + 1, zj=lambda R, Z: -np.ones_like(R),
                 n_re=lambda R, Z: np.ones_like(R))
    fig = viewer.re_current_figure(run, 100, region="plasma")
    assert fig.axes[0].get_title(loc="left").startswith("Current inside the plasma edge")
    assert viewer.re_current_figure(run, 100).axes[0].get_title(loc="left") == \
        "Current through the poloidal plane"
    _, _, holder = viewer.re_current_view(run).children
    controls, canvas, _ = holder.children[0].children
    coords, region, step, *_ = controls.children
    assert region.value == "domain"
    before = bytes(canvas.children[0].value)
    region.value = "plasma"
    assert bytes(canvas.children[0].value) != before


def test_area_inside_a_cut_triangle():
    from ashen.diagnostics.re_current import _area_inside

    tri = np.array([[0.0, 1.0, 2.0]])
    levels = (-1.0, 0.5, 1.0, 1.5, 3.0)
    expected = (0.0, 0.125, 0.5, 0.875, 1.0)     # linear 0..2 over the triangle
    for level, want in zip(levels, expected):
        assert _area_inside(tri, level)[0] == pytest.approx(want)
    assert _area_inside(np.array([[1.0, 1.0, 1.0]]), 1.0)[0] == 1.0
    assert _area_inside(np.array([[1.0, 1.0, 1.0]]), 0.9)[0] == 0.0
