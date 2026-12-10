"""The runaway density read from a restart (diagnostics.re_density) and
its view in the case viewer."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

h5py = pytest.importorskip("h5py")

from ashen.diagnostics.re_density import read_re_density  # noqa: E402
from ashen.physics import ELEMENTARY_CHARGE, MU_0  # noqa: E402

C = 299792458.0
AMU = 1.66053906660e-27
N_PEAK = 5.0e16            # m^-3, on axis
CENTRAL_DENSITY, CENTRAL_MASS = 0.01, 2.0


def _restart(path, *, index=0, lost=0.0, sign=-1.0, n_tor=3, with_elements=True, pocket=0.0):
    """A restart on a 21 x 32 polar grid of quads around (1.5, 0): n_RE =
    N_PEAK (1 - lost) (1 - rho^2), stored JOREK's way (normalised, times
    ``sign``), with an n = 1 cos part of 1e-3 of it."""
    n_rho, n_theta = 21, 32
    rho, theta = np.meshgrid(np.linspace(0, 1, n_rho), np.linspace(0, 2 * np.pi, n_theta, endpoint=False),
                             indexing="ij")
    R, Z = (1.5 + 0.4 * rho * np.cos(theta)).ravel(), (0.4 * rho * np.sin(theta)).ravel()
    node = np.arange(n_rho * n_theta).reshape(n_rho, n_theta)
    quads = np.array([
        [node[i, j], node[i + 1, j], node[i + 1, (j + 1) % n_theta], node[i, (j + 1) % n_theta]]
        for i in range(n_rho - 1) for j in range(n_theta)
    ])
    rho_0 = CENTRAL_DENSITY * 1e20 * CENTRAL_MASS * AMU
    n_si = N_PEAK * (1 - lost) * (1 - rho.ravel() ** 2)
    if pocket:
        # a local undershoot near the edge (rho = 0.9, a few nodes) to
        # -pocket times the peak: what a nonlinear phase can produce
        n_si[node[18, 4:7].ravel()] = -pocket * N_PEAK
    stored = sign * n_si * ELEMENTARY_CHARGE * R / np.sqrt(rho_0 / MU_0)
    values = np.zeros((8, 4, n_tor, R.size))
    values[0, 0, 0] = rho.ravel() ** 2 - 1.0
    values[2, 0, 0] = -5.0 * (1 - rho.ravel() ** 2) - 1e-6
    values[7, 0, 0] = stored
    if n_tor > 1:
        values[7, 0, 1] = 1e-3 * stored
    x = np.zeros((2, 4, 1, R.size))
    x[0, 0, 0], x[1, 0, 0] = R, Z
    with h5py.File(path, "w") as f:
        f["values"], f["x"] = values, x
        f["central_density"], f["central_mass"] = [CENTRAL_DENSITY], [CENTRAL_MASS]
        f["index_now"], f["n_period"] = [index], [1]
        f["t_now"], f["sqrt_mu0_rho0"] = [float(index)], [2.0e-9]
        if index:
            trace = np.zeros(index)
            trace[-1] = -4.2e5
            f["Ipre_tot_t"] = trace
        if with_elements:
            f["vertex"], f["n_elements"] = quads.T + 1, [len(quads)]
    return n_si


def test_density_is_in_si_and_positive_whatever_sign_jorek_stored(tmp_path):
    n_si = _restart(tmp_path / "jorek00000.h5")
    d = read_re_density(tmp_path / "jorek00000.h5")
    np.testing.assert_allclose(d.n0, n_si, rtol=1e-12, atol=1.0)
    assert d.n0.max() == pytest.approx(N_PEAK) and d.index == 0 and np.isnan(d.ipre_tot)

    _restart(tmp_path / "jorek00100.h5", index=100, sign=+1.0)
    other = read_re_density(tmp_path / "jorek00100.h5")
    np.testing.assert_allclose(other.n0, n_si, rtol=1e-12, atol=1.0)
    assert other.time == pytest.approx(100 * 2.0e-9) and other.ipre_tot == pytest.approx(4.2e5)


@pytest.mark.parametrize("sign", [-1.0, +1.0])
def test_a_negative_pocket_deeper_than_the_peak_does_not_flip_the_density(tmp_path, sign):
    # qa3.1_g1.8, t = 388: n_RE undershot to -0.18 against a peak of +0.18
    # and the old rule (sign of the largest value) negated the whole field
    n_si = _restart(tmp_path / "jorek00000.h5", sign=sign, pocket=1.6)
    d = read_re_density(tmp_path / "jorek00000.h5")
    np.testing.assert_allclose(d.n0, n_si, rtol=1e-12, atol=1.0)
    assert d.n0.max() == pytest.approx(N_PEAK) and d.n0.min() == pytest.approx(-1.6 * N_PEAK)


def test_harmonics_follow_jorek_s_toroidal_basis(tmp_path):
    n_si = _restart(tmp_path / "jorek00000.h5")
    d = read_re_density(tmp_path / "jorek00000.h5")
    # harmonic 2 is cos(phi): +1e-3 at phi = 0, nothing at 90 degrees, -1e-3 at 180
    np.testing.assert_allclose(d.at(0.0), 1.001 * n_si, rtol=1e-12, atol=1.0)
    np.testing.assert_allclose(d.at(np.pi / 2), n_si, rtol=1e-12, atol=1.0)
    np.testing.assert_allclose(d.at(np.pi, perturbation=True), -1e-3 * n_si, rtol=1e-9, atol=1.0)
    assert d.mode_amplitudes() == pytest.approx({0: N_PEAK, 1: 1e-3 * N_PEAK})


def test_current_is_e_c_times_the_density_integral(tmp_path):
    _restart(tmp_path / "jorek00000.h5")
    d = read_re_density(tmp_path / "jorek00000.h5")
    # the integral of N (1 - rho^2) over a disc of radius a is N pi a^2 / 2
    exact = ELEMENTARY_CHARGE * C * N_PEAK * np.pi * 0.4**2 / 2
    assert d.current() == pytest.approx(exact, rel=0.02)       # linear on a coarse grid
    assert len(d.triangles) == 2 * 20 * 32

    _restart(tmp_path / "jorek00200.h5", index=200, lost=0.25)
    assert read_re_density(tmp_path / "jorek00200.h5").current() == pytest.approx(0.75 * d.current())


def test_change_is_zero_only_for_an_identical_density(tmp_path):
    from ashen.diagnostics.re_density import density_change

    _restart(tmp_path / "jorek00000.h5")
    _restart(tmp_path / "jorek00100.h5", index=100, sign=+1.0)       # same density, other sign stored
    a, same = read_re_density(tmp_path / "jorek00000.h5"), read_re_density(tmp_path / "jorek00100.h5")
    c = density_change(same, a)
    assert c.identical and c.rms == c.peak == c.rms_n0 == c.peak_n0 == 0.0 and c.reference_index == 0

    # a quarter lost everywhere, every harmonic alike: RMS and peak both 25 %
    _restart(tmp_path / "jorek00200.h5", index=200, lost=0.25)
    c = density_change(read_re_density(tmp_path / "jorek00200.h5"), a)
    assert not c.identical
    assert c.rms == pytest.approx(0.25) and c.peak == pytest.approx(0.25)
    assert c.rms_n0 == pytest.approx(0.25) and c.peak_n0 == pytest.approx(0.25)


def test_change_in_the_n_gt_0_part_alone_leaves_n0_untouched(tmp_path):
    from ashen.diagnostics.re_density import density_change

    _restart(tmp_path / "jorek00000.h5")
    _restart(tmp_path / "jorek00100.h5", index=100, n_tor=1)       # the n = 1 part gone
    a, flat = read_re_density(tmp_path / "jorek00000.h5"), read_re_density(tmp_path / "jorek00100.h5")
    c = density_change(flat, a)                                      # fewer harmonics: padded with zeros
    assert c.rms_n0 == 0.0 and c.peak_n0 == 0.0
    # the n = 1 cos part was 1e-3 of n0: its RMS over a turn is 1e-3/sqrt(2) of n0's (to first order)
    assert c.rms == pytest.approx(1e-3 / np.sqrt(2), rel=1e-3)
    assert c.peak == pytest.approx(1e-3 / 1.001, rel=1e-6)          # at phi = pi, against the peak at phi = 0


def test_change_refuses_two_different_grids(tmp_path):
    from ashen.diagnostics.re_density import density_change

    _restart(tmp_path / "jorek00000.h5")
    a = read_re_density(tmp_path / "jorek00000.h5")
    moved = type(a)(**{**a.__dict__, "R": a.R + 0.01})
    with pytest.raises(ValueError, match="different grids"):
        density_change(moved, a)


def test_sampling_is_linear_inside_skips_collapsed_triangles_and_is_nan_outside():
    from ashen.diagnostics.re_density import sample_nodes

    # a unit square as two triangles, plus a zero-area triangle on its corner
    R = np.array([0.0, 1.0, 1.0, 0.0])
    Z = np.array([0.0, 0.0, 1.0, 1.0])
    tri = np.array([[0, 0, 1], [0, 1, 2], [0, 2, 3]])
    values = 2.0 + 3.0 * R - 5.0 * Z                                # linear: reproduced exactly
    r = np.array([0.25, 0.9, 0.5, 1.5, 0.0])
    z = np.array([0.5, 0.1, 0.5, 0.5, 0.0])
    got = sample_nodes(R, Z, tri, values, r, z)
    np.testing.assert_allclose(got[[0, 1, 2, 4]], (2.0 + 3.0 * r - 5.0 * z)[[0, 1, 2, 4]], rtol=1e-12)
    assert np.isnan(got[3])


def test_a_file_without_the_normalisation_says_so(tmp_path):
    with h5py.File(tmp_path / "jorek00000.h5", "w") as f:
        f["values"], f["x"] = np.zeros((8, 4, 1, 5)), np.zeros((2, 4, 1, 5))
    with pytest.raises(ValueError, match="no central_density, central_mass"):
        read_re_density(tmp_path / "jorek00000.h5")


@pytest.fixture
def run(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "in_main").write_text(" &in1\n vpar_re_sign = 1\n&end\n")
    _restart(folder / "jorek00000.h5")
    _restart(folder / "jorek00200.h5", index=200, lost=0.25)
    return folder


def test_figure_shows_the_map_the_profile_and_what_was_lost(run):
    from ashen import viewer

    fig = viewer.re_density_figure(run, 200)
    ax_map, ax_n, ax_modes = fig.axes[:3]
    assert "step 200" in ax_map.get_title(loc="left") and "t = 0.0004 ms" in ax_map.get_title(loc="left")
    assert "-25.00% against step 0" in fig._suptitle.get_text()
    assert "Ipre_tot at this step: 420.00 kA" in fig._suptitle.get_text()
    assert [t.get_text() for t in ax_n.get_legend().get_texts()] == ["step 0", "step 200"]
    # the total n_RE at phi = 0 along Z through the axis: n0 (1 + 1e-3 cos phi), units of 1e16 m^-3
    r, cut = ax_n.get_lines()[1].get_data()
    assert np.nanmax(cut) == pytest.approx(0.75 * 5.0 * 1.001, rel=1e-3)
    assert r[np.nanargmax(cut)] == pytest.approx(1.5, abs=0.01)
    assert ax_n.get_xlabel() == "R [m]" and "Z = 0.000 m" in ax_n.get_title(loc="left")
    np.testing.assert_allclose(ax_n.get_lines()[0].get_data()[1], cut / 0.75, rtol=1e-9, atol=1e-12)   # step 0, same phi
    assert [t.get_text() for t in ax_modes.get_xticklabels()] == ["0", "1"]

    part = viewer.re_density_figure(run, 200, phi=180, perturbation=True)
    assert "n > 0 part" in part.axes[3].get_ylabel() and "180°" in part.axes[0].get_title(loc="left")
    # the n > 0 part at phi = 180 deg is -1e-3 n0, in its own power of ten (1e13 m^-3 here)
    assert np.nanmin(part.axes[1].get_lines()[1].get_data()[1]) == pytest.approx(-0.75 * 5.0, rel=1e-3)
    assert "n > 0 part" in part.axes[1].get_ylabel()
    # the first restart against itself: no reference curve, no percentage
    first = viewer.re_density_figure(run, 0)
    assert "against" not in first._suptitle.get_text()
    assert [t.get_text() for t in first.axes[1].get_legend().get_texts()] == ["step 0"]
    assert "first restart, nothing to compare with" in first._suptitle.get_text()


def test_figure_says_how_much_the_density_changed_since_the_first_and_previous_restart(run):
    from ashen import viewer

    title = viewer.re_density_figure(run, 200)._suptitle.get_text()
    assert "Change against the first restart, step 0: RMS 2.50e-01, peak 2.50e-01" in title
    assert "n = 0 alone: RMS 2.50e-01, peak 2.50e-01" in title
    assert "(the previous restart is the first one, step 0)" in title

    _restart(run / "jorek00400.h5", index=400, lost=0.25)          # nothing changed since 200
    lines = viewer.re_density_figure(run, 400)._suptitle.get_text().splitlines()
    assert lines[1].startswith("Change against the first restart, step 0: RMS 2.50e-01")
    assert lines[2] == ("Change against the previous restart, step 200: "
                        "none, identical on every node and harmonic")


def test_view_redraws_on_each_control_and_refuses_a_run_without_the_re_fluid(run):
    w = pytest.importorskip("ipywidgets")
    from ashen import viewer

    controls, canvas = viewer.re_density_view(run).children
    step, phi, part, flow = controls.children
    assert step.value == 200 and bytes(canvas.children[0].value[:4]) == b"\x89PNG"
    assert flow.value is None
    _set_u(run / "jorek00000.h5", lambda R, Z: 1e-3 * Z, n1=lambda R, Z: 1e-4 * R)
    for control, value in ((step, 0), (phi, 90), (part, True), (flow, "kink")):
        before = bytes(canvas.children[0].value)
        control.value = value
        assert bytes(canvas.children[0].value) != before
    assert any(title.startswith("Runaway density") for title, _, _ in viewer._SECTIONS)

    (run / "in_main").write_text(" &in1\n eta = 1e-6\n&end\n")
    refused = viewer.re_density_view(run)
    assert isinstance(refused, w.HTML) and "not a run with the RE fluid" in refused.value
    with pytest.raises(ValueError, match="not a run with the RE fluid"):
        viewer.re_density_figure(run, 0)


# --- E x B flow (diagnostics.re_flow) ------------------------------------------------


def _set_u(path, n0, *, n1=None):
    """Overwrite u in a restart written by _restart: harmonic 1 (n = 0) =
    n0(R, Z), harmonic 2 (cos phi) = n1(R, Z)."""
    with h5py.File(path, "a") as f:
        values = f["values"][()]
        R, Z = f["x"][0, 0, 0, :], f["x"][1, 0, 0, :]
        values[1, 0, :, :] = 0.0
        values[1, 0, 0] = n0(R, Z)
        if n1 is not None:
            values[1, 0, 1] = n1(R, Z)
        del f["values"]
        f["values"] = values


@pytest.mark.parametrize("u, v_R, v_Z", [
    (lambda R, Z: 0.02 * Z, lambda R, Z: -0.02 * R, lambda R, Z: 0.0 * R),
    (lambda R, Z: 0.02 * R, lambda R, Z: 0.0 * R, lambda R, Z: 0.02 * R),
])
def test_exb_velocity_is_jorek_s_v_exb(tmp_path, u, v_R, v_Z):
    """V_ExB_R = -R du/dZ / fact_time, V_ExB_Z = R du/dR / fact_time
    (mod_expression.f90:2310), exactly for a linear u."""
    from ashen.diagnostics.re_flow import read_exb_flow

    _restart(tmp_path / "jorek00000.h5")
    _set_u(tmp_path / "jorek00000.h5", u)
    flow = read_exb_flow(tmp_path / "jorek00000.h5")
    assert flow.fact_time == 2.0e-9                       # the restart's sqrt_mu0_rho0
    R, Z, vR, vZ = flow.velocity_on_grid(0.0, n_grid=40)
    RR, ZZ = np.meshgrid(R, Z)
    inside = ~vR.mask
    assert inside.sum() > 600 and vR.mask[0, 0]            # masked outside the circular grid
    np.testing.assert_allclose(vR[inside], (v_R(RR, ZZ) / 2.0e-9)[inside], rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(vZ[inside], (v_Z(RR, ZZ) / 2.0e-9)[inside], rtol=1e-6, atol=1e-3)


def test_exb_flow_follows_the_toroidal_angle_and_can_leave_out_n0(tmp_path):
    from ashen.diagnostics.re_flow import read_exb_flow

    _restart(tmp_path / "jorek00000.h5")
    _set_u(tmp_path / "jorek00000.h5", lambda R, Z: 0.02 * Z, n1=lambda R, Z: 0.01 * R)
    flow = read_exb_flow(tmp_path / "jorek00000.h5")
    _, _, vR, vZ = flow.velocity_on_grid(0.0, perturbation=True, n_grid=30)
    assert np.ma.abs(vR).max() < 1e-3 and np.ma.max(vZ) > 0      # cos(0) = 1: only the n = 1 part
    _, _, vR, vZ = flow.velocity_on_grid(np.pi / 2, perturbation=True, n_grid=30)
    assert np.ma.abs(vZ).max() < 1e-3                             # cos(pi/2) = 0
    _, _, vR, vZ = flow.velocity_on_grid(np.pi, perturbation=False, n_grid=30)
    assert np.ma.max(vZ) < 0 and np.ma.min(vR) < 0                # n = 1 reversed, n = 0 kept


def test_figure_draws_the_flow_over_the_density_map(run):
    from matplotlib.collections import LineCollection
    from ashen import viewer

    plain = viewer.re_density_figure(run, 200)
    _set_u(run / "jorek00200.h5", lambda R, Z: 0.0 * R, n1=lambda R, Z: 1e-4 * (R - 1.5) * Z)
    fig = viewer.re_density_figure(run, 200, flow="kink")
    ax_map = fig.axes[0]
    assert sum(isinstance(c, LineCollection) for c in ax_map.collections) > \
        sum(isinstance(c, LineCollection) for c in plain.axes[0].collections)
    assert "E×B flow (n > 0), width ∝ speed, max" in ax_map.get_xlabel()
    assert "Runaway density" in ax_map.get_title(loc="left")       # the n_RE map is still there
    assert "none in this restart" in viewer.re_density_figure(run, 0, flow="all").axes[0].get_xlabel()
    with pytest.raises(ValueError, match="flow must be one of"):
        viewer.re_density_figure(run, 200, flow="n=1")
