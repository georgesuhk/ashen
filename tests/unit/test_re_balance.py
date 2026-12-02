"""Which term moves the runaway density: diagnostics.re_balance and its
case-viewer panel."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

h5py = pytest.importorskip("h5py")

from ashen.diagnostics.re_balance import (  # noqa: E402
    StreamingParameters, streaming_parameters, term_balance,
)
from ashen.physics import ELEMENTARY_CHARGE, MU_0  # noqa: E402

RHO_0 = 0.01 * 1e20 * 2.0 * 1.66053906660e-27
FT = 2.0e-9                                   # the restarts' sqrt_mu0_rho0
N_PEAK = 5.0e16
A_U = 1e-3                                    # u = A_U Z: v_R = -R A_U / FT


def _grid(n_rho=31, n_theta=48):
    rho, theta = np.meshgrid(np.linspace(0, 1, n_rho),
                             np.linspace(0, 2 * np.pi, n_theta, endpoint=False), indexing="ij")
    R, Z = (1.5 + 0.4 * rho * np.cos(theta)).ravel(), (0.4 * rho * np.sin(theta)).ravel()
    node = np.arange(n_rho * n_theta).reshape(n_rho, n_theta)
    quads = np.array([
        [node[i, j], node[i + 1, j], node[i + 1, (j + 1) % n_theta], node[i, (j + 1) % n_theta]]
        for i in range(n_rho - 1) for j in range(n_theta)
    ])
    return R, Z, quads


def _write(path, R, Z, quads, *, index, n, u):
    """A restart with n_RE = n (m^-3, n = 0 only), u = u (n = 0 only), and
    psi_N = rho^2."""
    values = np.zeros((8, 4, 3, R.size))
    psi_n = ((R - 1.5) ** 2 + Z ** 2) / 0.16
    values[0, 0, 0] = -1.0 + psi_n
    values[1, 0, 0] = u
    values[2, 0, 0] = -5.0 * (1 - psi_n) - 1e-6
    values[7, 0, 0] = n * ELEMENTARY_CHARGE * R / np.sqrt(RHO_0 / MU_0)
    x = np.zeros((2, 4, 1, R.size))
    x[0, 0, 0], x[1, 0, 0] = R, Z
    with h5py.File(path, "w") as f:
        f["values"], f["x"] = values, x
        f["central_density"], f["central_mass"] = [0.01], [2.0]
        f["index_now"], f["n_period"] = [index], [1]
        f["t_now"], f["sqrt_mu0_rho0"] = [float(index)], [FT]
        f["psi_axis_t"], f["psi_bnd_t"] = np.full(index, -1.0), np.zeros(index)
        f["vertex"], f["n_elements"] = quads.T + 1, [len(quads)]


def _exb_rate(R, Z, n_of):
    """The E x B term for u = A_U Z, n = n_of(R, Z), q = R n:
    (R (q_R u_Z - q_Z u_R) + 2 q u_Z) / R / FT = A_U (3 n + R n_R) / FT."""
    h = 1e-6
    n_R = (n_of(R + h, Z) - n_of(R - h, Z)) / (2 * h)
    return A_U * (3 * n_of(R, Z) + R * n_R) / FT


PARAMS = StreamingParameters(re_adv_fact=0.1, vpar_re_sign=-1.0, F0=3.0, gamma_rel=39.0,
                             sources={})


@pytest.fixture
def advected(tmp_path):
    """Three restarts (steps 100, 120, 140, t = index * FT) whose n_RE changes
    by exactly the E x B term of u = A_U Z."""
    R, Z, quads = _grid()
    n_of = lambda R, Z: N_PEAK * np.exp(-((R - 1.45) ** 2 + (Z - 0.05) ** 2) / 0.02)
    n, rate = n_of(R, Z), _exb_rate(R, Z, n_of)
    dt_half = 20 * FT
    for step, sign in ((100, -1), (120, 0), (140, +1)):
        _write(tmp_path / f"jorek{step:05d}.h5", R, Z, quads, index=step,
               n=n + sign * dt_half * rate, u=A_U * Z)
    return tmp_path


def test_a_change_made_by_the_exb_term_matches_it_in_position_and_strength(advected):
    f = lambda s: advected / f"jorek{s:05d}.h5"
    b = term_balance(f(100), f(120), f(140), PARAMS, flow="all", n_grid=80)
    assert b.steps == (100, 120, 140) and b.dt == pytest.approx(40 * FT)
    r = b.correlations()
    assert r["exb"] > 0.97 and abs(r["streaming"]) < r["exb"]
    fit = b.fit()
    assert fit["exb"] == pytest.approx(1.0, abs=0.05) and fit["explained"] > 0.95
    # the baseline is told apart: a localised blob advected by a sheared flow is no rigid slide
    assert abs(b.rigid_shift()["r"]) < r["exb"]


def test_kink_flow_leaves_out_the_n0_flow(advected):
    f = lambda s: advected / f"jorek{s:05d}.h5"
    b = term_balance(f(100), f(120), f(140), PARAMS, flow="kink", n_grid=60)
    assert float(np.ma.abs(b.terms["exb"]).max()) == 0.0 and b.max_speed == 0.0
    assert np.isnan(b.correlations()["exb"])


def test_a_rigid_slide_is_the_baseline(tmp_path):
    R, Z, quads = _grid()
    n_of = lambda R, Z: N_PEAK * np.exp(-((R - 1.5) ** 2 + Z ** 2) / 0.03)
    v_Z = 1e5                                  # m/s, the whole profile moving up
    for step, sign in ((100, -1), (120, 0), (140, +1)):
        shift = sign * v_Z * 20 * FT
        _write(tmp_path / f"jorek{step:05d}.h5", R, Z, quads, index=step,
               n=n_of(R, Z - shift), u=np.zeros_like(R))
    f = lambda s: tmp_path / f"jorek{s:05d}.h5"
    base = term_balance(f(100), f(120), f(140), PARAMS, n_grid=80).rigid_shift()
    assert base["r"] > 0.99
    assert base["v_Z"] == pytest.approx(v_Z, rel=0.02) and abs(base["v_R"]) < 0.02 * v_Z


def test_one_sided_difference_and_a_bad_flow_name(advected):
    f = lambda s: advected / f"jorek{s:05d}.h5"
    b = term_balance(f(120), f(120), f(140), PARAMS, n_grid=40)
    assert b.steps == (120, 120, 140) and b.dt == pytest.approx(20 * FT)
    with pytest.raises(ValueError, match="flow must be"):
        term_balance(f(100), f(120), f(140), PARAMS, flow="n1")
    with pytest.raises(ValueError, match="no positive time difference"):
        term_balance(f(120), f(120), f(120), PARAMS)


def test_streaming_parameters_come_from_the_log_then_in_main_then_jorek(tmp_path):
    (tmp_path / "log").write_text(
        " re_adv_fact          =   1.0000E-01\n F0 = 3.7\n re_adv_fact          =   2.0000E-01\n",
        encoding="utf-8")
    (tmp_path / "in_main").write_text(" &in1\n vpar_re_sign = 1\n re_adv_fact = 0.5\n&end\n")
    p = streaming_parameters(tmp_path / "log", tmp_path / "in_main")
    assert (p.re_adv_fact, p.vpar_re_sign, p.F0, p.gamma_rel) == (0.2, 1.0, 3.7, 39.0)
    assert p.sources == {"re_adv_fact": "log", "vpar_re_sign": "in_main", "F0": "log",
                         "gamma_rel": "JOREK default"}
    assert p.vlight_adv(FT) == pytest.approx(0.2 * 299792458.0 * FT * np.sqrt(1 - 1 / 39**2))
    (tmp_path / "log").write_text("nothing\n")
    with pytest.raises(ValueError, match="no F0"):
        streaming_parameters(tmp_path / "log", tmp_path / "in_main")


# --- the viewer panel ---------------------------------------------------------------


@pytest.fixture
def run(advected):
    (advected / "in_main").write_text(" &in1\n vpar_re_sign = -1\n F0 = 3.0\n&end\n")
    (advected / "log").write_text(" re_adv_fact = 0.1\n", encoding="utf-8")
    return advected


def test_figure_shows_each_term_with_its_r_and_the_baseline(run):
    from ashen import viewer

    fig = viewer.re_balance_figure(run, 120, flow="all")
    titles = [ax.get_title(loc="left") for ax in fig.axes if ax.get_title(loc="left")]
    assert titles[0].startswith("Actual ∂n_RE/∂t, restarts 100 → 140")
    assert titles[1].startswith("E×B term (every n):  r = +")
    assert float(titles[1].rsplit("r = ", 1)[1]) > 0.97
    assert titles[2].startswith("Parallel streaming term:  r = ")
    text = fig._suptitle.get_text()
    assert "Baseline: the n_RE profile sliding rigidly" in text
    assert "re_adv_fact = 0.1 (log)" in text and "F0 = 3 (in_main)" in text
    assert "gamma_rel = 39 (JOREK default)" in text
    first = viewer.re_balance_figure(run, 100, toroidal_average=True)   # one-sided at the start
    assert "restarts 100 → 120" in first.axes[0].get_title(loc="left")
    assert "averaged over φ" in first._suptitle.get_text()


def test_view_redraws_and_refuses_a_run_without_the_re_fluid(run):
    w = pytest.importorskip("ipywidgets")
    from ashen import viewer

    controls, canvas = viewer.re_balance_view(run).children
    step, phi, flow, average = controls.children
    assert step.value == 140 and flow.value == "kink"
    for control, value in ((step, 120), (flow, "all"), (average, True)):
        before = bytes(canvas.children[0].value)
        control.value = value
        assert bytes(canvas.children[0].value) != before
    assert phi.disabled
    assert any(title.startswith("Which term moves the runaway density") for title, _, _ in viewer._SECTIONS)
    (run / "in_main").write_text(" &in1\n eta = 1e-6\n&end\n")
    assert "not a run with the RE fluid" in viewer.re_balance_view(run).value
