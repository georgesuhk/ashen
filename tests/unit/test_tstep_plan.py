"""ashen.tstep_plan -- a sequence of time steps from the GMRES iterations on record."""

from __future__ import annotations

import gzip
import json

import pytest

from ashen.tstep_history import RECORD_FILE, RunHistory, build_class, parse_job_log
from ashen.tstep_plan import (
    MAX_STAGES, MAX_STEP_RATIO, RAMP_STEPS, Settings, Stage, _placement, _ratio_rule, exe_build,
    format_plan, plan, planned_features, Plan,
)
from support import jorek_log_text

O0 = "-qopenmp -O0 -align -fpp -r8 -module .mod"
O3 = "-qopenmp -O3 -align -fpp -r8 -module .mod"
RE = {"re_adv_fact": 1.0, "Dre_par": 1e-10, "Dre_num": 1e-7, "Dre_iso": 0.0, "tgnum_nre": 4,
      "vpar_re_sign": -1}
EQ = {"qa": 2.1, "g": 2.8, "eta": 1e-3, "rho_const": 1e18, "with_refluid": True}


# --- the build class -----------------------------------------------------------------


@pytest.mark.parametrize("flags, expected", [
    (O0, "O0"), (O3, "optimised"), ("-qopenmp -O0 -O2 -fpp", "optimised"),
    ("-qopenmp -O2 -O0 -fpp", "O0"), ("-qopenmp -fpp -r8", "optimised"), (None, None),
])
def test_build_class_from_the_compile_flags(flags, expected):
    assert build_class(flags) == expected


def test_a_job_knows_its_build_and_re_settings_from_its_own_log(tmp_path):
    path = tmp_path / "log"
    path.write_text(jorek_log_text([(0.1, 5, True)] * 3, flags=O0, re=RE))
    job = parse_job_log(path)
    assert job.build == "O0" and job.params["compile_flags"] == O0
    assert job.params["Dre_par"] == pytest.approx(1e-10)
    assert job.params["tgnum_nre"] == 4 and job.params["vpar_re_sign"] == -1


def test_the_build_of_an_exe_is_read_from_the_flags_it_carries(tmp_path):
    exe = tmp_path / "jorek_model600_whatever_O3_name"      # the name says nothing
    exe.write_bytes(b"\x7fELF\x00\x01" + b"C Flags: -O2 -march=core-avx2\x00"
                    + O0.encode() + b" -lstdc++\x00\x02\x03")
    build, flags = exe_build(exe)
    assert build == "O0" and flags.startswith("-qopenmp -O0")
    (tmp_path / "plain").write_bytes(b"\x00nothing here\x00")
    assert exe_build(tmp_path / "plain")[0] is None
    assert exe_build(tmp_path / "missing")[0] is None


def test_planned_features_let_namelist_options_win():
    class Shot:
        eta, rho_const, qa, g = 1e-3, 1e18, 3.1, 1.6
        re_adv_fact, Dre_par, Dre_num, Dre_iso, vpar_re_sign = 1.0, 1e-10, 1e-7, 0.0, -1
        namelist_options = {"Dre_iso": 1e-3, "tgnum_nre": 4}

    f = planned_features(Shot())
    assert f["qa"] == 3.1 and f["g"] == 1.6 and f["tgnum_nre"] == 4
    assert f["log_Dre_iso"] == pytest.approx(-3) and f["log_Dre_par"] == pytest.approx(-6)


# --- campaigns on disk -----------------------------------------------------------------


def _write_inputs(run, max_iter=200):
    run.mkdir(parents=True, exist_ok=True)
    (run / "in_main").write_text(
        f"&in1\n gmres_max_iter = {max_iter}\n iter_precon = 40\n time_evol_scheme = 'Gears'\n"
        " use_strumpack = .true.\n n_radial = 60\n n_pol = 60\n&end\n")
    (run / "in_main_r").write_text((run / "in_main").read_text())


def _recorded_run(root, name, logs, *, growth, shot=EQ):
    """A run with a saved record: jobs from the given log texts, and growth."""
    run = root / name
    _write_inputs(run)
    jobs = []
    for i, text in enumerate(logs):
        path = run / f"job{i}.log"
        path.write_text(text)
        jobs.append(parse_job_log(path, source=path.name, sha256=f"{name}-{i}"))
        path.unlink()
    history = RunHistory(run, jobs, growth, dict(shot), [])
    with gzip.open(run / RECORD_FILE, "wt", encoding="utf-8") as f:
        json.dump(history.to_json(), f)
    return run


def _neighbour_logs(flags=O0, re=RE, hard_dt=0.01):
    """Linear to t = 100 at dt = 1 (2-5 iterations), then hard after the
    onset at t = 100: 120-180 iterations at dt = 0.01 to t = 120."""
    linear = jorek_log_text([(1.0, 3, True)] * 100, eta=1e-3, flags=flags, re=re)
    hard = jorek_log_text([(hard_dt, 120 + (k % 60), True) for k in range(int(20 / hard_dt))],
                          first_index=101, t0=100.0, eta=1e-3, flags=flags, re=re)
    return [linear, hard]


GROWTH = {"gamma": 0.3, "n": 1, "t_onset": 100.0, "t_last": 120.0, "ratio_last": 1e-2}


def _new_run(root, name="new"):
    run = root / name
    _write_inputs(run)
    (run / "shotfile.py").write_text("eta = 1e-3\nrho_const = 1e18\nqa = 2.1\ng = 2.8\n"
                                     "with_refluid = True\n")
    return run


def _planned():
    f = {"log_eta": -3.0, "log_n0": 18.0, "qa": 2.1, "g": 2.8, "re_adv_fact": 1.0,
         "log_Dre_par": -6.0, "log_Dre_num": -6.0, "log_Dre_iso": -6.0, "tgnum_nre": 4.0,
         "vpar_re_sign": -1.0}
    return f


def test_a_new_run_gets_large_steps_while_linear_and_small_ones_after_the_onset(tmp_path):
    _recorded_run(tmp_path, "nb", _neighbour_logs(), growth=GROWTH)
    new = _new_run(tmp_path)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="O0", t_now=None,
             settings=Settings(accuracy=1.0))
    assert p.stages and len(p.stages) <= MAX_STAGES
    # the linear phase runs at up to twice the steps on record there
    assert p.stages[0].dt >= 1.0
    # onset: the same equilibrium's, 2/gamma early
    assert p.onset == pytest.approx(100.0 - 2 / 0.3)
    hard = [s for s in p.stages if s.t_to > 100.0]
    assert hard and max(s.dt for s in hard) <= 0.02
    # the sequence covers the job's length, and no more than one step beyond
    assert p.stages[-1].t_to == pytest.approx(200.0, abs=p.stages[-1].dt)
    for a, b in zip(p.stages, p.stages[1:]):
        assert b.t_from == pytest.approx(a.t_to)
        assert b.dt <= MAX_STEP_RATIO * a.dt * (1 + 1e-9)
    text = format_plan(p)
    assert "tstep_n = [" in text and "build: O0" in text


def test_a_run_that_never_tried_larger_steps_does_not_hold_the_plan_back(tmp_path):
    # "big" ran its linear phase at dt = 1 with room to spare; "small" ran the
    # same phase at dt = 0.05, also easily: it only shows 0.05 was never hard
    _recorded_run(tmp_path, "big", _neighbour_logs(), growth=GROWTH)
    easy_small = jorek_log_text([(0.05, 3, True)] * 2000, eta=1e-3, flags=O0, re=RE)
    hard = _neighbour_logs()[1]
    _recorded_run(tmp_path, "small", [easy_small, hard], growth=GROWTH)
    new = _new_run(tmp_path)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="O0", t_now=None,
             settings=Settings(accuracy=1.0))
    linear = [s for s in p.stages if s.t_from < 50.0 and s.t_to > 10.0]
    assert linear and min(s.dt for s in linear) >= 1.0
    # where the solver struggled, the smallest record still binds
    hard_stages = [s for s in p.stages if s.t_to > 100.0]
    assert hard_stages and max(s.dt for s in hard_stages) <= 0.02


def test_a_struggling_step_binds_even_when_another_run_went_easily(tmp_path):
    # the same point: one run easy at dt = 1, the other near the cap at dt = 0.5
    _recorded_run(tmp_path, "easy", _neighbour_logs(), growth=GROWTH)
    tight = jorek_log_text([(0.5, 190, True)] * 200, eta=1e-3, flags=O0, re=RE)
    _recorded_run(tmp_path, "tight", [tight, _neighbour_logs()[1]], growth=GROWTH)
    new = _new_run(tmp_path)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="O0", t_now=None,
             settings=Settings(accuracy=1.0))
    linear = [s for s in p.stages if s.t_from < 50.0]
    assert linear and max(s.dt for s in linear) < 0.5


def test_runs_of_another_build_are_not_compared(tmp_path):
    _recorded_run(tmp_path, "optimised", _neighbour_logs(flags=O3), growth=GROWTH)
    new = _new_run(tmp_path)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="O0", t_now=None)
    assert not p.stages and "nothing to plan" in format_plan(p)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="optimised", t_now=None)
    assert p.stages


def test_the_nearest_settings_are_used(tmp_path):
    # a far run (much larger diffusion) got hard at dt = 0.001; the near one at 0.01
    far = dict(RE, Dre_par=1000.0, Dre_num=10.0)
    _recorded_run(tmp_path, "far", _neighbour_logs(re=far, hard_dt=0.001), growth=GROWTH)
    for k in range(3):
        _recorded_run(tmp_path, f"near{k}", _neighbour_logs(), growth=GROWTH)
    new = _new_run(tmp_path)
    p = plan(new, tmp_path, span=200.0, planned=_planned(), build="O0", t_now=None,
             settings=Settings(accuracy=1.0))
    assert all("far" not in track for track in p.tracks)
    assert min(s.dt for s in p.stages) >= 0.005


def test_a_copied_log_counts_once(tmp_path):
    logs = _neighbour_logs()
    _recorded_run(tmp_path, "a", logs, growth=GROWTH)
    run_b = _recorded_run(tmp_path, "b", logs, growth=GROWTH)
    # same sha256 as run a's jobs
    data = json.loads(gzip.open(run_b / RECORD_FILE, "rt").read())
    for i, job in enumerate(data["jobs"]):
        job["sha256"] = f"a-{i}"
    with gzip.open(run_b / RECORD_FILE, "wt") as f:
        json.dump(data, f)
    p = plan(_new_run(tmp_path), tmp_path, span=200.0, planned=_planned(), build="O0",
             t_now=None)
    assert len(p.tracks) == 1


def test_a_given_onset_moves_the_small_steps(tmp_path):
    _recorded_run(tmp_path, "nb", _neighbour_logs(), growth=GROWTH)
    p = plan(_new_run(tmp_path), tmp_path, span=400.0, planned=_planned(), build="O0",
             t_now=None, onset=300.0, settings=Settings(accuracy=1.0))
    assert p.onset == 300.0 and "given" in p.onset_source
    before = [s for s in p.stages if s.t_from < 290.0]
    assert before and min(s.dt for s in before) >= 1.0


def test_a_slower_run_spends_longer_in_each_phase():
    out = Plan(run_dir=None, t_start=0.0, span=1.0, onset=1000.0, gamma=0.03)
    place = _placement({"gamma": 0.3, "t_onset": 100.0}, out)
    assert place(10.0) == 10.0                          # start-up: its own time
    assert place(105.0) == pytest.approx(1000.0 + 5 * 10)
    # within STRETCH_RANGE
    out.gamma = 1e-6
    assert _placement({"gamma": 0.3, "t_onset": 100.0}, out)(105.0) == pytest.approx(1000.0 + 5 * 20)
    # an unsound rate: no stretching, own time
    assert _placement({"gamma": 1e-5, "t_onset": 100.0}, out)(105.0) == 105.0


def test_a_restart_follows_its_own_record_ahead(tmp_path):
    run = tmp_path / "run"
    _write_inputs(run)
    (run / "shotfile.py").write_text("eta = 1e-3\nrho_const = 1e18\nqa = 2.1\ng = 2.8\n"
                                     "with_refluid = True\n")
    (run / "job.1.out").write_text(jorek_log_text(
        [(0.1, 10, True)] * 50 + [(0.1, n, True) for n in range(60, 201, 10)],
        eta=1e-3, ending="gmresfail", flags=O0, re=RE))
    p = plan(run, span=10.0, t_now=4.0, settings=Settings(accuracy=10.0))
    assert p.build == "O0"
    near_crash = [s for s in p.stages if s.t_from >= 5.0 or s.t_to > 5.0]
    assert min(s.dt for s in near_crash) < 0.1      # it failed at dt = 0.1 ahead
    assert p.stages[0].dt <= MAX_STEP_RATIO * 0.1   # the step it restarts from


def test_the_ratio_rule_ramps_up_and_respects_the_budget():
    stages = [Stage(0.01, 0, 0.0, "hard"), Stage(1.0, 0, 10.0, "easy")]
    out = _ratio_rule(stages, [10.0, 1000.0], last_dt=None)
    dts = [s.dt for s in out]
    assert dts[0] == 0.01 and dts[-1] == 1.0
    assert all(b <= MAX_STEP_RATIO * a * (1 + 1e-9) for a, b in zip(dts, dts[1:]))
    assert all(s.nstep == RAMP_STEPS for s in out[1:-1])
    assert len(out) <= MAX_STAGES
    # with no spare stages the rise is held to the ratio
    full = [Stage(0.01, 0, float(i), "x") for i in range(MAX_STAGES - 1)] + [Stage(1.0, 0, 9.0, "y")]
    out = _ratio_rule(full, [float(i + 1) for i in range(MAX_STAGES - 1)] + [100.0], last_dt=None)
    assert len(out) == MAX_STAGES and out[-1].dt == pytest.approx(0.02)
    assert "held to x2" in out[-1].why


def _restart_run(tmp_path, text, *, max_iter=200, solver="use_strumpack"):
    run = tmp_path / "run"
    _write_inputs(run, max_iter=max_iter)
    if solver != "use_strumpack":
        for name in ("in_main", "in_main_r"):
            path = run / name
            path.write_text(path.read_text().replace("use_strumpack", solver))
    (run / "shotfile.py").write_text("eta = 1e-3\nrho_const = 1e18\nqa = 2.1\n")
    (run / "job.1.out").write_text(text)
    return run


def test_a_nan_crash_ahead_halves_its_step(tmp_path):
    run = _restart_run(tmp_path, jorek_log_text([(0.2, 5, True)] * 20, ending="nan", flags=O0))
    p = plan(run, span=4.0, t_now=1.0, settings=Settings(accuracy=10.0))
    assert max(s.dt for s in p.stages) == pytest.approx(0.1)
    assert "NaNs" in p.stages[0].why


def test_runs_whose_solver_settings_differ_are_left_out(tmp_path):
    run = _restart_run(tmp_path, jorek_log_text([(0.2, 5, True)] * 20, flags=O0),
                       solver="use_mumps")
    p = plan(run, span=4.0, t_now=1.0)
    assert not p.stages and any("solver settings differ" in note for note in p.notes)


def test_the_planned_cap_sets_the_target(tmp_path):
    run = _restart_run(tmp_path, jorek_log_text([(0.2, 5, True)] * 20, flags=O0), max_iter=400)
    p = plan(run, span=4.0, t_now=1.0, settings=Settings(safety=0.5))
    assert p.n_target == 200 and p.max_iter == 400


# --- the preconditioner's mode families -----------------------------------------------

COUPLED = {"autodistribute_modes": False, "n_mode_families": 1, "modes_per_family(1)": 5,
           "mode_families_modes(1,1:5)": [1, 2, 3, 4, 5]}


def test_a_coupled_preconditioner_plan_leaves_out_jobs_with_the_default_families(tmp_path):
    # the folder's in_main is the default; the shotfile's options, which
    # preparing the folder will write, ask for one family of all five
    run = _restart_run(tmp_path, jorek_log_text([(0.2, 5, True)] * 20, flags=O0,
                                                families=[[1], [2, 3], [4, 5]]))
    p = plan(run, span=4.0, t_now=1.0, options=COUPLED)
    assert not p.stages
    assert any("pc_families '1|2,3|4,5' vs '1,2,3,4,5'" in note for note in p.notes)
    assert plan(run, span=4.0, t_now=1.0).stages          # the default plan keeps them


def test_a_default_plan_leaves_out_jobs_with_coupled_families(tmp_path):
    run = _restart_run(tmp_path, jorek_log_text([(0.2, 5, True)] * 20, flags=O0,
                                                families=[[1, 2, 3, 4, 5]]))
    p = plan(run, span=4.0, t_now=1.0)
    assert not p.stages and any("pc_families" in note for note in p.notes)
    assert plan(run, span=4.0, t_now=1.0, options=COUPLED).stages
