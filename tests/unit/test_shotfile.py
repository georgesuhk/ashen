"""Tests for shotfile loading and validation.

The central tension this module resolves: shotfiles must stay able to compute
values inline (George's explicit requirement), but a typo in an optional
field must still be caught rather than silently defaulting. See
shotfile.py's module docstring.
"""

from __future__ import annotations

import warnings

import pytest

from ashen.shotfile import ShotfileError, ShotParams, load_shotfile

MINIMAL = """
qa = 2.1
g = 2.3
eta = 1e-3
tstep_n = [0.03]
nstep_n = [3000]
nout = 100
exe = "jorek_model600_ntor1"
jobscript = "23h"
ffprime_method = "file"
T_method = "file"
T_file = "T.dat"
rho_method = "const"
bnd_method = "file"
rho_const = 1e18
bnd_file = "boundary.dat"
"""


def write_shotfile(tmp_path, body: str, name="shotfile.py"):
    path = tmp_path / name
    path.write_text(body, encoding="utf-8")
    return path


# --- happy path ----------------------------------------------------------------


def test_loads_minimal_shotfile(tmp_path):
    params = load_shotfile(write_shotfile(tmp_path, MINIMAL))

    assert params.qa == 2.1
    assert params.eta == 1e-3
    assert params.tstep_n == [0.03]


def test_defaults_apply_when_omitted(tmp_path):
    params = load_shotfile(write_shotfile(tmp_path, MINIMAL))

    assert params.extend_bnd is True
    assert params.extend_ratio == 1.2
    assert params.with_refluid is False
    assert params.castor_suffix == "DIIID"
    assert params.namelist_options == {}


def test_the_real_shotfile_loads(repo_root):
    """An actual shotfile from the campaign, unmodified:
    qa2.1_g2.2/eta1e-3_adv0.1/shotfile.py.

    Checks only what its path says and what run_jorek needs of it, not the
    rest of its contents, which are the user's to change. (This used to read
    qa2.1_g2.3/eta1e-3_RE and pin castor_params["machine"]; that shotfile
    names its machine another way, which is also valid.)
    """
    path = (
        repo_root
        / "Columbia" / "NL_kinks" / "qa2.1_g2.2" / "eta1e-3_adv0.1" / "shotfile.py"
    )
    if not path.exists():
        pytest.skip("real shotfile not present in this checkout")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # old shotfiles carry ignored fields
        params = load_shotfile(path)

    assert params.qa == 2.1
    assert params.g == 2.2
    assert params.eta > 0
    if "castor" in (params.ffprime_method, params.T_method, params.rho_method, params.bnd_method):
        # either spelling of where the CASTOR3D machine folder is
        assert {"machine", "machine_folder"} & params.castor_params.keys()
        assert params.castor_params["qa"] == params.qa
        assert params.castor_params["g"] == params.g


@pytest.fixture
def repo_root():
    from pathlib import Path

    return Path(__file__).resolve().parents[3]


# --- scratch variables must not be flagged --------------------------------------


def test_unrelated_scratch_variable_is_allowed(tmp_path):
    """n0 used only to compute rho_const -- the pattern the real shotfile uses."""
    body = MINIMAL + "\nn0 = 1e18\nrho_const = n0\n"

    params = load_shotfile(write_shotfile(tmp_path, body))

    assert params.rho_const == 1e18


def test_arbitrary_helper_names_are_allowed(tmp_path):
    body = MINIMAL + "\nsome_local_note = 'internal kink investigation'\n"

    load_shotfile(write_shotfile(tmp_path, body))  # must not raise


def test_imports_and_functions_are_ignored(tmp_path):
    body = "import os\nfrom pathlib import Path\n\ndef helper():\n    return 1\n\n" + MINIMAL

    load_shotfile(write_shotfile(tmp_path, body))  # must not raise


# --- the typo catcher ------------------------------------------------------------


def test_typo_of_an_optional_field_is_caught(tmp_path):
    body = MINIMAL + "\nfreebondary = False\n"

    with pytest.raises(ShotfileError, match="freebondary.*freeboundary"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_typo_of_a_required_field_is_caught_by_the_same_fuzzy_match(tmp_path):
    """The fuzzy matcher doesn't care whether the field is required or
    optional -- a close-spelling typo of a required field is caught the same
    way, with an even more precise message than a bare 'missing' would give."""
    body = MINIMAL.replace("eta = 1e-3", "etaa = 1e-3")

    with pytest.raises(ShotfileError, match="etaa.*eta"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_required_field_omitted_entirely_reports_missing(tmp_path):
    """No typo attempt at all (not just a near-miss) -- the fallback path."""
    body = MINIMAL.replace("eta = 1e-3\n", "")

    with pytest.raises(ShotfileError, match="missing required.*eta"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_unrelated_short_name_is_not_flagged_as_a_typo(tmp_path):
    """A name with no close match to any real field is scratch, not a typo."""
    body = MINIMAL + "\nn0 = 1e18\n"

    load_shotfile(write_shotfile(tmp_path, body))  # must not raise


# --- deprecated fields -----------------------------------------------------------


def test_deprecated_fields_warn_but_still_load(tmp_path):
    body = MINIMAL + '\nshot_folder = "/old/path"\ntemplate_folder = "/old/tmpl"\n'

    with pytest.warns(UserWarning, match="shot_folder"):
        params = load_shotfile(write_shotfile(tmp_path, body))

    assert params.qa == 2.1  # loaded despite the deprecated fields


def test_deprecated_fields_do_not_trigger_the_typo_checker(tmp_path):
    """shot_folder/template_folder/castor_master_folder are removed before
    the fuzzy-match pass runs, so they warn once, not warn-then-also-error."""
    body = MINIMAL + '\ncastor_master_folder = "/old"\n'

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_shotfile(write_shotfile(tmp_path, body))  # must not raise


# --- cross-field requirements ----------------------------------------------------


def test_castor_params_required_when_any_method_is_castor(tmp_path):
    body = MINIMAL.replace('bnd_method = "file"', 'bnd_method = "castor"')

    with pytest.raises(ShotfileError, match="castor_params"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_castor_params_not_required_when_no_method_is_castor(tmp_path):
    load_shotfile(write_shotfile(tmp_path, MINIMAL))  # all "file"/"const" -- fine


def test_castor_params_needs_machine_or_machine_folder(tmp_path):
    """Neither "machine" (subfolder name, resolved against site.toml's
    castor_root) nor the legacy absolute "machine_folder" is present --
    should fail loudly at load time, not with a KeyError deep inside
    runner.py's prepare_run."""
    body = MINIMAL.replace(
        'bnd_method = "file"', 'bnd_method = "castor"'
    ) + 'castor_params = {"scan_folder": "eta1e-6_rf", "qa": 2.1, "g": 2.3}\n'

    with pytest.raises(ShotfileError, match="machine"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_castor_params_machine_key_is_sufficient(tmp_path):
    body = MINIMAL.replace(
        'bnd_method = "file"', 'bnd_method = "castor"'
    ) + (
        'castor_params = {"machine": "DIIID_low_pres", '
        '"scan_folder": "eta1e-6_rf", "qa": 2.1, "g": 2.3}\n'
    )

    params = load_shotfile(write_shotfile(tmp_path, body))
    assert params.castor_params["machine"] == "DIIID_low_pres"


def test_rho_const_required_for_const_method(tmp_path):
    body = MINIMAL.replace("rho_const = 1e18\n", "")

    with pytest.raises(ShotfileError, match="rho_const"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_bnd_file_required_for_file_method(tmp_path):
    body = MINIMAL.replace('bnd_file = "boundary.dat"\n', "")

    with pytest.raises(ShotfileError, match="bnd_file"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_re_fields_required_when_with_refluid(tmp_path):
    body = MINIMAL + "\nwith_refluid = True\nexe = \"jorek_model600_RE\"\n"

    with pytest.raises(ShotfileError, match="re_initialize"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_re_fields_satisfied_when_with_refluid(tmp_path):
    body = MINIMAL + """
with_refluid = True
exe = "jorek_model600_RE"
re_initialize = 2
initial_re_current_fraction = 1
vpar_re_sign = 1
re_adv_fact = 0.01
Dre_num = 1e-12
Dre_par = 1e-6
"""

    params = load_shotfile(write_shotfile(tmp_path, body))

    assert params.re_initialize == 2


def test_with_refluid_without_re_in_exe_name_warns(tmp_path):
    """Soft check, ported as a warning (not an error) -- matches old behaviour."""
    body = MINIMAL + """
with_refluid = True
re_initialize = 2
initial_re_current_fraction = 1
vpar_re_sign = 1
re_adv_fact = 0.01
Dre_num = 1e-12
Dre_par = 1e-6
"""
    # exe stays "jorek_model600_ntor1" -- no "RE" in the name

    with pytest.warns(UserWarning, match="RE"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_with_refluid_and_refluid_in_exe_name_does_not_warn(tmp_path):
    """A fork's exe that spells it out ('..._m600_refluid_...') is an RE build."""
    body = MINIMAL + """
with_refluid = True
exe = "jorek_model600_jorek_nina_fork_m600_refluid_ntor11_nplane_22_withRho_noVpar"
re_initialize = 2
initial_re_current_fraction = 1
vpar_re_sign = -1
re_adv_fact = 1.0
Dre_num = 1e-2
Dre_par = 0
"""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        load_shotfile(write_shotfile(tmp_path, body))


# --- missing required fields ------------------------------------------------------


def test_missing_required_field_names_it(tmp_path):
    body = MINIMAL.replace("qa = 2.1\n", "")

    with pytest.raises(ShotfileError, match="qa"):
        load_shotfile(write_shotfile(tmp_path, body))


def test_multiple_missing_fields_all_named(tmp_path):
    body = MINIMAL.replace("qa = 2.1\n", "").replace("g = 2.3\n", "")

    with pytest.raises(ShotfileError) as excinfo:
        load_shotfile(write_shotfile(tmp_path, body))

    assert "qa" in str(excinfo.value)
    assert "g" in str(excinfo.value)


# --- ShotParams direct construction (bypassing the loader) -----------------------


def test_shotparams_validates_even_when_constructed_directly():
    """__post_init__ runs regardless of how the object is built."""
    with pytest.raises(ShotfileError, match="rho_const"):
        ShotParams(
            qa=2.1, g=2.3, eta=1e-3, tstep_n=[0.03], nstep_n=[3000], nout=100,
            exe="x", jobscript="y", ffprime_method="file", T_method="file", T_file="T.dat",
            rho_method="const", bnd_method="file", bnd_file="b.dat",
        )


# --- set_shotfile_values ----------------------------------------------------------

from ashen.shotfile import set_shotfile_values  # noqa: E402

_SHOT = '''qa = 3.3
n0 = 1e18
rho_const = n0
current_q0 = 1.0   # on axis
current_li = 1.2
castor_params = {}
castor_params["qa"] = qa
'''


def test_set_shotfile_values_replaces_literals_and_keeps_comments(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text(_SHOT)

    set_shotfile_values(path, {"current_q0": 1.15, "current_li": 0.9})

    lines = path.read_text().splitlines()
    assert "current_q0 = 1.15   # on axis" in lines
    assert "current_li = 0.9" in lines
    assert "rho_const = n0" in lines and 'castor_params["qa"] = qa' in lines


def test_set_shotfile_values_appends_a_new_name(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text(_SHOT)

    set_shotfile_values(path, {"current_qa": 3.3, "ffprime_method": "q_li"})

    text = path.read_text()
    assert text.endswith("\ncurrent_qa = 3.3\nffprime_method = 'q_li'\n")
    assert text.startswith(_SHOT)


def test_set_shotfile_values_refuses_a_computed_value(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text(_SHOT)

    with pytest.raises(ShotfileError, match="rho_const = n0 is computed"):
        set_shotfile_values(path, {"current_q0": 2.0, "rho_const": 1e19})

    assert path.read_text() == _SHOT          # nothing written, not even current_q0


def test_set_shotfile_values_refuses_a_name_assigned_twice(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text("eta = 1e-3\neta = 1e-4\n")

    with pytest.raises(ShotfileError, match="single one-line assignment"):
        set_shotfile_values(path, {"eta": 1e-5})


def test_set_shotfile_values_result_still_loads(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text(
        "qa = 2.1\ng = 2.3\neta = 1e-3\ntstep_n = [0.03]\nnstep_n = [10]\nnout = 1\n"
        "exe = 'jorek_model600'\njobscript = '2h'\nffprime_method = 'q_li'\n"
        "T_method = 'const'\nT_const = 100.0\nrho_method = 'const'\nrho_const = 1e18\n"
        "bnd_method = 'file'\nbnd_file = 'b.dat'\n"
        "current_q0 = 1.0\ncurrent_li = 1.2\ncurrent_qa = 3.0\n"
    )

    set_shotfile_values(path, {"current_q0": 1.25})

    assert load_shotfile(path).current_q0 == 1.25


def test_the_old_name_of_current_qa_is_refused_with_the_new_one(tmp_path):
    path = tmp_path / "shotfile.py"
    path.write_text(
        "qa = 2.1\ng = 2.3\neta = 1e-3\ntstep_n = [0.03]\nnstep_n = [10]\nnout = 1\n"
        "exe = 'jorek_model600'\njobscript = '2h'\nffprime_method = 'q_li'\n"
        "T_method = 'const'\nT_const = 100.0\nrho_method = 'const'\nrho_const = 1e18\n"
        "bnd_method = 'file'\nbnd_file = 'b.dat'\n"
        "current_q0 = 1.0\ncurrent_li = 1.2\ncurrent_q_edge = 3.0\n"
    )
    with pytest.raises(ShotfileError, match="current_q_edge is now current_qa"):
        load_shotfile(path)


def test_a_shotfile_rewritten_at_once_at_the_same_length_is_read_afresh(tmp_path):
    """Imported as a module, the second read came from __pycache__: same
    size, same second, so the old bytecode counted as current."""
    import os
    from pathlib import Path

    path = tmp_path / "shotfile.py"
    text = (Path(__file__).parent / "test_viewer.py").read_text()
    body = text[text.index('SHOTFILE = """') + len('SHOTFILE = """'):]
    body = body[:body.index('"""')]
    path.write_text(body)
    stamp = path.stat()
    assert load_shotfile(path).nstep_n == [10]

    path.write_text(body.replace("nstep_n = [10]", "nstep_n = [77]"))
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))        # the same instant
    assert load_shotfile(path).nstep_n == [77]
    assert not (tmp_path / "__pycache__").exists()
