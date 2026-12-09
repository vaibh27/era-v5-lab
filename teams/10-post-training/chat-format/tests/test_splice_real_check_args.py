"""splice_real_check.py (#1571) names no own-disk path: the code folders resolve from the script, the dictionary and encoder come from
--dict-dir/--encoder or $V5_DICT_DIR/$V5_ENCODER, and a run with neither exits non-zero naming the variable. Importing it runs nothing."""
import importlib.util
import os
import pathlib
import subprocess
import sys

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "splice_real_check.py"


def _env(**kw):
    env = {k: v for k, v in os.environ.items() if k not in ("V5_DICT_DIR", "V5_ENCODER")}
    env.update(kw)
    return env


def test_no_home_or_own_disk_path_in_the_script():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "~/" not in text and "e2e" not in text and "expanduser" not in text


def test_no_args_and_no_env_exits_non_zero_naming_v5_dict_dir():
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode != 0 and "V5_DICT_DIR" in r.stderr, (r.returncode, r.stderr)


def test_a_dictionary_without_an_encoder_names_v5_encoder(tmp_path):
    r = subprocess.run([sys.executable, str(SCRIPT), "--dict-dir", str(tmp_path)], capture_output=True, text=True, env=_env(), timeout=60)
    assert r.returncode != 0 and "V5_ENCODER" in r.stderr, (r.returncode, r.stderr)
    r = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True, timeout=60,
                       env=_env(V5_DICT_DIR=str(tmp_path), V5_ENCODER=str(tmp_path / "missing_enc")))
    assert r.returncode != 0 and "not a file" in r.stderr, (r.returncode, r.stderr)


def test_import_runs_nothing_and_the_code_folders_are_in_this_repo():
    spec = importlib.util.spec_from_file_location("splice_real_check_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.HERE == SCRIPT.parent and (mod.HERE / "splice_encode.py").is_file()
    assert (mod.PIPELINE / "tokenize_stage.py").is_file()
    assert len(mod.CHATS) == 3
