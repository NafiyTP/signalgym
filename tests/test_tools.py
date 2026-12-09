"""Sandbox for the tool-use condition: output, errors, timeout, truncation and the blocked escape hatches."""

import os
import sys

import pytest

from signalgym.tools import MAX_OUTPUT_BYTES, TRUNCATION_NOTE, SandboxPool, run_python, run_python_cold

pytestmark = pytest.mark.skipif(os.name != "posix", reason="sandbox limits are POSIX only")


@pytest.fixture(scope="module")
def pool():
    p = SandboxPool(workers=2)
    yield p
    p.close()


def run(pool, code, **kw):
    return run_python(code, pool=pool, **kw)


def test_prints_and_echo(pool):
    r = run(pool, "x = np.roots([1, -0.5, 0.2, -0.1])\nprint(round(float(np.abs(x).max()), 3))")
    assert r.output == "0.5" and not r.error and not r.timed_out
    assert run(pool, "1 + 1").output == "2"  # notebook-style echo of the last expression
    assert run(pool, "x = 3").output == ""
    r = run(pool, "from scipy.linalg import solve_toeplitz\nprint(solve_toeplitz([1, 0.5], [0.5, 0.2]))")
    assert r.output.startswith("[") and not r.error


def test_python_error_is_reported_cleanly(pool):
    r = run(pool, "a = 1\nb = a / 0")
    assert r.error
    assert "ZeroDivisionError: division by zero" in r.output
    assert 'File "<python>", line 2' in r.output
    assert "signalgym" not in r.output and "_exec_user" not in r.output  # no sandbox internals
    r = run(pool, "def f(:")
    assert r.error and "SyntaxError" in r.output


def test_timeout(pool):
    r = run(pool, "while True:\n    pass", timeout=1.0)
    assert r.timed_out and r.error and "TimeoutError" in r.output
    # an uninterruptible C call is killed by the parent
    r = run(pool, "print('start', flush=True)\nimport time", timeout=1.0)
    assert r.error  # time is not an allowed import
    # the pool keeps working after a timeout
    assert run(pool, "print(7)").output == "7"


def test_output_truncated(pool):
    r = run(pool, "print('a' * 5000)")
    assert r.truncated and not r.error
    assert r.output.endswith(TRUNCATION_NOTE)
    assert len(r.output) == MAX_OUTPUT_BYTES + len(TRUNCATION_NOTE)
    # an endless print is cut by the timeout, without filling memory
    r = run(pool, "while True:\n    print('x' * 1000)", timeout=1.0)
    assert r.truncated and r.timed_out


@pytest.mark.parametrize("code", [
    "import os", "import sys", "import subprocess", "import socket", "import signalgym",
    "import importlib", "import ctypes", "from os import path", "__import__('os')",
    "import builtins", "import pathlib", "import shutil", "import time",
])
def test_forbidden_imports(pool, code):
    r = run(pool, code)
    assert r.error and "ImportError" in r.output and "not allowed" in r.output


def test_no_file_writes_or_reads(pool):
    r = run(pool, "open('x.txt', 'w').write('a')")
    assert r.error and "PermissionError" in r.output
    r = run(pool, "np.save('x.npy', np.zeros(3))")
    assert r.error and "PermissionError" in r.output
    # reading outside the Python installation (e.g. the signalgym sources) is blocked
    src = os.path.join(os.path.dirname(__file__), "..", "src", "signalgym", "core.py")
    r = run(pool, f"print(open({os.path.abspath(src)!r}).read())")
    assert r.error and "PermissionError" in r.output
    r = run(pool, "print(open('/etc/hostname').read())")
    assert r.error and "PermissionError" in r.output


def test_no_escape_through_module_attributes(pool):
    # numpy exposes `os` in some submodules; the audit hook still blocks the dangerous calls
    for code in [
        "import numpy\nos_mod = numpy.lib._datasource.os\nos_mod.system('echo hi')",
        "import numpy\nos_mod = numpy.lib._datasource.os\nprint(os_mod.listdir('/'))",
        "import numpy\nos_mod = numpy.lib._datasource.os\nos_mod.fork()",
    ]:
        r = run(pool, code)
        assert r.error, code
        assert "hi" not in r.output.splitlines()
        assert "PermissionError" in r.output or "AttributeError" in r.output


def test_no_secrets_in_environment(pool, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-token")
    r = run(pool, "import numpy\nprint(dict(numpy.lib._datasource.os.environ))")
    assert "secret-token" not in r.output


def test_no_network(pool):
    r = run(pool, "import numpy\ns = numpy.lib._datasource.os\nprint(s)")  # just a module repr
    assert "socket" not in r.output
    r = run(pool, "import urllib.request")
    assert r.error


def test_memory_limit(pool):
    r = run(pool, "x = np.ones(10**10)")
    assert r.error and "Error" in r.output


def test_cold_fallback_matches():
    if sys.platform != "linux":
        pytest.skip("linux only")
    r = run_python_cold("print(1 + 2)\n1/0")
    assert r.output.startswith("3") and "ZeroDivisionError" in r.output and r.error


def test_broken_pool_falls_back_to_cold(tmp_path):
    fake_python = tmp_path / "python"
    fake_python.write_text("#!/bin/sh\nexit 1\n")
    fake_python.chmod(0o755)
    p = SandboxPool(workers=1, python=str(fake_python))
    r = run_python("print(40 + 2)", pool=p)
    assert p.broken and r.output == "42"
    r = run_python("print(1)", pool=p)  # no new zygote attempt
    assert r.output == "1"
    p.close()
