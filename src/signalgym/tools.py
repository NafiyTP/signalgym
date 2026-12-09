"""Python tool sandbox for the tool-use condition.

`run_python(code)` executes a code block written by the model in a fresh,
sandboxed process and returns what it printed (stdout and stderr merged),
truncated to about 1 kB. Design and threat model: docs/tool_use.md.

Process model (fast path): a pool of long-lived "zygote" processes, started with
`python -I` and a self-contained script (they never import signalgym, so problem
generators are not reachable from the model's code). Each zygote imports numpy
and scipy once, then for every request forks a child that runs the code and
exits. A call costs a fork (milliseconds) instead of an interpreter start plus
a scipy import (0.5 s on a fast disk, 10 s on a WSL /mnt/c checkout).
If the pool cannot be used, `run_python` falls back to one cold subprocess per call.

Layers of protection in the child, from the inside out:

* an import allowlist (numpy, scipy and a few pure-computation stdlib modules)
  applied to imports written in the model's code;
* a Python audit hook (PEP 578, cannot be removed once installed) that blocks
  file writes, file reads outside the Python installation, directory listing,
  sockets, process creation, ctypes and a few other escape hatches;
* OS limits: CPU time, address space, no file writes (RLIMIT_FSIZE = 0), its
  own session (the whole process group is killed on timeout), an empty
  temporary working directory and a minimal environment (no tokens, no PYTHONPATH);
* a wall-clock timeout enforced by the parent of the child.

This guards against an RL policy stumbling on or optimising toward escape
hatches, not against a determined human attacker: run training jobs where the
worst case (a process with the job's rights) is acceptable.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from typing import Optional

DEFAULT_TIMEOUT = 5.0  # seconds of wall-clock time for the model's code
MAX_OUTPUT_BYTES = 1024
MEMORY_LIMIT = 2 * 1024**3  # bytes of address space per child
KILL_GRACE = 2.0  # extra seconds before the parent SIGKILLs a child that ignores the in-process alarm
# interpreter start + numpy/scipy import, for zygote start-up and the cold fallback
STARTUP_GRACE = float(os.environ.get("SIGNALGYM_TOOL_STARTUP_GRACE", "60"))

# Top-level modules the model may import. numpy/scipy are imported anyway.
ALLOWED_IMPORTS = frozenset({
    "numpy", "scipy", "math", "cmath", "fractions", "decimal", "statistics",
    "itertools", "functools", "collections", "operator", "random", "re",
    "string", "heapq", "bisect", "copy", "dataclasses", "typing", "numbers",
})

TRUNCATION_NOTE = "\n... [output truncated]"
TIMEOUT_MESSAGE = "TimeoutError: time limit exceeded"
TIMEOUT_EXIT_CODE = 124

# Self-contained source run by `python -I`. Defines the child-side sandbox (`_child`) and
# two entry points: a zygote loop (one JSON request per line on stdin) and a one-shot mode.
_SANDBOX_SRC = r'''
import ast, builtins, io, json, os, select, signal, sys, tempfile, time, traceback
import math, cmath, fractions, statistics, itertools, functools, collections
import numpy
import numpy as np
import scipy
import scipy.signal, scipy.linalg, scipy.fft
for _m in ("scipy.optimize", "scipy.special", "scipy.stats", "scipy.integrate", "scipy.interpolate"):
    if __WARM_ALL__:
        __import__(_m)

_ALLOWED = frozenset(__ALLOWED__)
_SRC_NAME = "<python>"
_PREFIXES = tuple(sorted({os.path.realpath(p) + os.sep for p in (
    sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix,
    os.path.dirname(os.path.dirname(np.__file__)), os.path.dirname(os.path.dirname(scipy.__file__)))}))
_BLOCKED = ("socket.", "subprocess.", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.system",
            "os.kill", "os.killpg", "os.remove", "os.unlink", "os.rename", "os.rmdir", "os.mkdir",
            "os.chmod", "os.chown", "os.truncate", "os.symlink", "os.link", "os.putenv", "os.unsetenv",
            "os.chdir", "os.chroot", "os.listdir", "os.scandir", "os.walk", "glob.", "shutil.", "ctypes.",
            "pty.", "fcntl.", "webbrowser.", "urllib.", "http.", "ftplib.", "smtplib.", "imaplib.",
            "poplib.", "nntplib.", "telnetlib.", "sqlite3.", "winreg.", "msvcrt.", "resource.setrlimit",
            "sys.addaudithook", "sys.setprofile", "sys.settrace", "marshal.", "pickle.find_class")
_orig_import = builtins.__import__


def _guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if sys._getframe(1).f_code.co_filename == _SRC_NAME:
        if level != 0 or name.split(".")[0] not in _ALLOWED:
            raise ImportError(f"import of '{name}' is not allowed in this sandbox "
                              f"(allowed: numpy, scipy, math and a few stdlib modules)")
    return _orig_import(name, globals, locals, fromlist, level)


def _audit(event, args):
    if event == "open":
        path, mode, flags = args
        writing = (isinstance(mode, str) and any(c in mode for c in "wax+")) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
        if writing:
            raise PermissionError("writing files is not allowed in this sandbox")
        if isinstance(path, (str, bytes)) and not os.path.realpath(os.fsdecode(path)).startswith(_PREFIXES):
            raise PermissionError("reading files is not allowed in this sandbox")
        return
    if event.startswith(_BLOCKED):
        raise PermissionError(f"operation '{event}' is not allowed in this sandbox")


def _on_alarm(signum, frame):
    raise TimeoutError("time limit exceeded")


_STATUS = {"rc": 0}  # child exit code: 0 ok, 1 exception, 124 timeout


def _exec_user(src):
    try:
        tree = ast.parse(src, filename=_SRC_NAME)
    except SyntaxError:
        traceback.print_exc(limit=0)
        _STATUS["rc"] = 1
        return
    last = None  # notebook-style: echo the value of a final bare expression
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        last = ast.Expression(tree.body.pop().value)
    g = {"__name__": "__main__", "__builtins__": builtins, "np": np, "numpy": numpy, "scipy": scipy,
         "math": math, "cmath": cmath}
    try:
        exec(compile(tree, _SRC_NAME, "exec"), g)
        if last is not None:
            val = eval(compile(last, _SRC_NAME, "eval"), g)
            if val is not None:
                print(repr(val))
    except BaseException as e:  # report everything, including SystemExit and KeyboardInterrupt
        if isinstance(e, SystemExit) and e.code in (None, 0):
            return
        _STATUS["rc"] = 124 if isinstance(e, TimeoutError) and str(e) == "time limit exceeded" else 1
        tb = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == _SRC_NAME]
        lines = ["Traceback (most recent call last):\n"] if tb else []
        lines += traceback.format_list(tb) + traceback.format_exception_only(type(e), e)
        sys.stdout.flush()
        sys.stderr.write("".join(lines))


def _child(src, timeout, memory, out_fd):
    """Runs in a fresh process (forked child or one-shot interpreter). Never returns."""
    try:
        import resource
        cpu = int(timeout) + 2
        for res, val in ((resource.RLIMIT_CPU, (cpu, cpu + 1)), (resource.RLIMIT_AS, (memory, memory)),
                         (resource.RLIMIT_FSIZE, (0, 0)), (resource.RLIMIT_CORE, (0, 0))):
            try:
                resource.setrlimit(res, val)
            except (ValueError, OSError):
                pass
        devnull = os.open(os.devnull, os.O_RDONLY)
        os.dup2(devnull, 0)
        os.dup2(out_fd, 1)
        os.dup2(out_fd, 2)
        sys.stdin = io.TextIOWrapper(io.FileIO(0, "r", closefd=False))
        sys.stdout = io.TextIOWrapper(io.FileIO(1, "w", closefd=False), encoding="utf-8",
                                      errors="replace", line_buffering=False)
        sys.stderr = io.TextIOWrapper(io.FileIO(2, "w", closefd=False), encoding="utf-8",
                                      errors="replace", line_buffering=False)
        np.set_printoptions(precision=6, suppress=True, threshold=200)
        builtins.__import__ = _guarded_import
        sys.addaudithook(_audit)
        signal.signal(signal.SIGALRM, _on_alarm)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        _exec_user(src)
        signal.setitimer(signal.ITIMER_REAL, 0)
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(_STATUS["rc"])


def _serve_one(req):
    """Zygote side: fork a child for one request, collect its output with a cap and a deadline."""
    timeout, cap, memory = float(req["timeout"]), int(req["max_output"]), int(req["memory"])
    r, w = os.pipe()
    with tempfile.TemporaryDirectory(prefix="sg-tool-") as cwd:
        pid = os.fork()
        if pid == 0:
            try:
                os.setsid()
                os.close(r)
                for fd in _PROTO_FDS:
                    os.close(fd)
                os.chdir(cwd)
                _child(req["code"], timeout, memory, w)
            finally:
                os._exit(1)
        os.close(w)
        buf, total, killed = bytearray(), 0, False
        deadline = time.monotonic() + timeout + __KILL_GRACE__
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                killed = True
                try:
                    os.killpg(pid, signal.SIGKILL)
                except OSError:
                    pass
                break
            ready, _, _ = select.select([r], [], [], left)
            if not ready:
                continue
            chunk = os.read(r, 65536)
            if not chunk:
                break
            total += len(chunk)
            if len(buf) <= cap:
                buf.extend(chunk[: cap + 1 - len(buf)])
        os.close(r)
        _, status = os.waitpid(pid, 0)
        try:  # the child may have left grandchildren in its session
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass
    rc = os.waitstatus_to_exitcode(status) if hasattr(os, "waitstatus_to_exitcode") else status
    return {"out": bytes(buf).decode("utf-8", errors="replace"), "total": total, "killed": killed, "rc": rc}


if __MODE__ == "zygote":
    _proto_in = os.dup(0)
    _proto_out = os.dup(1)
    _PROTO_FDS = (_proto_in, _proto_out, 0, 1)
    _in = os.fdopen(_proto_in, "r", encoding="utf-8")
    _out = os.fdopen(_proto_out, "w", encoding="utf-8")
    _out.write(json.dumps({"ready": True}) + "\n")
    _out.flush()
    for line in _in:
        try:
            resp = _serve_one(json.loads(line))
        except Exception as e:  # never let the zygote die on one bad request
            resp = {"out": "", "total": 0, "killed": False, "rc": -1, "zygote_error": repr(e)}
        _out.write(json.dumps(resp) + "\n")
        _out.flush()
else:  # one-shot: code on stdin, output on stdout
    _code = sys.stdin.read()
    _child(_code, __TIMEOUT__, __MEMORY__, os.dup(1))
'''


@dataclass
class ToolResult:
    output: str  # what the model sees inside <output>...</output> (already truncated)
    timed_out: bool = False
    error: bool = False  # the code raised or was killed; the message is in `output`
    truncated: bool = False
    returncode: Optional[int] = None


def _source(mode: str, timeout: float = DEFAULT_TIMEOUT, memory: int = MEMORY_LIMIT, warm_all: bool = False) -> str:
    return (_SANDBOX_SRC.replace("__ALLOWED__", repr(sorted(ALLOWED_IMPORTS)))
            .replace("__MODE__", repr(mode)).replace("__TIMEOUT__", repr(float(timeout)))
            .replace("__MEMORY__", repr(int(memory))).replace("__KILL_GRACE__", repr(KILL_GRACE))
            .replace("__WARM_ALL__", repr(bool(warm_all))))


def _child_env() -> dict[str, str]:
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "SYSTEMROOT") if k in os.environ}
    env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="0", PYTHONIOENCODING="utf-8")
    return env


def _make_result(out: str, total: int, killed: bool, rc: Optional[int], max_output: int) -> ToolResult:
    raw = out.encode("utf-8", errors="replace")
    truncated = total > max_output
    text = raw[:max_output].decode("utf-8", errors="ignore")
    if truncated:
        text += TRUNCATION_NOTE
    if (killed or rc == TIMEOUT_EXIT_CODE) and TIMEOUT_MESSAGE not in text:
        text = (text + "\n" if text else "") + TIMEOUT_MESSAGE
    elif rc not in (0, None) and not text.strip():
        text = f"Process terminated ({'signal ' + str(-rc) if rc < 0 else 'exit code ' + str(rc)})"
    timed_out = killed or rc == TIMEOUT_EXIT_CODE
    error = timed_out or rc not in (0, None) or "Traceback (most recent call last)" in text or _looks_like_error(text)
    return ToolResult(output=text.rstrip("\n"), timed_out=timed_out, error=error, truncated=truncated, returncode=rc)


def _looks_like_error(text: str) -> bool:
    last = text.strip().splitlines()[-1] if text.strip() else ""
    head = last.split(":", 1)[0]
    return head.endswith(("Error", "Exception", "Exit")) and " " not in head


def _usable_cpus() -> int:
    """CPUs this process may run on (the Slurm allocation, not the whole node)."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


class _Zygote:
    def __init__(self, python: str, warm_all: bool):
        self.proc = subprocess.Popen(
            [python, "-I", "-c", _source("zygote", warm_all=warm_all)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            env=_child_env(), cwd=tempfile.gettempdir(), text=True, bufsize=1, start_new_session=True,
        )
        line = self._readline(STARTUP_GRACE)
        if not line or not json.loads(line).get("ready"):
            self.close()
            raise RuntimeError("sandbox zygote failed to start")

    def _readline(self, timeout: float) -> Optional[str]:
        box: list[str] = []
        th = threading.Thread(target=lambda: box.append(self.proc.stdout.readline()), daemon=True)  # type: ignore[union-attr]
        th.start()
        th.join(timeout)
        return box[0] if box else None

    def request(self, code: str, timeout: float, max_output: int, memory: int) -> dict:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps({"code": code, "timeout": timeout, "max_output": max_output,
                                          "memory": memory}) + "\n")
        self.proc.stdin.flush()
        line = self._readline(timeout + KILL_GRACE + 10.0)
        if not line:
            raise RuntimeError("sandbox zygote did not answer")
        resp = json.loads(line)
        if "zygote_error" in resp:
            raise RuntimeError(resp["zygote_error"])
        return resp

    def alive(self) -> bool:
        return self.proc.poll() is None

    def close(self) -> None:
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except (OSError, ProcessLookupError):
            pass
        self.proc.wait()


class SandboxPool:
    """Pool of zygotes; thread-safe. `run` blocks until a zygote is free."""

    def __init__(self, workers: Optional[int] = None, python: Optional[str] = None, warm_all: bool = True):
        self.workers = workers or int(os.environ.get("SIGNALGYM_TOOL_WORKERS", min(8, _usable_cpus())))
        self.python = python or sys.executable
        self.warm_all = warm_all
        self._free: "queue.Queue[Optional[_Zygote]]" = queue.Queue()
        self._all: list[_Zygote] = []
        self._lock = threading.Lock()
        self.broken = False  # set when a zygote fails to start: callers then use the cold path
        for _ in range(self.workers):
            self._free.put(None)  # started lazily

    def run(self, code: str, timeout: float = DEFAULT_TIMEOUT, max_output: int = MAX_OUTPUT_BYTES,
            memory: int = MEMORY_LIMIT) -> ToolResult:
        z = self._free.get()
        try:
            if z is None or not z.alive():
                try:
                    z = _Zygote(self.python, self.warm_all)
                except RuntimeError:
                    z = None
                    if not self.broken:
                        print("warning: sandbox zygote failed to start; falling back to one interpreter per call",
                              file=sys.stderr, flush=True)
                    self.broken = True
                    raise
                with self._lock:
                    self._all.append(z)
            try:
                resp = z.request(code, timeout, max_output, memory)
            except Exception:
                z.close()
                z = None
                raise
            return _make_result(resp["out"], resp["total"], resp["killed"], resp["rc"], max_output)
        finally:
            self._free.put(z)

    def close(self) -> None:
        with self._lock:
            for z in self._all:
                z.close()
            self._all.clear()


_POOL: Optional[SandboxPool] = None
_POOL_LOCK = threading.Lock()


def default_pool() -> SandboxPool:
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = SandboxPool()
            atexit.register(_POOL.close)
        return _POOL


def run_python_cold(code: str, timeout: float = DEFAULT_TIMEOUT, max_output: int = MAX_OUTPUT_BYTES,
                    memory: int = MEMORY_LIMIT, python: Optional[str] = None) -> ToolResult:
    """One fresh interpreter per call (slow: imports numpy/scipy every time). Fallback path."""
    with tempfile.TemporaryDirectory(prefix="sg-tool-") as cwd:
        proc = subprocess.Popen(
            [python or sys.executable, "-I", "-c", _source("oneshot", timeout, memory)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd=cwd, env=_child_env(), start_new_session=True,
        )
        buf, total = bytearray(), [0]

        def reader() -> None:
            assert proc.stdout is not None
            while chunk := proc.stdout.read1(65536):
                total[0] += len(chunk)
                if len(buf) <= max_output:
                    buf.extend(chunk[: max_output + 1 - len(buf)])

        th = threading.Thread(target=reader, daemon=True)
        th.start()
        try:
            assert proc.stdin is not None
            proc.stdin.write(code.encode("utf-8", errors="replace"))
            proc.stdin.close()
        except BrokenPipeError:
            pass
        killed = False
        try:
            proc.wait(timeout=timeout + KILL_GRACE + STARTUP_GRACE)
        except subprocess.TimeoutExpired:
            killed = True
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.wait()
        th.join(timeout=2)
    return _make_result(bytes(buf).decode("utf-8", errors="replace"), total[0], killed, proc.returncode, max_output)


def run_python(code: str, timeout: float = DEFAULT_TIMEOUT, max_output: int = MAX_OUTPUT_BYTES,
               memory: int = MEMORY_LIMIT, pool: Optional[SandboxPool] = None) -> ToolResult:
    """Run `code` in the sandbox and return its (truncated) output.

    Each call is a fresh process: no state is kept between calls. `np`, `numpy`,
    `scipy`, `math` and `cmath` are predefined. A final bare expression is echoed,
    as in a notebook. Uses the zygote pool on POSIX, else one cold subprocess.
    """
    if os.name != "posix" or os.environ.get("SIGNALGYM_TOOL_COLD") == "1":
        return run_python_cold(code, timeout, max_output, memory)
    pool = pool or default_pool()
    if pool.broken:
        return run_python_cold(code, timeout, max_output, memory)
    try:
        return pool.run(code, timeout, max_output, memory)
    except RuntimeError:
        return run_python_cold(code, timeout, max_output, memory)
