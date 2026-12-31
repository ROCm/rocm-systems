# Copyright (c) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Callable worker lifetimes and subprocess execution."""

import atexit
import codecs
import os
from pathlib import Path
import pickle
import select
import socket
import struct
import subprocess
import sys
import threading
import time

from ._launch import (
    Config,
    environment,
    launcher,
    launch_options,
    positive_timeout,
)
from ._protocol import PROTOCOL_VERSION, dumps, receive, receive_payload, send


class WorkerError(RuntimeError):
    """A failed worker, with its launch command, exit status and diagnostic tails."""

    def __init__(self, message, *, command=(), returncode=None, stdout="", stderr=""):
        self.command = tuple(command)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        detail = f"\nWorker stderr (tail):\n{stderr}" if stderr else ""
        super().__init__(message + detail)


class RemoteError(RuntimeError):
    """A callable raised in the worker; includes its original traceback."""

    def __init__(self, kind, message, remote_traceback):
        self.kind = kind
        self.message = message
        self.remote_traceback = remote_traceback
        super().__init__(f"{kind}: {message}\n\nWorker traceback:\n{remote_traceback}")


class _Output:
    """Drain independently of the RPC channel, even when native code is verbose."""

    def __init__(self, pipe, target, limit):
        self.tail = b""
        self._lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._read, args=(pipe, target, limit), daemon=True
        )
        self._thread.start()

    def _read(self, pipe, target, limit):
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        try:
            with pipe:
                while chunk := pipe.read1(8192):
                    with self._lock:
                        self.tail = (self.tail + chunk)[-limit:]
                    if target is not None:
                        try:
                            target.write(decoder.decode(chunk))
                            target.flush()
                        except Exception:
                            # Output failures must not block the worker.
                            target = None
                if target is not None:
                    try:
                        target.write(decoder.decode(b"", final=True))
                        target.flush()
                    except Exception:
                        pass
        except OSError:
            pass

    def text(self):
        with self._lock:
            return self.tail.decode("utf-8", errors="replace")

    def join(self):
        self._thread.join(timeout=1)


class Session:
    """A persistent Python worker under Rocjitsu, with serialized callable execution.

    config is a named preset, JSON path or mapping. The native executable comes
    from the installation; worker Python defaults to the caller's interpreter.
    mode selects local, daemon, or attach.
    cpu_thread_budget forwards the corresponding native CLI option. env and cwd
    affect only the worker; config paths are resolved in the caller. Output is
    forwarded to the caller's Python streams unless capture_output=True.
    The last log_limit bytes per stream remain available as stdout and stderr.
    command and pid identify the native launch and worker. closed reports whether
    the session has been closed; returncode is None until worker exit is reported.
    """

    def __init__(
        self,
        config,
        *,
        python=None,
        env=None,
        cwd=None,
        mode="local",
        cpu_thread_budget=None,
        startup_timeout=30,
        capture_output=False,
        log_limit=65536,
    ):
        positive_timeout(startup_timeout, "startup_timeout")
        options = launch_options(mode, cpu_thread_budget)
        if (
            isinstance(log_limit, bool)
            or not isinstance(log_limit, int)
            or log_limit <= 0
        ):
            raise ValueError("log_limit must be a positive integer")
        self._owner = os.getpid()
        self._lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._worker_exited = threading.Event()
        self._exit_watch = None
        self._returncode = None
        self._owns_daemon = mode == "daemon"
        self._daemon_fd = None
        self._control = None
        self._process = None
        self._channel = None
        self._closed = False
        self._stdout = self._stderr = None
        self.command = ()
        self.pid = None
        executable = launcher()
        self._config = Config(config)
        child = control_child = None
        try:
            deadline = time.monotonic() + startup_timeout
            self._channel, child = socket.socketpair()
            self._control, control_child = socket.socketpair()
            self.command = tuple(
                [
                    executable,
                    "--config",
                    self._config.path,
                    *options,
                    "--",
                    os.fspath(python or sys.executable),
                    "-u",
                    "-m",
                    "rocjitsu._worker",
                    str(child.fileno()),
                ]
            )
            self._process = subprocess.Popen(
                [
                    sys.executable,
                    "-I",
                    "-S",
                    str(Path(__file__).with_name("_supervisor.py")),
                    str(control_child.fileno()),
                    str(child.fileno()),
                    *self.command,
                ],
                env=environment(env),
                cwd=cwd,
                pass_fds=(child.fileno(), control_child.fileno()),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            child.close()
            control_child.close()
            self._stdout = _Output(
                self._process.stdout, None if capture_output else sys.stdout, log_limit
            )
            self._stderr = _Output(
                self._process.stderr, None if capture_output else sys.stderr, log_limit
            )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Worker startup deadline expired")
            self._control.settimeout(remaining)
            # The supervisor reports the native launcher PID, retained across exec.
            self.pid = self._receive_status()
            self._control.settimeout(None)
            self._exit_watch = threading.Thread(target=self._watch_exit, daemon=True)
            self._exit_watch.start()
            ready = receive(self._channel, deadline)
            if ready != ("ready", PROTOCOL_VERSION, sys.version_info[:3]):
                raise self._error(
                    f"Worker protocol or Python version mismatch: caller expects "
                    f"{PROTOCOL_VERSION!r}, Python {sys.version_info[:3]!r}; "
                    f"worker sent {ready!r}"
                )
            # Share the invocation's local import directory, not the caller's
            # stdlib, site/.pth additions, or arbitrary trailing search paths.
            local_path = Path(sys.path[0] or os.curdir).absolute()
            paths = (
                [str(local_path)]
                if local_path.is_dir()
                and not any(
                    part in ("site-packages", "dist-packages")
                    for part in local_path.parts
                )
                else []
            )
            send(self._channel, dumps(paths), deadline)
            initialized = receive(self._channel, deadline)
            if (
                not isinstance(initialized, tuple)
                or len(initialized) != 3
                or initialized[:2] != ("initialized", self.pid)
            ):
                raise self._error("Worker initialization handshake failed")
            if self._owns_daemon:
                daemon_pid = initialized[2]
                if not isinstance(daemon_pid, int) or daemon_pid <= 0:
                    raise self._error("Worker did not report its daemon")
                # Pin the launcher's child before any user code can reap it.
                # Only observe exit. The supervisor still owns group cleanup.
                try:
                    self._daemon_fd = os.pidfd_open(daemon_pid)
                except (AttributeError, OSError):
                    # Without pidfd support, allow the full remaining grace period.
                    pass
        except BaseException as error:
            if child is not None:
                child.close()
            if control_child is not None:
                control_child.close()
            self._stop()
            if isinstance(error, TimeoutError):
                raise self._error("Rocjitsu worker startup timed out") from error
            if isinstance(error, (EOFError, OSError)) and self._process is not None:
                raise self._error("Rocjitsu worker failed to start") from error
            raise
        atexit.register(self.close)

    def _receive_status(self):
        payload = bytearray()
        while len(payload) < 4:
            chunk = self._control.recv(4 - len(payload))
            if not chunk:
                raise EOFError("Worker supervisor disconnected")
            payload.extend(chunk)
        return struct.unpack("!i", payload)[0]

    def _watch_exit(self):
        # Only the supervisor owns/reaps the worker. Helpers cannot retain the
        # control socket, so worker death wakes RPC even if they inherit its FD.
        try:
            self._returncode = self._receive_status()
        except (EOFError, OSError):
            pass
        finally:
            self._worker_exited.set()
            try:
                self._channel.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    @property
    def closed(self):
        return self._closed

    @property
    def returncode(self):
        return self._returncode

    @property
    def stdout(self):
        self._check_owner()
        return self._stdout.text() if self._stdout else ""

    @property
    def stderr(self):
        self._check_owner()
        return self._stderr.text() if self._stderr else ""

    def _error(self, message):
        return WorkerError(
            f"{message} (status {self.returncode})",
            command=self.command,
            returncode=self.returncode,
            stdout=self.stdout,
            stderr=self.stderr,
        )

    def _check_owner(self):
        if os.getpid() != self._owner:
            raise RuntimeError(
                "A Session cannot be used by a forked child; create a new Session"
            )

    def run(self, function, /, *args, timeout=None, **kwargs):
        """Call function(*args, **kwargs), copying CPU values across the boundary.

        timeout covers request transfer and execution, after serialization and
        lock acquisition. A timeout closes the session. close() from another
        thread can cancel a running call, which then raises WorkerError.
        """
        self._check_owner()
        if not callable(function):
            raise TypeError("function must be callable")
        positive_timeout(timeout, "timeout", optional=True)
        if self._closed:
            raise RuntimeError("Session is closed")
        payload = dumps((function, args, kwargs))
        with self._lock:
            if self._closed:
                raise RuntimeError("Session is closed")
            deadline = None if timeout is None else time.monotonic() + timeout
            try:
                send(self._channel, payload, deadline)
                response_payload = receive_payload(self._channel, deadline)
            except TimeoutError:
                self._stop()
                raise TimeoutError(
                    "Rocjitsu call timed out; session was closed"
                ) from None
            except (EOFError, OSError) as error:
                # RPC EOF may arrive before the supervisor has reaped the worker
                # and forwarded its status. Preserve crash diagnostics before
                # requesting group cleanup through the control socket.
                self._worker_exited.wait(timeout=1)
                self._stop()
                raise self._error("Rocjitsu worker connection closed") from error
            except BaseException:
                self._stop()
                raise

            # The full frame is consumed. Caller-side decoding failures do not
            # break the connection or discard the worker's persistent state.
            response = pickle.loads(response_payload)
            if isinstance(response, tuple) and response:
                if response[0] == "error" and len(response) == 4:
                    raise RemoteError(*response[1:])
                if response[0] == "result" and len(response) == 2:
                    return response[1]
            self._stop()
            raise self._error("Invalid worker response")

    def _stop(self):
        with self._stop_lock:
            if self._closed:
                return
            self._closed = True
            if self._daemon_fd is not None:
                os.close(self._daemon_fd)
                self._daemon_fd = None
            if self._control is not None:
                # Ask the live group leader to reap its worker, report status,
                # and kill its own group. Keep the read half open for the status;
                # the caller never signals a reusable numeric PID or group ID.
                try:
                    self._control.shutdown(socket.SHUT_WR)
                except OSError:
                    pass
            if self._channel is not None:
                try:
                    self._channel.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                self._channel.close()
            if self._process is not None:
                try:
                    self._process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # An uninterruptible kernel wait cannot be cancelled from userspace.
                    threading.Thread(target=self._process.wait, daemon=True).start()
            if self._control is not None:
                if self._exit_watch is not None:
                    self._exit_watch.join(timeout=1)
                try:
                    self._control.shutdown(socket.SHUT_RD)
                except OSError:
                    pass
                self._control.close()
            for output in (self._stdout, self._stderr):
                if output is not None:
                    output.join()
            self._config.close()
            atexit.unregister(self.close)

    def _wait_for_daemon(self, deadline):
        # Worker exit triggers SIGTERM in its daemon. Keep the supervisor
        # alive until the daemon finishes draining or the idle deadline expires.
        with self._stop_lock:
            if self._closed:
                return
            remaining = max(0, deadline - time.monotonic())
            if self._daemon_fd is None:
                time.sleep(remaining)
                return
            poller = select.poll()
            poller.register(self._daemon_fd, select.POLLIN)
            poller.poll(remaining * 1000)

    def close(self):
        """Close the session, cancelling an active call and its subprocess group.

        An idle worker and its owned daemon share one second for shutdown.
        Repeated calls are harmless; a forked child never terminates its parent.
        """
        if os.getpid() != self._owner:
            return
        with self._close_lock:
            if not self._lock.acquire(blocking=False):
                self._stop()
                return
            try:
                if self._closed:
                    return
                deadline = time.monotonic() + 1
                try:
                    send(self._channel, dumps(None), deadline)
                    self._worker_exited.wait(max(0, deadline - time.monotonic()))
                    if self._owns_daemon and self.returncode == 0:
                        self._wait_for_daemon(deadline)
                except (OSError, EOFError):
                    pass
                finally:
                    self._stop()
            finally:
                self._lock.release()

    def __enter__(self):
        self._check_owner()
        if self._closed:
            raise RuntimeError("Session is closed")
        return self

    def __exit__(self, *exc):
        self.close()


def run(
    function,
    /,
    *args,
    config,
    python=None,
    env=None,
    cwd=None,
    mode="local",
    cpu_thread_budget=None,
    startup_timeout=30,
    capture_output=False,
    log_limit=65536,
    timeout=None,
    **kwargs,
):
    """Execute a callable in a fresh Session; launch keywords match Session."""
    with Session(
        config,
        python=python,
        env=env,
        cwd=cwd,
        mode=mode,
        cpu_thread_budget=cpu_thread_budget,
        startup_timeout=startup_timeout,
        capture_output=capture_output,
        log_limit=log_limit,
    ) as session:
        return session.run(function, *args, timeout=timeout, **kwargs)
