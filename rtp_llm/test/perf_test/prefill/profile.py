"""Isolated profiling of cases reconstructed from a persisted prefill plan."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple, Union

import requests

from rtp_llm.test.perf_test.config_schema import DEFAULT_PREFILL_TRANSPORT
from rtp_llm.test.perf_test.errors import (
    EngineLifecycleError,
    PlanningError,
    error_message,
)
from rtp_llm.test.perf_test.plan import ExecutionPlan, thaw
from rtp_llm.test.perf_test.prefill.planner import require_concurrent_prefill_plan
from rtp_llm.test.perf_test.profiling import new_profile_manifest, trace_artifact
from rtp_llm.test.perf_test.run_directory import RunDirectoryLock
from rtp_llm.test.perf_test.storage import atomic_write_json

_LOG = logging.getLogger(__name__)
_REAL_REQUESTS_POST = requests.post
_LARGE_TRACE_PARSE_THRESHOLD_BYTES = 16 * 1024 * 1024


def _no_proxy_post(url: str, **kwargs: Any) -> Any:
    with requests.Session() as session:
        session.trust_env = False
        return session.post(url, **kwargs)


def _file_ends_with_json_object(path: Path) -> bool:
    try:
        size = path.stat().st_size
        if size == 0:
            return False
        with path.open("rb") as stream:
            stream.seek(max(0, size - 64))
            tail = stream.read(64).rstrip()
        return tail.endswith(b"}")
    except OSError:
        return False


def _file_looks_like_nonempty_trace(path: Path) -> bool:
    """Validate large Chrome trace files (>16 MiB) in O(1) memory."""
    try:
        size = path.stat().st_size
        if size < 2:
            return False
        with path.open("rb") as stream:
            head = stream.read(64).lstrip()
            if not head.startswith(b"{"):
                return False
            stream.seek(max(0, size - 64))
            tail = stream.read(64).rstrip()
            if not tail.endswith(b"}"):
                return False
            stream.seek(0)
            needle = b'"traceEvents"'
            carry = b""
            while True:
                chunk = stream.read(1024 * 1024)
                if not chunk:
                    return False
                window = carry + chunk
                search_from = 0
                while True:
                    idx = window.find(needle, search_from)
                    if idx == -1:
                        break
                    if len(window) - (idx + len(needle)) < 64:
                        window += stream.read(4096)
                    after = window[idx + len(needle) :].lstrip()
                    if after.startswith(b":"):
                        after = after[1:].lstrip()
                        if after.startswith(b"["):
                            after = after[1:].lstrip()
                            while not after:
                                more = stream.read(4096)
                                if not more:
                                    return False
                                after = more.lstrip()
                            return not after.startswith(b"]")
                    search_from = idx + len(needle)
                carry = window[-(len(needle) - 1) :]
    except OSError:
        return False


_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")


class PrefillProfiler:
    def __init__(self, runner_factory: Callable[[Path], Any]):
        self._runner_factory = runner_factory

    @staticmethod
    def _load_plan(root: Path) -> ExecutionPlan:
        try:
            value = json.loads(
                (root / "execution_plan.json").read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            raise PlanningError(
                "profile requires a valid persisted execution plan"
            ) from error
        plan = ExecutionPlan.from_dict(value)
        if plan.mode != "prefill" or plan.backend != "local":
            raise PlanningError("profile requires a local prefill run")
        require_concurrent_prefill_plan(plan)
        if thaw(plan.resolved_config)["model"]["topology"]["dp"] != 1:
            raise PlanningError(
                "prefill profiling requires model.topology.dp=1; "
                "profile requests are not bound to the armed DP replica"
            )
        return plan

    def run(
        self,
        root: Union[str, Path],
        case_ids: Sequence[str],
        *,
        session_id: str,
    ) -> Dict[str, Any]:
        root = Path(root)
        if not _SESSION_ID.fullmatch(session_id):
            raise PlanningError(f"invalid profile session_id: {session_id!r}")
        if not case_ids or len(set(case_ids)) != len(case_ids):
            raise PlanningError("profile case IDs must be non-empty and unique")
        plan = self._load_plan(root)
        by_id = {case.case_id: case for case in plan.cases}
        for case_id in case_ids:
            if case_id not in by_id:
                raise PlanningError(f"unknown profile case: {case_id}")

        with RunDirectoryLock(root, action="profile"):
            profile_dir = root / "profiles" / session_id
            try:
                profile_dir.mkdir(parents=False, exist_ok=False)
            except FileExistsError as error:
                raise PlanningError(
                    f"profile session already exists: {session_id}"
                ) from error
            cases_dir = profile_dir / "cases"
            cases_dir.mkdir()
            results = []
            settings = thaw(plan.resolved_config)["workload"].get("profiling", {})
            backend = settings.get("backend", "kineto")
            manifest = new_profile_manifest(
                "prefill",
                session_id,
                case_ids,
                backend=backend,
                capture_scope=capture_scope(backend),
            )
            trace_dir = root / "traces" / session_id
            atomic_write_json(profile_dir / "manifest.json", manifest)
            try:
                trace_dir.mkdir(parents=True, exist_ok=False)
                runner = self._runner_factory(trace_dir)
                for case_id, profile_case in zip(case_ids, manifest["cases"]):
                    case = thaw(by_id[case_id].identity)
                    case["case_id"] = case_id
                    try:
                        if getattr(runner, "session_reusable", True) is False:
                            raise RuntimeError(
                                "profile case was not executed: an incomplete capture "
                                "requires profiling engine shutdown"
                            )
                        result = runner.run_case(case)
                        if result.get("status") == "ok":
                            artifacts = result.get("trace_files") or []
                            if not artifacts:
                                raise RuntimeError(
                                    "profile produced no trace artifacts"
                                )
                            profile_case["artifacts"] = [
                                trace_artifact(
                                    root,
                                    session_id,
                                    case_id,
                                    trace_dir / artifact,
                                    backend=backend,
                                )
                                for artifact in artifacts
                            ]
                            result["trace_files"] = [
                                item["path"] for item in profile_case["artifacts"]
                            ]
                    except Exception as error:
                        result = {
                            "case_id": case_id,
                            "status": "request_failed",
                            "metrics": None,
                            "errors": [
                                {"code": "profile_failed", "message": str(error)}
                            ],
                        }
                    profile_case.update(
                        status=(
                            "completed" if result.get("status") == "ok" else "failed"
                        ),
                        error=(
                            None
                            if result.get("status") == "ok"
                            else str(result.get("errors", []))
                        ),
                    )
                    if profile_case["status"] == "failed":
                        profile_case["artifacts"] = []
                    atomic_write_json(cases_dir / f"{case_id}.json", result)
                    atomic_write_json(profile_dir / "manifest.json", manifest)
                    results.append(result)
                outcome = {
                    "schema_version": 1,
                    "session_id": session_id,
                    "run_id": plan.result_directory,
                    "case_ids": list(case_ids),
                    "status": (
                        "completed"
                        if all(result.get("status") == "ok" for result in results)
                        else "failed"
                    ),
                    "results": results,
                }
                manifest["status"] = outcome["status"]
                atomic_write_json(profile_dir / "manifest.json", manifest)
                atomic_write_json(profile_dir / "profile_result.json", outcome)
                return outcome
            except BaseException as error:
                manifest.update(
                    status=(
                        "interrupted"
                        if isinstance(error, (KeyboardInterrupt, SystemExit))
                        else "failed"
                    ),
                    error=str(error),
                )
                atomic_write_json(profile_dir / "manifest.json", manifest)
                raise


def capture_scope(backend):
    """Describe the backend's actual capture boundary, independently of replay."""
    if backend == "nsys":
        return "one measured concurrent round; seeds excluded"
    return "one forward step; seeds excluded"


class TraceCapture:
    def __init__(
        self,
        directory,
        name,
        *,
        backend="kineto",
        timeout=120,
        tp_size=1,
        enable_all_ranks=True,
        port=None,
        log_path=None,
        health_check=None,
        nsys_path=None,
        nsys_session=None,
        post=None,
        run=None,
    ):
        self.directory = Path(directory).resolve()
        self.name = name
        self.backend = backend
        self.timeout = timeout
        self.tp_size = tp_size
        self.enable_all_ranks = bool(enable_all_ranks)
        self.port = port
        self.log_path = None if log_path is None else Path(log_path)
        self._health_check = health_check
        self._log_offset = 0
        self._log_buffer = b""
        self._saving_traces: set[str] = set()
        self._saved_traces: set[str] = set()
        self._failed_traces: Dict[str, str] = {}
        self._existing_traces: Dict[Path, Tuple[int, int]] = {}
        self.nsys_path = nsys_path or "nsys"
        self.nsys_session = nsys_session
        if post is not None:
            self.post = post
        elif requests.post is _REAL_REQUESTS_POST:
            self.post = _no_proxy_post
        else:
            self.post = requests.post
        self.run = subprocess.run if run is None else run
        self.commands = []
        self._lock = threading.Lock()
        self._started = False
        self._attempted = False
        self._error = None
        self._stopped = False

    def _check_health(self) -> None:
        if self._health_check is not None:
            self._health_check()

    def _snapshot_existing_traces(self) -> Dict[Path, Tuple[int, int]]:
        snapshot: Dict[Path, Tuple[int, int]] = {}
        try:
            for path in self.directory.glob(f"{self.name}_wr*.json"):
                try:
                    st = path.stat()
                    snapshot[path.resolve()] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    continue
        except OSError:
            pass
        return snapshot

    def _parse_log_line(self, line: str, *, complete_line: bool) -> None:
        if "profiler trace saved:" in line:
            saved = line.split("profiler trace saved:", 1)[1].strip()
            name = Path(saved).name
            if name and (complete_line or name.endswith(".json")):
                self._saved_traces.add(name)
                self._saving_traces.discard(name)
        elif "saving profiler trace to " in line:
            tail = line.split("saving profiler trace to ", 1)[1].strip()
            if tail.endswith("(async)"):
                tail = tail[: -len("(async)")].strip()
            name = Path(tail).name
            if name and (complete_line or name.endswith(".json")):
                if name not in self._saved_traces:
                    self._saving_traces.add(name)
        elif complete_line and "failed to save profiler trace " in line:
            tail = line.split("failed to save profiler trace ", 1)[1].strip()
            path_part, _, reason = tail.partition(":")
            name = Path(path_part.strip()).name
            if name:
                self._failed_traces[name] = reason.strip() or "save failed"
                self._saving_traces.discard(name)

    def _refresh_log_state(self) -> None:
        if self.log_path is None:
            return
        try:
            if not self.log_path.is_file():
                return
            size = self.log_path.stat().st_size
            if size < self._log_offset:
                self._log_offset = 0
                self._log_buffer = b""
            with self.log_path.open("rb") as stream:
                stream.seek(self._log_offset)
                chunk = stream.read()
        except OSError:
            return
        if chunk:
            self._log_offset += len(chunk)
            data = self._log_buffer + chunk
            parts = data.split(b"\n")
            for raw_line in parts[:-1]:
                self._parse_log_line(
                    raw_line.decode("utf-8", errors="replace"), complete_line=True
                )
            tail = parts[-1]
            self._log_buffer = tail[-4096:] if len(tail) > 1024 * 1024 else tail
        if self._log_buffer:
            self._parse_log_line(
                self._log_buffer.decode("utf-8", errors="replace"), complete_line=False
            )

    def _command(self, action, *options):
        argv = [self.nsys_path, action, "--session=" + self.nsys_session, *options]
        record = {"command": argv}
        self.commands.append(record)
        try:
            result = self.run(
                argv, capture_output=True, text=True, timeout=self.timeout, check=False
            )
            record.update(
                returncode=result.returncode, stdout=result.stdout, stderr=result.stderr
            )
            if result.returncode:
                raise RuntimeError(f"nsys {action} failed: {result.stderr}")
        except BaseException as error:
            record["error"] = str(error)
            raise

    def start(self):
        # Every measured member holds this gate until the start acknowledgement.
        with self._lock:
            if self._error is not None:
                if isinstance(self._error, EngineLifecycleError):
                    raise self._error
                raise RuntimeError(error_message(self._error))
            if self._started:
                return
            try:
                self._check_health()
            except BaseException as error:
                self._error = error
                raise
            self._attempted = True
            try:
                if self.backend == "nsys":
                    self._command(
                        "start",
                        "--sample=process-tree",
                        "--cpuctxsw=process-tree",
                        "--output=" + str(self.directory / self.name),
                    )
                else:
                    if self.port is None:
                        raise RuntimeError(
                            "Kineto /start_profile requires a valid server port"
                        )
                    self._existing_traces = self._snapshot_existing_traces()
                    self._log_buffer = b""
                    self._saving_traces.clear()
                    self._saved_traces.clear()
                    self._failed_traces.clear()
                    if self.log_path is not None and self.log_path.is_file():
                        try:
                            self._log_offset = self.log_path.stat().st_size
                        except OSError:
                            self._log_offset = 0
                    else:
                        self._log_offset = 0
                    response = self.post(
                        f"http://127.0.0.1:{self.port}/start_profile",
                        json={
                            "gen_timeline": True,
                            "trace_name": self.name,
                            "start_step": 0,
                            "num_steps": 1,
                            "enable_all_rank": self.enable_all_ranks,
                        },
                        timeout=self.timeout,
                    )
                    response.raise_for_status()
                    ack = response.json()
                    if (
                        not isinstance(ack, dict)
                        or ack.get("status") != "ok"
                        or ack.get("error")
                    ):
                        raise RuntimeError(f"start_profile failed: {ack}")
                self._started = True
            except BaseException as error:
                if not isinstance(error, EngineLifecycleError):
                    try:
                        self._check_health()
                    except EngineLifecycleError as health_error:
                        self._error = health_error
                        raise health_error from error
                self._error = error
                raise

    @property
    def requires_session_restart(self):
        # StartProfile has no cancellation contract. Even a failed HTTP
        # acknowledgement may follow a successful arm on some TP ranks.
        return self.backend != "nsys" and self._attempted and not self._stopped

    def abort(self):
        if self.requires_session_restart:
            state = (
                "armed Kineto capture did not complete"
                if self._started
                else "Kineto start acknowledgement failed; capture state is unknown"
            )
            raise RuntimeError(
                f"{state}; /start_profile cannot cancel capture; "
                "the profiling engine must be stopped before another case"
            )
        if self.backend == "nsys" and self._attempted and not self._stopped:
            self._command("stop")
            self._stopped = True

    def finish(self, *, timeout: Optional[float] = None):
        if not self._started:
            raise RuntimeError("no measured request was traced")
        if self.backend == "nsys":
            self.abort()
            report = self.directory / (self.name + ".nsys-rep")
            if not report.is_file() or report.stat().st_size == 0:
                raise RuntimeError(
                    f"nsys stop did not produce a nonempty report: {report}"
                )
            return [report.name]
        effective_timeout = self.timeout if timeout is None else float(timeout)
        expected_ranks = tuple(range(self.tp_size)) if self.enable_all_ranks else (0,)
        deadline = time.monotonic() + effective_timeout
        complete = {}
        seen_signatures: Dict[Path, Tuple[int, int]] = {}
        rejected_signatures: Dict[Path, Tuple[int, int]] = {}
        while True:
            self._check_health()
            self._refresh_log_state()
            for rank in expected_ranks:
                if rank in complete:
                    continue
                rank_prefix = f"{self.name}_wr{rank}_"
                for failed_name, reason in self._failed_traces.items():
                    if failed_name.startswith(rank_prefix):
                        raise RuntimeError(
                            f"profiler failed to save trace {failed_name}: {reason}"
                        )
                for path in self.directory.glob(f"{rank_prefix}*.json"):
                    try:
                        before = path.stat()
                        sig = (before.st_mtime_ns, before.st_size)
                    except OSError:
                        continue
                    if sig == self._existing_traces.get(path.resolve()):
                        continue
                    if sig == rejected_signatures.get(path):
                        continue
                    log_ready = path.name in self._saved_traces
                    log_saving = path.name in self._saving_traces
                    if log_saving and not log_ready:
                        # ProfilerSaveWorker started saving this trace (and may
                        # still be running appendAsyncProfileTrace); wait for
                        # the completion marker rather than racing the file.
                        continue
                    if not _file_ends_with_json_object(path):
                        continue
                    if not log_ready and time.monotonic() + 0.05 < deadline:
                        if seen_signatures.get(path) != sig:
                            seen_signatures[path] = sig
                            continue
                    try:
                        if before.st_size <= _LARGE_TRACE_PARSE_THRESHOLD_BYTES:
                            trace = json.loads(path.read_text(encoding="utf-8"))
                            valid = isinstance(trace, dict) and bool(
                                trace.get("traceEvents")
                            )
                        else:
                            valid = _file_looks_like_nonempty_trace(path)
                        after = path.stat()
                        if (after.st_mtime_ns, after.st_size) != sig:
                            seen_signatures[path] = (after.st_mtime_ns, after.st_size)
                            continue
                        if valid:
                            complete[rank] = path.name
                            break
                        rejected_signatures[path] = sig
                    except ValueError:
                        try:
                            after = path.stat()
                            if (after.st_mtime_ns, after.st_size) == sig:
                                rejected_signatures[path] = sig
                        except OSError:
                            pass
                    except OSError:
                        pass
            if len(complete) == len(expected_ranks):
                self._stopped = True
                return [complete[rank] for rank in sorted(complete)]
            if time.monotonic() >= deadline:
                missing = sorted(set(expected_ranks) - complete.keys())
                raise RuntimeError(f"profile trace timeout; missing TP ranks {missing}")
            time.sleep(min(0.1, effective_timeout))


class TraceClient:
    def __init__(self, client, capture):
        self.client = client
        self.capture = capture

    def configure_scheduler(self, *args, **kwargs):
        return self.client.configure_scheduler(*args, **kwargs)

    def request(self, **kwargs):
        if kwargs["phase"] == "measure":
            self.capture.start()
        return self.client.request(**kwargs)


class ProfiledRunner:
    def __init__(self, client, tokenizer, directory, config, session_id):
        self.client = client
        self.tokenizer = tokenizer
        self.directory = Path(directory)
        self.config = config
        self.session_id = session_id
        self.session_reusable = True

    def run_case(self, case):
        if not self.session_reusable:
            raise RuntimeError(
                "profiling session requires engine shutdown after incomplete capture"
            )
        from rtp_llm.test.perf_test.prefill.probe import resolve_probe_block_size
        from rtp_llm.test.perf_test.prefill.runner import PrefillRunner

        settings = self.config["workload"].get("profiling", {})
        capture = TraceCapture(
            self.directory,
            case["case_id"],
            backend=settings.get("backend", "kineto"),
            timeout=settings.get("trace_timeout_seconds", 120),
            tp_size=self.config["model"]["topology"]["tp"],
            port=self.client.port,
            nsys_path=settings.get("nsys_path"),
            nsys_session=self.session_id,
        )
        diagnostic = dict(case, measure_runs=1)
        result = None
        try:
            result = PrefillRunner(
                TraceClient(self.client, capture),
                self.tokenizer,
                commit_tail_tokens=self.config["workload"]["commit_tail_tokens"],
                max_batch_tokens=self.config["engine"]["max_batch_tokens"],
                workspace_tokens=self.config["workload"].get("workspace_tokens"),
                input_ids_only=self.config["workload"].get(
                    "transport", DEFAULT_PREFILL_TRANSPORT
                )
                == "dashsc_input_ids",
                cache_block_size=resolve_probe_block_size(self.config),
                synthetic_cache_reuse=bool(
                    self.config["workload"].get("synthetic_cache_reuse", True)
                ),
            ).run_case(diagnostic)
            if result["status"] == "ok":
                files = capture.finish()
                case_dir = self.directory / case["case_id"]
                case_dir.mkdir(exist_ok=False)
                result["trace_files"] = []
                for name in files:
                    (self.directory / name).rename(case_dir / name)
                    result["trace_files"].append(case["case_id"] + "/" + name)
        except Exception as error:
            result = {
                "case_id": case["case_id"],
                "status": "trace_failed",
                "metrics": None,
                "errors": [{"code": "trace_failed", "message": str(error)}],
            }
        finally:
            if capture.requires_session_restart:
                self.session_reusable = False
            try:
                capture.abort()
            except Exception as error:
                # No result means a BaseException (such as EngineInterrupted)
                # is propagating. Cleanup must preserve that interruption.
                if result is not None:
                    result["status"] = "trace_failed"
                    result.setdefault("errors", []).append(
                        {"code": "trace_stop_failed", "message": str(error)}
                    )
        result["nsys_commands"] = capture.commands
        result["capture_scope"] = capture_scope(settings.get("backend", "kineto"))
        return result


class PrefillInlineProfiler:
    """Capture one post-measurement Kineto round for selected prefill cases."""

    def __init__(
        self,
        *,
        run_root: Union[str, Path],
        source_trace_dir: Union[str, Path],
        config: Mapping[str, Any],
        selected_case_ids: Sequence[str],
        selection_records: Sequence[Mapping[str, Any]] = (),
        session_id: str = "inline-prefill",
        local_tp_ranks: Optional[int] = None,
        log_path: Optional[Union[str, Path]] = None,
        health_check: Optional[Callable[[], None]] = None,
        capture_factory: Callable[..., Any] = TraceCapture,
    ):
        if not selected_case_ids or len(set(selected_case_ids)) != len(
            selected_case_ids
        ):
            raise PlanningError("inline profile case IDs must be non-empty and unique")
        if not _SESSION_ID.fullmatch(session_id):
            raise PlanningError(f"invalid profile session_id: {session_id!r}")
        self._run_root = Path(run_root)
        self._source_trace_dir = Path(source_trace_dir)
        self._config = dict(config)
        self._selected_ids = tuple(selected_case_ids)
        self._selected_set = frozenset(self._selected_ids)
        self._selection_records = [dict(item) for item in selection_records]
        self._session_id = self._resolve_session_id(session_id)
        settings = self._config["workload"].get("profiling", {})
        self._timeout = float(settings.get("trace_timeout_seconds", 120.0))
        self._enable_all_ranks = bool(settings.get("enable_all_ranks", False))
        tp = int(self._config["model"]["topology"]["tp"])
        self._local_tp_ranks = (
            tp if local_tp_ranks is None else min(tp, int(local_tp_ranks))
        )
        self._log_path = None if log_path is None else Path(log_path)
        self._health_check = health_check
        self._capture_factory = capture_factory
        self._session_reusable = True
        self._manifest: Optional[Dict[str, Any]] = None
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._finalized = False

    def _resolve_session_id(self, base: str) -> str:
        profile_dir = self._run_root / "profiles" / base
        if not profile_dir.exists():
            return base
        suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        candidate = f"{base}-{suffix}"
        if not _SESSION_ID.fullmatch(candidate):
            raise PlanningError(f"invalid profile session_id: {candidate!r}")
        return candidate

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def manifest_relpath(self) -> str:
        return f"profiles/{self._session_id}/manifest.json"

    @property
    def session_reusable(self) -> bool:
        return self._session_reusable

    def should_profile(self, case_id: str) -> bool:
        return case_id in self._selected_set

    def _ensure_initialized(self) -> None:
        if self._manifest is not None:
            return
        profile_dir = self._run_root / "profiles" / self._session_id
        profile_dir.mkdir(parents=True, exist_ok=True)
        (self._run_root / "traces" / self._session_id).mkdir(
            parents=True, exist_ok=True
        )
        self._source_trace_dir.mkdir(parents=True, exist_ok=True)
        scope = (
            "one diagnostic forward step after formal measurement; "
            "formal measurement excluded"
        )
        manifest = new_profile_manifest(
            "prefill",
            self._session_id,
            self._selected_ids,
            backend="kineto",
            capture_scope=scope,
        )
        self._manifest = manifest
        self._by_id = {entry["case_id"]: entry for entry in manifest["cases"]}
        atomic_write_json(profile_dir / "manifest.json", manifest)
        if self._selection_records:
            atomic_write_json(
                profile_dir / "selection.json",
                {
                    "schema_version": 1,
                    "session_id": self._session_id,
                    "enable_all_ranks": self._enable_all_ranks,
                    "selections": self._selection_records,
                },
            )

    def _write_manifest(self) -> None:
        if self._manifest is None:
            return
        profile_dir = self._run_root / "profiles" / self._session_id
        atomic_write_json(profile_dir / "manifest.json", self._manifest)

    def profile_case(self, case: Mapping[str, Any], runner: Any) -> Dict[str, Any]:
        case_id = str(case["case_id"])
        self._ensure_initialized()
        entry = self._by_id[case_id]
        if not self._session_reusable:
            message = (
                "prefill profiling session requires engine shutdown after "
                "incomplete capture"
            )
            entry.update(status="failed", error=message, artifacts=[])
            try:
                self._write_manifest()
            except Exception as error:
                _LOG.warning("failed to persist profile manifest: %s", error)
            return {
                "status": "failed",
                "manifest_path": self.manifest_relpath,
                "error": message,
            }

        capture_kwargs: Dict[str, Any] = {
            "backend": "kineto",
            "timeout": self._timeout,
            "tp_size": self._local_tp_ranks,
            "enable_all_ranks": self._enable_all_ranks,
            "port": runner.client.port,
            "log_path": self._log_path,
        }
        if self._health_check is not None:
            capture_kwargs["health_check"] = self._health_check
        capture = self._capture_factory(
            self._source_trace_dir,
            case_id,
            **capture_kwargs,
        )
        status = "failed"
        error_msg: Optional[str] = None
        artifacts = []
        moved_paths = []
        propagating = False
        try:
            diag_result = runner.run_profile_round(
                dict(case), TraceClient(runner.client, capture)
            )
            if diag_result.get("status") != "ok":
                # If /start_profile was armed and the step ran, wait for Kineto
                # to flush and disarm so subsequent cases are not halted. Bound
                # the drain window on transport errors where no step may have
                # entered the profiler.
                if capture._started:
                    drain_timeout = (
                        min(self._timeout, 10.0)
                        if diag_result.get("status") == "request_failed"
                        else self._timeout
                    )
                    try:
                        discarded = capture.finish(timeout=drain_timeout)
                    except EngineLifecycleError:
                        raise
                    except Exception:
                        discarded = ()
                    for name in discarded:
                        try:
                            (self._source_trace_dir / name).unlink(missing_ok=True)
                        except OSError:
                            pass
                raise RuntimeError(
                    f"diagnostic prefill round failed: {diag_result.get('errors', [])}"
                )
            files = capture.finish()
            if not files:
                raise RuntimeError("inline prefill profile produced no trace artifacts")
            case_trace_dir = self._run_root / "traces" / self._session_id / case_id
            case_trace_dir.mkdir(parents=True, exist_ok=True)
            for name in files:
                src = self._source_trace_dir / name
                dst = case_trace_dir / name
                shutil.move(str(src), str(dst))
                moved_paths.append(dst)
                record = trace_artifact(
                    self._run_root,
                    self._session_id,
                    case_id,
                    dst,
                    backend="kineto",
                )
                record["phase"] = "prefill"
                artifacts.append(record)
            status = "completed"
        except EngineLifecycleError as error:
            propagating = True
            for dst in moved_paths:
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
            entry.update(status="failed", error=error_message(error), artifacts=[])
            try:
                self._write_manifest()
            except Exception as write_error:
                _LOG.warning("failed to persist profile manifest: %s", write_error)
            raise
        except Exception as error:
            for dst in moved_paths:
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
            status = "failed"
            error_msg = error_message(error)
            artifacts = []
        except BaseException:
            propagating = True
            for dst in moved_paths:
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            if capture.requires_session_restart:
                self._session_reusable = False
            if not propagating:
                try:
                    capture.abort()
                except Exception as abort_error:
                    status = "failed"
                    artifacts = []
                    abort_msg = error_message(abort_error)
                    error_msg = error_message(
                        RuntimeError(
                            f"{error_msg}; {abort_msg}" if error_msg else abort_msg
                        )
                    )

        entry.update(status=status, error=error_msg, artifacts=artifacts)
        try:
            self._write_manifest()
        except Exception as error:
            status = "failed"
            persist_msg = f"profile manifest persistence failed: {error_message(error)}"
            error_msg = error_message(
                RuntimeError(
                    f"{persist_msg}; {error_msg}" if error_msg else persist_msg
                )
            )
        return {
            "status": status,
            "manifest_path": self.manifest_relpath,
            "error": error_msg,
        }

    def finalize(self) -> None:
        if self._finalized or self._manifest is None:
            return
        self._finalized = True
        for entry in self._manifest["cases"]:
            if entry["status"] == "pending":
                entry.update(
                    status="failed",
                    error="case did not complete formal measurement before profiling",
                    artifacts=[],
                )
        all_ok = all(
            entry["status"] == "completed" for entry in self._manifest["cases"]
        )
        self._manifest["status"] = "completed" if all_ok else "failed"
        try:
            self._write_manifest()
        except Exception as error:
            _LOG.warning("failed to finalize profile manifest: %s", error)
