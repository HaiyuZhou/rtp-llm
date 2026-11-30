"""Core tests for normalized-grid inline prefill timeline profiling."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rtp_llm.test.perf_test.aone.config_schema import parse_execution as parse_aone_exec
from rtp_llm.test.perf_test.aone.gang_worker import (
    _build_gang_execution_plan,
    _merge_workload,
)
from rtp_llm.test.perf_test.aone.package import (
    generate_aone_package,
    generate_gang_package,
)
from rtp_llm.test.perf_test.aone.plan import plan_resources as plan_aone_resources
from rtp_llm.test.perf_test.aone.sharding import plan_shards
from rtp_llm.test.perf_test.aone.worker import RemoteShardExecutor, load_remote_inputs
from rtp_llm.test.perf_test.capabilities import validate_aone_capability
from rtp_llm.test.perf_test.case_planning import plan_cases
from rtp_llm.test.perf_test.config_resolver import resolve_config
from rtp_llm.test.perf_test.config_schema import ConfigError, parse_config
from rtp_llm.test.perf_test.execution.aone_bazel import BazelAOneIntegration
from rtp_llm.test.perf_test.execution.aone_gang import GangAOneExecutor
from rtp_llm.test.perf_test.execution.distributed.prefill import execute_master_prefill
from rtp_llm.test.perf_test.execution.engine_session import EngineDiagnostics
from rtp_llm.test.perf_test.launch_config import prepare_config
from rtp_llm.test.perf_test.modes import create_prefill_adapter
from rtp_llm.test.perf_test.plan import build_execution_plan, thaw
from rtp_llm.test.perf_test.prefill.profile_selection import (
    select_prefill_profile_cases,
)
from rtp_llm.test.perf_test.profiling import parse_profile_manifest, profile_trace_path
from rtp_llm.test.perf_test.run_directory import initialize_run_directory
from rtp_llm.test.perf_test.state import RunState
from rtp_llm.test.perf_test.tests.support.fixtures import PERF_TEST_ROOT
from rtp_llm.test.perf_test.tests.support.gang import prefill_source


class _Tokenizer:
    def __init__(self):
        self._v = {}

    def encode(self, text: str):
        return [self._v.setdefault(w, len(self._v) + 1) for w in text.split()]


class _Client:
    def __init__(self, port: int = 19000):
        self.port = port

    def configure_scheduler(self, batch_size: int, mode: str = "prefill") -> None:
        pass

    def request(
        self, *, phase, prompt, input_ids, output_length, force_reuse_length=None, **_kw
    ):
        if force_reuse_length is not None:
            reuse = int(force_reuse_length)
        elif phase != "seed" and "__run_" in prompt:
            reuse = len(prompt.split(" __run_", 1)[0].split())
        else:
            reuse = 0
        return {
            "success": True,
            "input_len": len(input_ids),
            "output_len": output_length,
            "reuse_len": reuse,
            "latency_ms": 10.0,
            "ttft_ms": 10.0,
            "wait_time_ms": 0.5,
        }


def _aone_source(profiling, *, topology=None, execution=None):
    src = prefill_source(
        model={"topology": topology or {"tp": 1, "dp": 1, "pp": 1, "ep": 1}},
        engine={
            "max_seq_len": 2048,
            "max_batch_tokens": 4096,
            "concurrency_limit": 8,
            "args": {"reuse_cache": 1},
        },
        workload={
            "max_input_len": 1024,
            "cache_alignment": 64,
            "commit_tail_tokens": 64,
            "compute_steps": [256],
            "batch_sizes": [1],
            "measure_runs": 2,
            "min_compute_len": 64,
            "cache_lengths": [0, 256, 512],
            "seed": 1,
            "profiling": profiling,
        },
        execution={},
    )
    src["execution"] = execution or {
        "backend": "aone",
        "resource": "daily",
        "gpu_type": "H20_CU13",
        "shard_count": 2,
        "max_parallel": 2,
    }
    return src


def _plan(src, run_dir: str, *, source_dir: Path | None = None):
    prepared = prepare_config(src)
    resolved = resolve_config(
        src, source_dir=source_dir, execution_parser=parse_aone_exec
    )
    cases = plan_cases("prefill", prepared, resolved, execution_parser=parse_aone_exec)
    return build_execution_plan(
        mode="prefill",
        action="run",
        resolved=resolved,
        cases=cases,
        result_directory=run_dir,
        resource_planner=plan_aone_resources,
        capability_validator=validate_aone_capability,
    )


def _ok_post(trace_dir: Path, ranks=(0,)):
    def _post(_url, json=None, timeout=None):
        trace_dir.mkdir(parents=True, exist_ok=True)
        for r in ranks:
            (trace_dir / f"{json['trace_name']}_wr{r}_1.json").write_text(
                f'{{"traceEvents":[{{"name":"r{r}"}}]}}'
            )
        return Mock(raise_for_status=lambda: None, json=lambda: {"status": "ok"})

    return _post


class PrefillInlineProfilingTest(unittest.TestCase):

    def test_normalized_grid_selection(self):
        for bad, topo in (
            ({"backend": "nsys", "normalized_grid": {}}, None),
            ({"normalized_grid": {}}, {"tp": 1, "dp": 2, "pp": 1, "ep": 2}),
        ):
            with self.assertRaises(ConfigError):
                parse_config(
                    _aone_source(bad, topology=topo), execution_parser=parse_aone_exec
                )

        examples = PERF_TEST_ROOT / "examples"
        grid = {
            "normalized_grid": {
                "input_positions": [0.2, 0.5, 0.8],
                "cache_hit_ratios": [0.2, 0.5, 0.8],
            }
        }
        b1 = json.loads(
            (examples / "prefill_deepseek_v4_flash_b1_daily.json").read_text()
        )
        b1["workload"]["profiling"] = grid
        b1_plan = _plan(b1, "/tmp/b1", source_dir=examples)
        b1_ids, _ = select_prefill_profile_cases(
            b1_plan.cases, thaw(b1_plan.resolved_config)["workload"]["profiling"]
        )
        self.assertEqual((9, 9), (len(b1_ids), len(set(b1_ids))))

        batch = json.loads(
            (examples / "prefill_deepseek_v4_flash_batch_daily.json").read_text()
        )
        batch["workload"]["traffic_request_batches"]["num_cases"] = 120
        batch["workload"]["profiling"] = grid
        batch_plan = _plan(batch, "/tmp/batch", source_dir=examples)
        batch_ids, recs = select_prefill_profile_cases(
            batch_plan.cases, thaw(batch_plan.resolved_config)["workload"]["profiling"]
        )
        self.assertEqual((54, 54), (len(batch_ids), len(set(batch_ids))))
        self.assertEqual({2, 4, 8, 16, 24, 32}, {r["batch_size"] for r in recs})

    def test_aone_single_shard_inline_profiling_and_collection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            run_root = ws / "perf_test_results/run-shard"
            src = _aone_source(
                {"normalized_grid": {"points": [[0.2, 0.2], [0.8, 0.8]]}}
            )
            plan = _plan(src, str(run_root))
            initialize_run_directory(
                run_root, plan=plan, source_config=src, run_id="r", code_version="t"
            )
            sp = plan_shards(plan)
            pkg = generate_aone_package(
                run_root / "workload/aone_package",
                plan,
                run_id="r",
                ownership=sp.ownership,
                package="perf_test_results/run-shard/workload/aone_package",
            )
            want = set(
                select_prefill_profile_cases(
                    plan.cases, thaw(plan.resolved_config)["workload"]["profiling"]
                )[0]
            )
            testlogs, seen = ws / "bazel-testlogs", []
            for idx, shard in enumerate(sp.shards):
                inp = load_remote_inputs(
                    resolved_config=pkg.resolved_config,
                    resolved_workload=pkg.resolved_workload,
                    shard_plan=pkg.shard_plan,
                    shard_id=shard.shard_id,
                )
                seen.extend(inp.profile_case_ids)
                out = Path(tmp) / f"s{idx}" / f"perf_test_{shard.shard_id}"

                class _Sess:
                    client, diagnostics = _Client(19900 + idx), EngineDiagnostics()
                    assert_healthy = staticmethod(lambda: None)
                    __enter__ = lambda self: self
                    __exit__ = lambda self, *a: None

                adapter = create_prefill_adapter(
                    inp.config,
                    _Tokenizer(),
                    profile_case_ids=inp.profile_case_ids,
                    profile_selection=inp.profile_selection,
                    profile_session_id=f"inline-{shard.shard_id}",
                )
                with patch(
                    "rtp_llm.test.perf_test.prefill.profile.requests.post",
                    side_effect=_ok_post(out / "engine_traces"),
                ):
                    res = RemoteShardExecutor(
                        session_factory=lambda _p: _Sess(), adapter=adapter
                    ).execute(inp, out)
                self.assertEqual(RunState.COMPLETED, res.state)
                zpath = (
                    testlogs
                    / "perf_test_results/run-shard/workload/aone_package"
                    / f"shard_{idx:04d}/test.outputs/outputs.zip"
                )
                zpath.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zpath, "w") as zf:
                    for fp in sorted(out.rglob("*")):
                        if fp.is_file():
                            zf.write(
                                fp,
                                f"perf_test_{shard.shard_id}/{fp.relative_to(out).as_posix()}",
                            )

            self.assertEqual((len(want), want), (len(seen), set(seen)))
            integ = BazelAOneIntegration(
                workspace_root=ws,
                resource="daily",
                gpu_type="H20_CU13",
                max_parallel=2,
                testlogs_root=testlogs,
                artifact_root=run_root,
                run_command=Mock(return_value=Mock(returncode=0)),
                popen_command=Mock(return_value=Mock(wait=lambda: 0)),
            )
            integ.build(pkg)
            for target, shard in zip(pkg.targets, sp.shards):
                self.assertEqual(
                    "completed",
                    integ.collect(integ.submit(target, shard.shard_id), shard.shard_id)[
                        "status"
                    ],
                )
            got = set()
            for mp in (run_root / "profiles").glob("*/manifest.json"):
                m = parse_profile_manifest(json.loads(mp.read_text()))
                for c in m["cases"]:
                    got.add(c["case_id"])
                    profile_trace_path(
                        run_root,
                        m["session_id"],
                        c["case_id"],
                        c["artifacts"][0]["path"],
                    )
            self.assertEqual(want, got)

    def test_aone_gang_inline_profiling_and_worker_merge(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp) / "ws"
            run_root = ws / "perf_test_results/run-gang"
            src = _aone_source(
                {"enable_all_ranks": True, "normalized_grid": {"points": [[0.5, 0.5]]}},
                topology={"tp": 4, "dp": 1, "pp": 1, "ep": 4},
                execution={
                    "backend": "aone",
                    "resource": "daily",
                    "gpu_type": "H20_CU13",
                    "gpus_per_machine": 2,
                    "max_parallel": 2,
                },
            )
            plan = _plan(src, str(run_root))
            initialize_run_directory(
                run_root, plan=plan, source_config=src, run_id="g", code_version="t"
            )
            pkg = generate_gang_package(
                run_root / "workload/aone_package",
                plan,
                run_id="g",
                package="perf_test_results/run-gang/workload/aone_package",
            )
            gplan = json.loads(pkg.shard_plan.read_text())
            mout = Path(tmp) / "mout"
            mout.mkdir()
            merged = _merge_workload(
                str(pkg.resolved_config), str(pkg.resolved_workload), mout
            )
            bplan, bsrc = _build_gang_execution_plan(
                str(merged), SimpleNamespace(gang_plan=gplan), str(mout / "run")
            )
            cid = select_prefill_profile_cases(
                bplan.cases, thaw(bplan.resolved_config)["workload"]["profiling"]
            )[0][0]
            mlog = mout / "TEST_OUTPUT_g_0"
            mlog.mkdir()
            ext = lambda *a, **kw: SimpleNamespace(
                client=_Client(12333), assert_healthy=lambda: None, close=lambda: None
            )
            with (
                patch(
                    "rtp_llm.test.perf_test.execution.distributed.prefill.ExternalPrefillSession",
                    side_effect=ext,
                ),
                patch(
                    "rtp_llm.test.perf_test.test_util._load_tokenizer",
                    return_value=_Tokenizer(),
                ),
                patch(
                    "rtp_llm.test.perf_test.prefill.profile.requests.post",
                    side_effect=_ok_post(mlog, ranks=(0, 1)),
                ),
                patch(
                    "rtp_llm.test.perf_test.execution.distributed.prefill.generate_prefill_report",
                    return_value={"report_kind": "prefill"},
                ),
            ):
                res = execute_master_prefill(
                    bplan,
                    source_config=bsrc,
                    endpoint="http://127.0.0.1:12333",
                    tokenizer_path="/tmp/t",
                    server_log_path=str(mlog / "p.log"),
                    profiler_directory=mlog,
                    run_context=gplan,
                    local_world_size=2,
                )
            self.assertEqual(RunState.COMPLETED, res.state)

            testlogs = ws / "bazel-testlogs"
            tdir = testlogs / "perf_test_results/run-gang/workload/aone_package/gang"
            shutil.copytree(mout, tdir / "shard_1_of_2/test.outputs")
            w2 = tdir / "shard_2_of_2/test.outputs/TEST_OUTPUT_g_2"
            w2.mkdir(parents=True)
            for r in (2, 3):
                (w2 / f"{cid}_wr{r}_1.json").write_text(
                    f'{{"traceEvents":[{{"name":"r{r}"}}]}}'
                )

            col = GangAOneExecutor(
                workspace_root=ws,
                resource="daily",
                gpu_type="H20_CU13",
                max_parallel=2,
                testlogs_root=testlogs,
            )._collect(run_root, pkg, machine_count=2)
            self.assertEqual(RunState.COMPLETED, col.state)
            manifest = parse_profile_manifest(
                json.loads(
                    (run_root / "profiles/inline-prefill/manifest.json").read_text()
                )
            )
            self.assertEqual(
                [0, 1, 2, 3],
                sorted(a["rank"] for a in manifest["cases"][0]["artifacts"]),
            )
            for a in manifest["cases"][0]["artifacts"]:
                profile_trace_path(run_root, "inline-prefill", cid, a["path"])


if __name__ == "__main__":
    unittest.main()
