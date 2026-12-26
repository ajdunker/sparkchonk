# SPDX-License-Identifier: AGPL-3.0-only
import io
import json
import queue
import re
import threading
import time
import unittest
from types import SimpleNamespace

import sessions
from run import Runner
from telemetry import Telemetry
from serving import Dispatch, Job, Handler, pieces, request_finish_reason
from test_protocol import Tokens


class TestTelemetry(unittest.TestCase):
    def test_completed_request_counters_and_cache(self):
        telemetry = Telemetry()
        job = Job({"ids": [1, 2, 3], "stream": True})
        telemetry.start(job)
        job.tokens.extend([4, 5])
        telemetry.progress(job)
        self.assertIn("vllm:generation_tokens_running 2", telemetry.render({}).decode())
        telemetry.finish(job, {"ids": [4, 5, 2], "cached": 2}, "stop")
        text = telemetry.render(
            {"kv_pool_tokens": 100, "kv_mapped_tokens": 42}
        ).decode()
        self.assertIn("vllm:prompt_tokens_total 3\n", text)
        self.assertIn("vllm:generation_tokens_total 3\n", text)
        self.assertIn("vllm:prompt_tokens_cached_total 2\n", text)
        self.assertIn("vllm:generation_tokens_running 0\n", text)
        self.assertIn("vllm:num_requests_running 0\n", text)
        self.assertIn('vllm:request_success_total{finished_reason="stop"} 1', text)
        self.assertIn("vllm:gpu_cache_usage_perc 0.420000\n", text)

    def test_live_tokens_and_admission_rejection(self):
        telemetry = Telemetry()
        job = Job({"ids": [1, 2], "max_tokens": 1, "stream": True})
        telemetry.start(job)
        telemetry.running(job)
        job.tokens.extend([3])
        telemetry.progress(job)
        text = telemetry.render({}).decode()
        self.assertIn("vllm:generation_tokens_total 1\n", text)
        self.assertIn("vllm:num_requests_running 1\n", text)
        telemetry.fail(job, admitted=False)
        text = telemetry.render({}).decode()
        self.assertIn("vllm:admission_rejections_total 1\n", text)
        self.assertIn("vllm:request_failure_total 0\n", text)
        self.assertIn("vllm:num_requests_waiting 0\n", text)
        self.assertIn('finished_reason="abort"} 0', text)
        telemetry.queue_update(3)
        self.assertIn("vllm:num_requests_waiting 3\n", telemetry.render({}).decode())

    def test_waiting_includes_http_and_atlas_queues(self):
        telemetry = Telemetry()
        jobs = [Job({"ids": [1], "stream": True}) for _ in range(10)]
        for job in jobs:
            telemetry.start(job)
        telemetry.queue_update(5)
        self.assertIn("vllm:num_requests_waiting 15\n", telemetry.render({}).decode())

        for job in jobs[:2]:
            telemetry.submitted(job)
        self.assertIn("vllm:num_requests_waiting 13\n", telemetry.render({}).decode())

        for job in jobs[:2]:
            telemetry.running(job)
        self.assertIn("vllm:num_requests_waiting 13\n", telemetry.render({}).decode())

    def test_scrape_state_snapshot_is_consistent(self):
        telemetry = Telemetry()
        info = {"kv_pool_tokens": 100, "kv_mapped_tokens": 50}
        copied = threading.Event()
        release = threading.Event()

        failures = []

        class Info:
            def keys(self):
                copied.set()
                if telemetry._lock.acquire(blocking=False):
                    failures.append(AssertionError("info copied outside telemetry lock"))
                else:
                    release.wait(timeout=2)
                return ["kv_pool_tokens", "kv_mapped_tokens"]

            def __getitem__(self, key):
                return info_values[key]

            def update(self, **values):
                info_values.update(values)

        info_values = dict(info)
        info = Info()
        worker = threading.Thread(target=lambda: telemetry.render(info), daemon=True)
        worker.start()
        self.assertTrue(copied.wait(timeout=2))
        update = threading.Thread(
            target=lambda: telemetry.queue_update(0, 0, {}, info), daemon=True
        )
        update.start()
        release.set()
        worker.join(timeout=2)
        update.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(update.is_alive())
        self.assertEqual(failures, [])

    def test_finish_reason(self):
        telemetry = Telemetry()
        job = Job({"ids": [1], "max_tokens": 2, "stream": True})
        telemetry.start(job)
        telemetry.finish(job, {"ids": [2], "cached": 0})
        self.assertIn('finished_reason="length"} 1', telemetry.render({}).decode())

    def test_session_nonstreaming_job_is_running_before_first_chunk(self):
        class Child:
            def __init__(self):
                self.stdin = io.StringIO()

        runner = Runner.__new__(Runner)
        runner.eos = 2
        runner.tok = Tokens()
        runner.args = SimpleNamespace(lanes=2, sessions=True)
        runner.child = Child()
        runner.info = {}
        received = threading.Event()
        released = threading.Event()

        class ObservedTelemetry(Telemetry):
            def queue_update(self, *args):
                super().queue_update(*args)
                received.set()

        reads = 0

        def read_event():
            nonlocal reads
            reads += 1
            if reads == 1:
                return {"queued": 0, "kv_mapped_tokens": 0, "done": []}
            released.wait(timeout=2)
            return {
                "queued": 0,
                "kv_mapped_tokens": 0,
                "done": [{"tag": 1, "row": {"ids": [3], "cached": 0}}],
            }

        runner.read = read_event
        telemetry = ObservedTelemetry()
        job = Job({"ids": [1, 2], "stream": False, "sample": [1]})
        telemetry.start(job)
        dispatch = SimpleNamespace(
            runner=runner, jobs=queue.Queue(), telemetry=telemetry, window=0
        )
        dispatch.jobs.put(job)
        dispatch.jobs.put(None)
        worker = threading.Thread(target=sessions.run, args=(dispatch,), daemon=True)
        worker.start()
        deadline = time.monotonic() + 2
        while not runner.child.stdin.getvalue() and time.monotonic() < deadline:
            time.sleep(0.001)
        self.assertTrue(runner.child.stdin.getvalue())
        self.assertTrue(received.wait(timeout=2))
        text = telemetry.render(runner.info).decode()
        self.assertIn("vllm:num_requests_running 1\n", text)
        self.assertIn("vllm:num_requests_waiting 0\n", text)
        released.set()
        worker.join(timeout=2)
        self.assertFalse(worker.is_alive())
        self.assertEqual(job.events.get_nowait()["ids"], [3])

    def test_session_owner_failure_clears_atlas_queue(self):
        class Child:
            stdin = io.StringIO()

        runner = Runner.__new__(Runner)
        runner.args = SimpleNamespace(lanes=2, sessions=True)
        runner.child = Child()
        runner.info = {"kv_mapped_tokens": 50, "kv_pool_tokens": 100}
        runner.read = lambda: (_ for _ in ()).throw(RuntimeError("Atlas failed"))
        telemetry = Telemetry()
        jobs = []
        for _ in range(3):
            job = Job({"ids": [1], "stream": False, "sample": [1]})
            telemetry.start(job)
            telemetry.submitted(job)
            jobs.append(job)
        pending = {tag: job for tag, job in enumerate(jobs)}
        telemetry.queue_update(1, 50, pending, runner.info)
        self.assertIn("vllm:num_requests_waiting 1\n", telemetry.render(runner.info).decode())
        dispatch = SimpleNamespace(
            runner=runner, jobs=queue.Queue(), telemetry=telemetry, window=0
        )
        for job in jobs:
            dispatch.jobs.put(job)
        dispatch.jobs.put(None)
        sessions.run(dispatch)
        text = telemetry.render(runner.info).decode()
        self.assertIn("vllm:num_requests_running 0\n", text)
        self.assertIn("vllm:num_requests_waiting 0\n", text)
        self.assertIn("vllm:request_failure_total 3\n", text)
        self.assertEqual(runner.info["queued"], 0)

    def test_atlas_queue_distinguishes_admitted_and_waiting_sessions(self):
        telemetry = Telemetry()
        pending = {}
        for tag in range(3):
            job = Job({"ids": [tag], "stream": False, "sample": [1]})
            telemetry.start(job)
            telemetry.submitted(job)
            pending[tag] = job
        telemetry.queue_update(1, 0, pending)
        text = telemetry.render({}).decode()
        self.assertIn("vllm:num_requests_running 2\n", text)
        self.assertIn("vllm:num_requests_waiting 1\n", text)
        telemetry.queue_update(0, 0, pending)
        text = telemetry.render({}).decode()
        self.assertIn("vllm:num_requests_running 3\n", text)
        self.assertIn("vllm:num_requests_waiting 0\n", text)

    def test_tool_call_finish_reason_matches_nonstreaming_response(self):
        tokenizer = Tokens()
        runner = Runner.__new__(Runner)
        runner.tok = tokenizer
        runner.eos = 2
        job = Job({"ids": [1], "max_tokens": 100, "eos": 2}, request_tools=True)
        encode = lambda text: tokenizer.encode(text, False, False)
        complete = [9, *encode("read_file"), 32, *encode('{"path":"a"}')]
        malformed = [9, *encode("write_file"), 32, *encode('{"path":')]

        cases = (
            ([*complete, 2], "tool_calls"),
            ([*complete, *malformed, 2], "stop"),
            ([*complete, *malformed], "length"),
            ([*malformed, 2], "stop"),
        )
        for ids, expected in cases:
            with self.subTest(ids=ids, expected=expected):
                result = {
                    "prompt": 1,
                    "cached": 0,
                    "ids": ids,
                }
                response = runner.response(result, "sparkchonk-nano", {"tools": [True]})
                actual = response["choices"][0]["finish_reason"]
                self.assertEqual(actual, expected)
                self.assertEqual(request_finish_reason(runner, job, {"ids": ids}), actual)

    def test_failed_and_disconnected_requests(self):
        telemetry = Telemetry()
        job = Job({"ids": [1], "stream": True})
        telemetry.start(job)
        telemetry.fail(job)
        text = telemetry.render({}).decode()
        self.assertIn("vllm:prompt_tokens_total 0\n", text)
        self.assertIn("vllm:generation_tokens_total 0\n", text)
        self.assertIn("vllm:request_failure_total 1\n", text)
        self.assertIn('vllm:request_success_total{finished_reason="error"} 1', text)
        self.assertIn('vllm:request_success_total{finished_reason="stop"} 0', text)

    def test_batch_totals_are_monotonic(self):
        telemetry = Telemetry()
        for prompt, output in (([1, 2], [3]), ([1], [2, 3])):
            job = Job({"ids": prompt, "stream": True})
            telemetry.start(job)
            telemetry.finish(job, {"ids": output, "cached": 0})
        text = telemetry.render({}).decode()
        self.assertIn("vllm:prompt_tokens_total 3\n", text)
        self.assertIn("vllm:generation_tokens_total 3\n", text)

    def test_http_metrics_endpoint(self):
        exited = [False]
        r = type(
            "Runner",
            (),
            {"child": type("Child", (), {"poll": lambda self: 1 if exited[0] else None})(), "info": {}},
        )()
        h = Handler.__new__(Handler)
        h.server = type("Server", (), {"runner": r})()
        h.path = "/metrics"
        h.send_response = lambda status: None
        h.send_header = lambda name, value: None
        h.end_headers = lambda: None
        h.wfile = __import__("io").BytesIO()
        h.server.dispatch = type("Dispatch", (), {"telemetry": Telemetry()})()
        h.do_GET()
        body = json.dumps({"health": "not prometheus"})
        self.assertNotIn(body, h.wfile.getvalue().decode())
        self.assertIn(b"vllm:prompt_tokens_total 0\n", h.wfile.getvalue())
        exited[0] = True
        h.wfile = __import__("io").BytesIO()
        h.do_GET()
        self.assertIn(b"vllm:prompt_tokens_total 0\n", h.wfile.getvalue())


if __name__ == "__main__":
    unittest.main()
