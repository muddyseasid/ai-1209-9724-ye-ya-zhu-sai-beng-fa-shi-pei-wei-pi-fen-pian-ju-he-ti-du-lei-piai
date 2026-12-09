import contextlib
import io
import json
import threading
import unittest
import urllib.request

from piston_pump_rank.cli import main as cli_main
from piston_pump_rank.coordinator import PumpRankCoordinator
from piston_pump_rank.http_api import PumpHttpServer, dispatch_request
from piston_pump_rank.manifold_replay_bench import generate_synthetic_pump_requests


def _payload_items(count: int = 8) -> list[dict]:
    items = generate_synthetic_pump_requests(count, seed=9724, base_ts=1_760_000_000_000)
    return [
        {
            "req_id": it.req_id,
            "manifold_shard": it.manifold_shard,
            "pump_series": it.pump_series,
            "candidate_idx": it.candidate_idx,
            "timestamp_ms": it.timestamp_ms,
            "displacement_cc": it.displacement_cc,
            "pressure_bar": it.pressure_bar,
            "flow_lpm": it.flow_lpm,
            "swash_deg": it.swash_deg,
            "suction_bar": it.suction_bar,
            "viscosity_cst": it.viscosity_cst,
            "relevance_label": it.relevance_label,
            "port_compatible": it.port_compatible,
            "is_padding": it.is_padding,
            "sample_weight": it.sample_weight,
        }
        for it in items
    ]


class TestCliHttp(unittest.TestCase):
    def setUp(self) -> None:
        self.coord = PumpRankCoordinator(":memory:")

    def tearDown(self) -> None:
        self.coord.close()

    def test_http_healthz_routes_and_unknown_404(self) -> None:
        code_h, body_h = dispatch_request(self.coord, "GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(body_h["status"], "ok")

        code_r, body_r = dispatch_request(self.coord, "GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {r["path"] for r in body_r["routes"]}
        self.assertIn("/api/v1/pump/batches", paths)
        self.assertIn("/api/v1/pump/policies/rollback", paths)

        code_404, body_404 = dispatch_request(self.coord, "GET", "/api/v1/unknown")
        self.assertEqual(code_404, 404)
        self.assertEqual(body_404["error"], "not_found")

    def test_http_submit_batch_state_and_audit(self) -> None:
        payload = {
            "batch_id": "http-batch-1",
            "chunk_size": 4,
            "pad_tail": True,
            "items": _payload_items(8),
        }
        code, res = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code, 200)
        self.assertTrue(res["accepted"])
        self.assertEqual(res["committed_revision"], 2)

        st_code, state = dispatch_request(self.coord, "GET", "/api/v1/pump/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["revision"], 2)

        au_code, audit = dispatch_request(self.coord, "GET", "/api/v1/pump/audit?limit=10")
        self.assertEqual(au_code, 200)
        self.assertGreaterEqual(len(audit["events"]), 2)

    def test_http_rollback_freezes_batch_and_rejects_replay(self) -> None:
        payload = {"batch_id": "http-batch-rb", "items": _payload_items(8)}
        code1, _ = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code1, 200)

        rb_req = {"target_revision": 1, "retract_batches": ["http-batch-rb"], "reason": "faulty_shard"}
        rb_code, rb_body = dispatch_request(
            self.coord,
            "POST",
            "/api/v1/pump/policies/rollback",
            json.dumps(rb_req).encode("utf-8"),
        )
        self.assertEqual(rb_code, 200)
        self.assertIn("http-batch-rb", rb_body["frozen_batches"])

        code2, res2 = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code2, 409)
        self.assertEqual(res2["status"], "REJECTED_FROZEN_BATCH")

    def test_http_exact_retry_replays_without_double_entry(self) -> None:
        payload = {"batch_id": "http-batch-retry", "chunk_size": 4, "pad_tail": True, "items": _payload_items(8)}
        raw = json.dumps(payload).encode("utf-8")
        code1, res1 = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", raw)
        self.assertEqual(code1, 200)
        self.assertEqual(res1["status"], "COMMITTED")

        code2, res2 = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", raw)
        self.assertEqual(code2, 200)
        self.assertEqual(res2["status"], "IDEMPOTENT_REPLAY")
        self.assertEqual(res2["committed_revision"], res1["committed_revision"])
        self.assertEqual(res2["weights"], res1["weights"])
        self.assertEqual(res2["request_digest"], res1["request_digest"])

        st_code, state = dispatch_request(self.coord, "GET", "/api/v1/pump/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["counts"]["commits"], 1)
        self.assertEqual(state["revision"], res1["committed_revision"])

    def test_http_tampered_retry_same_batch_id_returns_409(self) -> None:
        payload = {"batch_id": "http-batch-tamper", "items": _payload_items(8)}
        code1, _ = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", json.dumps(payload).encode("utf-8"))
        self.assertEqual(code1, 200)

        tampered = {"batch_id": "http-batch-tamper", "items": _payload_items(12)}
        code2, res2 = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", json.dumps(tampered).encode("utf-8"))
        self.assertEqual(code2, 409)
        self.assertEqual(res2["status"], "REJECTED_IDEMPOTENCY_CONFLICT")

        st_code, state = dispatch_request(self.coord, "GET", "/api/v1/pump/state")
        self.assertEqual(st_code, 200)
        self.assertEqual(state["counts"]["commits"], 1)

    def test_http_invalid_json_returns_400(self) -> None:
        code, body = dispatch_request(self.coord, "POST", "/api/v1/pump/batches", b"{bad-json")
        self.assertEqual(code, 400)
        self.assertEqual(body["error"], "invalid_json")

    def test_ephemeral_port_http_smoke(self) -> None:
        server = PumpHttpServer(self.coord, host="127.0.0.1", port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}/healthz"
            with urllib.request.urlopen(url, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["service"], "piston_pump_rank")
        finally:
            server.shutdown()
            thread.join(timeout=2)

    def test_cli_demo_bench_and_fault_replay_commands(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(cli_main(["demo"]), 0)
            self.assertEqual(cli_main(["bench", "--items", "200", "--batch-size", "25"]), 0)
            self.assertEqual(cli_main(["fault-replay"]), 0)
            self.assertEqual(cli_main(["fuzz"]), 0)
        self.assertIn("parity_passed", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
