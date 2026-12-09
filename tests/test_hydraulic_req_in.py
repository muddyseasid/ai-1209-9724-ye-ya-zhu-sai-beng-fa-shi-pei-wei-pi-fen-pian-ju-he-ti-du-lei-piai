import unittest

from piston_pump_rank.hydraulic_req_in import (
    BatchWindow,
    HydraulicReqInService,
    HydraulicRequestItem,
    WindowViolationError,
)


def _sample_item(
    req_id: str = "REQ-1",
    shard: str = "manifold-a",
    cand: int = 0,
    ts: int = 1000,
    port_ok: bool = True,
) -> HydraulicRequestItem:
    return HydraulicRequestItem(
        req_id=req_id,
        manifold_shard=shard,
        pump_series="A10VSO",
        candidate_idx=cand,
        timestamp_ms=ts,
        displacement_cc=71.0,
        pressure_bar=240.0,
        flow_lpm=105.0,
        swash_deg=14.0,
        suction_bar=0.95,
        viscosity_cst=32.0,
        relevance_label=1.0 if cand == 0 else 0.2,
        port_compatible=port_ok,
    )


class TestHydraulicReqIn(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = HydraulicReqInService()
        self.window = BatchWindow(window_start_ms=1000, window_end_ms=2000, late_grace_ms=300)

    def test_future_window_leakage_raises(self) -> None:
        items = [_sample_item(ts=2001)]
        with self.assertRaises(WindowViolationError):
            self.svc.ingest_batch(batch_id="b-future", raw_items=items, window=self.window)

    def test_expired_late_request_rejected_outside_grace(self) -> None:
        items = [_sample_item(ts=699)]
        with self.assertRaises(WindowViolationError):
            self.svc.ingest_batch(batch_id="b-expired", raw_items=items, window=self.window)

    def test_late_request_within_grace_accepted(self) -> None:
        items = [_sample_item(ts=700)]
        batch = self.svc.ingest_batch(batch_id="b-grace", raw_items=items, window=self.window)
        self.assertEqual(batch.real_count, 1)
        self.assertEqual(batch.padding_count, 0)

    def test_chunk_padding_marks_tail_slots_cleanly(self) -> None:
        items = [_sample_item(req_id=f"REQ-{i}", cand=i, ts=1100 + i) for i in range(5)]
        batch = self.svc.ingest_batch(
            batch_id="b-pad",
            raw_items=items,
            window=self.window,
            chunk_size=4,
            pad_tail=True,
        )
        self.assertEqual(len(batch.slices), 2)
        self.assertEqual(batch.real_count, 5)
        self.assertEqual(batch.padding_count, 3)
        self.assertEqual(len(batch.slices[1].items), 4)
        self.assertTrue(all(x.is_padding for x in batch.slices[1].items[1:]))

    def test_canonical_sort_order_invariant(self) -> None:
        a = _sample_item(req_id="REQ-B", shard="shard-2", cand=1)
        b = _sample_item(req_id="REQ-A", shard="shard-1", cand=2)
        c = _sample_item(req_id="REQ-A", shard="shard-1", cand=0)
        batch1 = self.svc.ingest_batch(batch_id="b-1", raw_items=[a, b, c], window=self.window)
        batch2 = self.svc.ingest_batch(batch_id="b-2", raw_items=[c, a, b], window=self.window)
        self.assertEqual([x.canonical_key for x in batch1.items], [x.canonical_key for x in batch2.items])

    def test_split_by_manifold_shard_excludes_padding(self) -> None:
        items = [
            _sample_item(req_id="REQ-1", shard="north", cand=0),
            _sample_item(req_id="REQ-2", shard="south", cand=0, port_ok=False),
        ]
        batch = self.svc.ingest_batch(batch_id="b-shard", raw_items=items, window=self.window, chunk_size=4, pad_tail=True)
        grouped = self.svc.split_by_manifold_shard(batch.slices[0].items)
        self.assertEqual(sorted(grouped.keys()), ["north", "south"])
        self.assertEqual(batch.incompatible_port_count, 1)


if __name__ == "__main__":
    unittest.main()
