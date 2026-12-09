"""Batch ingestion, window enforcement, canonical ordering, and micro-batch chunking."""

from typing import Iterable, Mapping, Sequence

from .contracts import (
    BatchWindow,
    HydraulicRequestItem,
    IngestedBatch,
    MicroBatchSlice,
    WindowViolationError,
)


def parse_request_item(raw: HydraulicRequestItem | Mapping[str, object]) -> HydraulicRequestItem:
    if isinstance(raw, HydraulicRequestItem):
        return raw
    return HydraulicRequestItem(
        req_id=str(raw["req_id"]),
        manifold_shard=str(raw.get("manifold_shard", "shard-default")),
        pump_series=str(raw.get("pump_series", "A10VSO")),
        candidate_idx=int(raw["candidate_idx"]),
        timestamp_ms=int(raw["timestamp_ms"]),
        displacement_cc=float(raw["displacement_cc"]),
        pressure_bar=float(raw["pressure_bar"]),
        flow_lpm=float(raw["flow_lpm"]),
        swash_deg=float(raw.get("swash_deg", 12.0)),
        suction_bar=float(raw.get("suction_bar", 0.95)),
        viscosity_cst=float(raw.get("viscosity_cst", 32.0)),
        relevance_label=float(raw.get("relevance_label", 0.0)),
        port_compatible=bool(raw.get("port_compatible", True)),
        is_padding=bool(raw.get("is_padding", False)),
        sample_weight=float(raw.get("sample_weight", 1.0)),
    )


def make_padding_slot(
    *,
    req_id: str = "__pad__",
    manifold_shard: str = "__pad_shard__",
    candidate_idx: int = 999999,
    timestamp_ms: int = 0,
) -> HydraulicRequestItem:
    """Create a neutral padding slot strictly flagged as is_padding=True."""
    return HydraulicRequestItem(
        req_id=req_id,
        manifold_shard=manifold_shard,
        pump_series="PAD",
        candidate_idx=candidate_idx,
        timestamp_ms=timestamp_ms,
        displacement_cc=0.0,
        pressure_bar=0.0,
        flow_lpm=0.0,
        swash_deg=0.0,
        suction_bar=0.0,
        viscosity_cst=0.0,
        relevance_label=0.0,
        port_compatible=False,
        is_padding=True,
        sample_weight=0.0,
    )


class HydraulicReqInService:
    """Ingests axial piston pump operating requests with window gating and chunking."""

    def validate_window(
        self,
        items: Iterable[HydraulicRequestItem],
        window: BatchWindow,
    ) -> list[HydraulicRequestItem]:
        accepted: list[HydraulicRequestItem] = []
        for item in items:
            if item.is_padding:
                accepted.append(item)
                continue
            if not item.req_id.strip():
                raise ValueError("req_id must be non-empty for real hydraulic request items")
            if not item.manifold_shard.strip():
                raise ValueError("manifold_shard must be non-empty")
            if item.timestamp_ms > window.window_end_ms:
                raise WindowViolationError(
                    f"future timestamp leakage for {item.req_id}: "
                    f"{item.timestamp_ms} > window_end_ms {window.window_end_ms}"
                )
            if item.timestamp_ms < window.earliest_allowed_ms:
                raise WindowViolationError(
                    f"expired late request for {item.req_id}: "
                    f"{item.timestamp_ms} < earliest_allowed_ms {window.earliest_allowed_ms}"
                )
            accepted.append(item)
        return accepted

    def canonical_sort(self, items: Sequence[HydraulicRequestItem]) -> tuple[HydraulicRequestItem, ...]:
        """Sort deterministically by (is_padding, manifold_shard, req_id, candidate_idx)."""
        return tuple(
            sorted(
                items,
                key=lambda rec: (1 if rec.is_padding else 0, rec.manifold_shard, rec.req_id, rec.candidate_idx),
            )
        )

    def chunk_items(
        self,
        *,
        batch_id: str,
        items: Sequence[HydraulicRequestItem],
        chunk_size: int,
        pad_tail: bool = False,
        window_end_ms: int = 0,
    ) -> tuple[MicroBatchSlice, ...]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        ordered = list(self.canonical_sort(items))
        if not ordered:
            return ()
        slices: list[MicroBatchSlice] = []
        total_slices = (len(ordered) + chunk_size - 1) // chunk_size
        for idx in range(total_slices):
            start = idx * chunk_size
            chunk = list(ordered[start : start + chunk_size])
            pad_added = 0
            if pad_tail and len(chunk) < chunk_size:
                needed = chunk_size - len(chunk)
                for p in range(needed):
                    chunk.append(
                        make_padding_slot(
                            req_id=f"__pad_{idx}_{p}__",
                            manifold_shard="__pad_shard__",
                            candidate_idx=100000 + idx * chunk_size + p,
                            timestamp_ms=window_end_ms,
                        )
                    )
                pad_added = needed
            existing_pads = sum(1 for item in chunk if item.is_padding)
            slices.append(
                MicroBatchSlice(
                    batch_id=batch_id,
                    slice_index=idx,
                    total_slices=total_slices,
                    items=tuple(chunk),
                    padding_count=existing_pads if existing_pads >= pad_added else pad_added,
                )
            )
        return tuple(slices)

    def split_by_manifold_shard(
        self,
        items: Sequence[HydraulicRequestItem],
    ) -> dict[str, tuple[HydraulicRequestItem, ...]]:
        grouped: dict[str, list[HydraulicRequestItem]] = {}
        for item in self.canonical_sort(items):
            if item.is_padding:
                continue
            grouped.setdefault(item.manifold_shard, []).append(item)
        return {shard: tuple(records) for shard, records in sorted(grouped.items())}

    def ingest_batch(
        self,
        *,
        batch_id: str,
        raw_items: Iterable[HydraulicRequestItem | Mapping[str, object]],
        window: BatchWindow,
        chunk_size: int = 16,
        pad_tail: bool = False,
    ) -> IngestedBatch:
        if not batch_id.strip():
            raise ValueError("batch_id must be non-empty")
        parsed = [parse_request_item(raw) for raw in raw_items]
        validated = self.validate_window(parsed, window)
        ordered = self.canonical_sort(validated)
        slices = self.chunk_items(
            batch_id=batch_id,
            items=ordered,
            chunk_size=chunk_size,
            pad_tail=pad_tail,
            window_end_ms=window.window_end_ms,
        )
        real_items = [item for item in ordered if not item.is_padding]
        pad_count = sum(s.padding_count for s in slices) if pad_tail else sum(1 for item in ordered if item.is_padding)
        incompat_count = sum(1 for item in real_items if not item.port_compatible)
        shards = tuple(sorted({item.manifold_shard for item in real_items}))
        return IngestedBatch(
            batch_id=batch_id,
            window=window,
            items=ordered,
            slices=slices,
            real_count=len(real_items),
            padding_count=pad_count,
            incompatible_port_count=incompat_count,
            shard_names=shards,
        )
