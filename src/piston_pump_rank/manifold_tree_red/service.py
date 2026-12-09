"""Balanced binary-tree reduction invariant to chunk size, order, and shard split."""

import hashlib
from decimal import Decimal, localcontext
from typing import Iterable, Sequence

from ..flow_zero_mask.contracts import FEATURE_COUNT, MaskedCandidate
from .contracts import TreeNodePayload, TreeReductionResult, VectorContribution


def _zero_node(dim: int) -> TreeNodePayload:
    return TreeNodePayload(
        total_weight_dec="0",
        sums_dec=("0",) * dim,
        active_count=0,
        depth=0,
    )


def _merge_nodes(left: TreeNodePayload, right: TreeNodePayload) -> TreeNodePayload:
    dim = len(left.sums_dec)
    with localcontext() as ctx:
        ctx.prec = 34
        w = Decimal(left.total_weight_dec) + Decimal(right.total_weight_dec)
        sums = tuple(
            str(Decimal(left.sums_dec[idx]) + Decimal(right.sums_dec[idx]))
            for idx in range(dim)
        )
    return TreeNodePayload(
        total_weight_dec=str(w),
        sums_dec=sums,
        active_count=left.active_count + right.active_count,
        depth=max(left.depth, right.depth) + 1,
    )


def _reduce_balanced_tree(leaves: Sequence[TreeNodePayload], dim: int) -> TreeNodePayload:
    if not leaves:
        return _zero_node(dim)
    layer = list(leaves)
    while len(layer) > 1:
        next_layer: list[TreeNodePayload] = []
        for idx in range(0, len(layer), 2):
            if idx + 1 < len(layer):
                next_layer.append(_merge_nodes(layer[idx], layer[idx + 1]))
            else:
                next_layer.append(layer[idx])
        layer = next_layer
    return layer[0]


def _digest_node(node: TreeNodePayload, policy_version: str, base_revision: int) -> str:
    payload = f"{policy_version}@{base_revision}|{node.active_count}|{node.total_weight_dec}|" + "|".join(node.sums_dec)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


class ManifoldTreeRedService:
    """Performs order-invariant, chunk-invariant, and shard-invariant tree reduction."""

    def reduce_contributions(
        self,
        contributions: Iterable[VectorContribution],
        *,
        policy_version: str,
        base_revision: int,
        dim: int = FEATURE_COUNT,
    ) -> TreeReductionResult:
        active_items = [
            c for c in contributions
            if c.active and c.weight > 0.0
        ]
        active_items.sort(key=lambda c: c.canonical_key)
        if not active_items:
            zeros = (0.0,) * dim
            root = _zero_node(dim)
            return TreeReductionResult(
                policy_version=policy_version,
                base_revision=base_revision,
                active_count=0,
                total_weight=0.0,
                sum_vector=zeros,
                mean_vector=zeros,
                tree_depth=0,
                leaf_count=0,
                digest=_digest_node(root, policy_version, base_revision),
            )

        leaves: list[TreeNodePayload] = []
        with localcontext() as ctx:
            ctx.prec = 34
            for item in active_items:
                if len(item.values) != dim:
                    raise ValueError(f"expected vector dimension {dim}, got {len(item.values)}")
                w_dec = Decimal(str(item.weight))
                sums = tuple(str(Decimal(str(v))) for v in item.values)
                leaves.append(
                    TreeNodePayload(
                        total_weight_dec=str(w_dec),
                        sums_dec=sums,
                        active_count=1,
                        depth=1,
                    )
                )

        root = _reduce_balanced_tree(leaves, dim)
        with localcontext() as ctx:
            ctx.prec = 34
            total_w = Decimal(root.total_weight_dec)
            sum_vec = tuple(float(Decimal(s)) for s in root.sums_dec)
            mean_vec = (
                tuple(float(Decimal(s) / total_w) for s in root.sums_dec)
                if total_w > 0
                else (0.0,) * dim
            )
        return TreeReductionResult(
            policy_version=policy_version,
            base_revision=base_revision,
            active_count=root.active_count,
            total_weight=float(total_w),
            sum_vector=sum_vec,
            mean_vector=mean_vec,
            tree_depth=root.depth,
            leaf_count=len(leaves),
            digest=_digest_node(root, policy_version, base_revision),
        )

    def reduce_masked_candidates(
        self,
        candidates: Iterable[MaskedCandidate],
        *,
        policy_version: str,
        base_revision: int,
    ) -> TreeReductionResult:
        contribs = [
            VectorContribution(
                canonical_key=cand.canonical_key,
                manifold_shard=cand.manifold_shard,
                values=tuple(cand.sample_weight * cand.active_mask * x for x in cand.norm_features),
                weight=cand.sample_weight * cand.active_mask,
                active=cand.active_mask > 0.0,
            )
            for cand in candidates
        ]
        return self.reduce_contributions(
            contribs,
            policy_version=policy_version,
            base_revision=base_revision,
            dim=FEATURE_COUNT,
        )

    def merge_partial_results(
        self,
        partials: Sequence[Sequence[VectorContribution]],
        *,
        policy_version: str,
        base_revision: int,
        dim: int = FEATURE_COUNT,
    ) -> TreeReductionResult:
        flattened: list[VectorContribution] = []
        for group in partials:
            flattened.extend(group)
        return self.reduce_contributions(
            flattened,
            policy_version=policy_version,
            base_revision=base_revision,
            dim=dim,
        )
