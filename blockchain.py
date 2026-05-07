"""Lightweight blockchain audit layer for federated learning experiments.

This module intentionally implements an in-process, dependency-free blockchain
simulation. It is designed for course projects and reproducible experiments,
not for production consensus or deployment on a public/permissioned chain.

The ledger records:
- hashes of client model updates,
- anomaly/audit scores for each client update,
- client reputation scores after each round,
- the hash of the aggregated global model.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence

import torch


@dataclass
class Block:
    """A single block in the lightweight federated-learning ledger."""

    index: int
    timestamp: float
    round_id: int
    previous_hash: str
    records: List[Dict[str, Any]]
    global_model_hash: str
    reputation_snapshot: Dict[str, float]
    metadata: Dict[str, Any]
    nonce: int = 0
    block_hash: str = ""

    def payload(self, include_hash: bool = False) -> Dict[str, Any]:
        data = asdict(self)
        if not include_hash:
            data.pop("block_hash", None)
        return data

    def compute_hash(self) -> str:
        serialized = json.dumps(self.payload(include_hash=False), sort_keys=True).encode("utf-8")
        return hashlib.sha256(serialized).hexdigest()


class LightweightBlockchain:
    """A compact blockchain-style ledger plus client reputation manager.

    The chain links blocks by hash and can be verified locally. Client reputation
    is updated from robust anomaly scores computed on model-update vectors.
    """

    def __init__(
        self,
        num_clients: int,
        output_dir: str = "blockchain_logs",
        experiment_name: str = "experiment",
        initial_reputation: float = 1.0,
        reward: float = 0.02,
        penalty: float = 0.20,
        min_reputation: float = 0.05,
        max_reputation: float = 2.0,
        anomaly_threshold: float = 3.5,
    ) -> None:
        self.num_clients = int(num_clients)
        self.output_dir = output_dir
        self.experiment_name = _safe_name(experiment_name)
        self.reward = float(reward)
        self.penalty = float(penalty)
        self.min_reputation = float(min_reputation)
        self.max_reputation = float(max_reputation)
        self.anomaly_threshold = float(anomaly_threshold)
        self.reputations: Dict[int, float] = {i: float(initial_reputation) for i in range(self.num_clients)}
        self.chain: List[Block] = []
        os.makedirs(self.output_dir, exist_ok=True)
        self._create_genesis_block()

    @property
    def json_path(self) -> str:
        return os.path.join(self.output_dir, f"{self.experiment_name}_ledger.json")

    @property
    def jsonl_path(self) -> str:
        return os.path.join(self.output_dir, f"{self.experiment_name}_blocks.jsonl")

    def _create_genesis_block(self) -> None:
        genesis = Block(
            index=0,
            timestamp=time.time(),
            round_id=-1,
            previous_hash="0" * 64,
            records=[],
            global_model_hash="genesis",
            reputation_snapshot={str(k): v for k, v in self.reputations.items()},
            metadata={"type": "genesis", "description": "Lightweight FL audit ledger genesis block"},
        )
        genesis.block_hash = genesis.compute_hash()
        self.chain.append(genesis)

    def audit_updates(
        self,
        round_id: int,
        updates: Sequence[Any],
        client_ids: Optional[Sequence[int]] = None,
        expected_byzantine: int = 0,
    ) -> List[Dict[str, Any]]:
        """Hash client updates and update reputation from robust anomaly scores.

        Args:
            round_id: Federated-learning round index.
            updates: Per-client updates. Each update can be a flat tensor or a
                sequence of tensors from model parameters.
            client_ids: Original client IDs corresponding to ``updates``.
            expected_byzantine: If positive, the top-k anomalous clients are
                marked as suspected. If zero, only scores above the robust
                threshold are marked as suspected.
        """
        if client_ids is None:
            client_ids = list(range(len(updates)))
        if len(client_ids) != len(updates):
            raise ValueError("client_ids and updates must have the same length")
        if len(updates) == 0:
            return []

        vectors = [_flatten_update(update) for update in updates]
        stacked = torch.stack(vectors)
        center = torch.median(stacked, dim=0).values
        distances = torch.norm(stacked - center, dim=1)
        median_distance = torch.median(distances)
        mad = torch.median(torch.abs(distances - median_distance)).clamp_min(1e-12)
        robust_scores = (0.6745 * torch.abs(distances - median_distance) / mad).detach().cpu()

        suspected_positions = set()
        k = min(max(int(expected_byzantine), 0), len(updates))
        if k > 0:
            suspected_positions.update(torch.topk(robust_scores, k=k).indices.tolist())
        else:
            suspected_positions.update(torch.where(robust_scores > self.anomaly_threshold)[0].tolist())

        records: List[Dict[str, Any]] = []
        for position, (client_id, update, vector) in enumerate(zip(client_ids, updates, vectors)):
            client_id = int(client_id)
            suspected = position in suspected_positions
            old_rep = self.reputations.get(client_id, 1.0)
            if suspected:
                new_rep = max(self.min_reputation, old_rep * (1.0 - self.penalty))
            else:
                new_rep = min(self.max_reputation, old_rep + self.reward)
            self.reputations[client_id] = float(new_rep)

            records.append(
                {
                    "round_id": int(round_id),
                    "client_id": client_id,
                    "update_hash": hash_update(update),
                    "update_norm": float(torch.norm(vector).item()),
                    "distance_to_median": float(distances[position].item()),
                    "anomaly_score": float(robust_scores[position].item()),
                    "suspected": bool(suspected),
                    "reputation_before": float(old_rep),
                    "reputation_after": float(new_rep),
                }
            )
        return records

    def reputation_weights(self, base_weights: torch.Tensor, client_ids: Optional[Sequence[int]] = None) -> torch.Tensor:
        """Return normalized aggregation weights adjusted by client reputation."""
        if client_ids is None:
            client_ids = list(range(len(base_weights)))
        reps = torch.tensor(
            [self.reputations.get(int(client_id), 1.0) for client_id in client_ids],
            dtype=base_weights.dtype,
            device=base_weights.device,
        )
        adjusted = base_weights * reps
        denom = torch.sum(adjusted).clamp_min(1e-12)
        return adjusted / denom

    def add_block(
        self,
        round_id: int,
        records: List[Dict[str, Any]],
        global_model_hash: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Block:
        """Append one round block to the ledger and persist it as JSONL."""
        block = Block(
            index=len(self.chain),
            timestamp=time.time(),
            round_id=int(round_id),
            previous_hash=self.chain[-1].block_hash,
            records=records,
            global_model_hash=global_model_hash,
            reputation_snapshot={str(k): float(v) for k, v in sorted(self.reputations.items())},
            metadata=metadata or {},
        )
        block.block_hash = block.compute_hash()
        self.chain.append(block)
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(block.payload(include_hash=True), sort_keys=True) + "\n")
        return block

    def verify_chain(self) -> bool:
        """Verify block hashes and previous-hash links."""
        for i, block in enumerate(self.chain):
            if block.compute_hash() != block.block_hash:
                return False
            if i == 0:
                if block.previous_hash != "0" * 64:
                    return False
            elif block.previous_hash != self.chain[i - 1].block_hash:
                return False
        return True

    def save(self) -> str:
        """Persist the whole chain as JSON and return the output path."""
        payload = {
            "valid": self.verify_chain(),
            "num_blocks": len(self.chain),
            "final_reputations": {str(k): float(v) for k, v in sorted(self.reputations.items())},
            "blocks": [block.payload(include_hash=True) for block in self.chain],
        }
        with open(self.json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
        return self.json_path


def hash_update(update: Any) -> str:
    """Return a deterministic SHA-256 hash for a model update."""
    hasher = hashlib.sha256()
    if isinstance(update, torch.Tensor):
        _hash_tensor(hasher, update)
    else:
        for tensor in update:
            _hash_tensor(hasher, tensor)
    return hasher.hexdigest()


def hash_model_state(model_or_state: Any) -> str:
    """Return a deterministic SHA-256 hash for a PyTorch model/state dict."""
    state = model_or_state.state_dict() if hasattr(model_or_state, "state_dict") else model_or_state
    hasher = hashlib.sha256()
    for key in sorted(state.keys()):
        hasher.update(str(key).encode("utf-8"))
        _hash_tensor(hasher, state[key])
    return hasher.hexdigest()


def _flatten_update(update: Any) -> torch.Tensor:
    if isinstance(update, torch.Tensor):
        return update.detach().reshape(-1).cpu().float()
    tensors = [tensor.detach().reshape(-1).cpu().float() for tensor in update]
    if not tensors:
        return torch.zeros(1)
    return torch.cat(tensors)


def _hash_tensor(hasher: "hashlib._Hash", tensor: torch.Tensor) -> None:
    detached = tensor.detach().contiguous().cpu()
    hasher.update(str(tuple(detached.shape)).encode("utf-8"))
    hasher.update(str(detached.dtype).encode("utf-8"))
    hasher.update(detached.numpy().tobytes())


def _safe_name(value: str) -> str:
    value = os.path.basename(str(value)) or "experiment"
    keep = []
    for char in value:
        if char.isalnum() or char in {"-", "_", "."}:
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep).strip("._") or "experiment"
