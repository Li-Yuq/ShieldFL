"""Small demo for the lightweight blockchain-enabled FL audit layer.

Run:
    python blockchain_demo.py

This does not download datasets. It creates synthetic client updates, hashes them,
updates client reputations, applies reputation-weighted FedSGD, and writes a
verifiable ledger under blockchain_logs/.
"""

import torch
import torch.nn as nn

import aggregation
import attack
from blockchain import LightweightBlockchain, hash_model_state


def main() -> None:
    torch.manual_seed(7)
    num_clients = 5
    model = nn.Linear(4, 2)
    base_weights = torch.ones(num_clients) / num_clients

    blockchain = LightweightBlockchain(
        num_clients=num_clients,
        output_dir="blockchain_logs",
        experiment_name="demo",
    )

    for round_id in range(3):
        grad_list = []
        for client_id in range(num_clients):
            update = [torch.randn_like(param) * 0.01 for param in model.parameters()]
            # Simulate one obviously abnormal client update for audit visibility.
            if client_id == 0:
                update = [tensor + 0.5 for tensor in update]
            grad_list.append(update)

        records = blockchain.audit_updates(
            round_id=round_id,
            updates=grad_list,
            client_ids=list(range(num_clients)),
            expected_byzantine=1,
        )
        adjusted_weights = blockchain.reputation_weights(base_weights)
        aggregation.FEDSGD(torch.device("cpu"), attack.benign, 0.1, grad_list, model, 0, adjusted_weights)
        blockchain.add_block(
            round_id=round_id,
            records=records,
            global_model_hash=hash_model_state(model),
            metadata={"aggregation": "fedsgd", "reputation_weighting": True},
        )

    path = blockchain.save()
    print(f"Ledger saved to: {path}")
    print(f"Chain valid: {blockchain.verify_chain()}")
    print("Final reputations:")
    for client_id, reputation in sorted(blockchain.reputations.items()):
        print(f"  client_{client_id}: {reputation:.4f}")


if __name__ == "__main__":
    main()
