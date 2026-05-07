# Blockchain-Enabled Byzantine-Robust Federated Learning Experiments

This repository contains Python code for running federated learning experiments with Byzantine attacks, robust aggregation strategies, and an optional lightweight blockchain audit layer.

The federated learning core includes FLAIR, FedSGD, Krum, Trimmed Mean, Median, FABA, FoolsGold, FLTrust, and ShieldFL-style clustering. The blockchain layer is a local simulation designed for course reports, papers, and reproducible demonstrations: it records client update hashes, global model hashes, block-to-block hash links, and client reputation scores without requiring Ethereum, Fabric, Ganache, Solidity, or any external blockchain service.

## What "blockchain-enabled" means in this project

The implementation adds a blockchain-style audit and reputation layer around the federated learning workflow:

```text
client local training
→ generate model update
→ compute update hash
→ audit update anomaly score
→ update client reputation
→ write round block to chained ledger
→ perform robust aggregation
→ compute global model hash
→ save verifiable ledger
```

This is a lightweight simulated blockchain. It provides tamper-evident local records through SHA-256 block hashes and previous-hash links. It is not a production blockchain network and does not implement distributed consensus, gas, mining, or smart-contract deployment.

## Repository structure

```text
.
├── aggregation.py          # Aggregation rules
├── attack.py               # Byzantine attack implementations
├── blockchain.py           # Lightweight blockchain ledger and reputation manager
├── blockchain_demo.py      # Dataset-free demo for the blockchain audit layer
├── cifar10.py              # Standalone CIFAR-10 CNN training script
├── cnn.py                  # Simple CNN model
├── main.py                 # Main federated learning experiment entrypoint
├── resnet18.py             # Alternative ResNet-18 implementation
├── requirements.txt        # Runtime dependencies
└── .gitignore              # Files excluded from Git
```

## Environment setup

Python 3.9-3.12 is recommended. PyTorch and torchvision should be installed as a compatible pair for your CPU/CUDA environment.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

If your machine has CUDA, install the PyTorch build that matches your CUDA version before or instead of the generic `torch` / `torchvision` lines in `requirements.txt`.

## Quick checks before running experiments

```bash
python -m py_compile *.py
```

A lightweight aggregation smoke test can be run with:

```bash
python - <<'PY'
import torch
import torch.nn as nn
import aggregation, attack

net = nn.Linear(3, 2)
grad_list = [[torch.randn_like(p) * 0.01 for p in net.parameters()] for _ in range(4)]
wts = torch.ones(4) / 4
aggregation.FEDSGD(torch.device('cpu'), attack.benign, 0.1, grad_list, net, 0, wts)
print('smoke test passed')
PY
```

Run the blockchain audit demo without downloading any dataset:

```bash
python blockchain_demo.py
```

The demo writes a verifiable ledger to `blockchain_logs/demo_ledger.json` and appends round blocks to `blockchain_logs/demo_blocks.jsonl`.

## Run examples

### Federated learning experiment

```bash
python main.py \
  --dataset cifar10 \
  --net cnn \
  --aggregation fedsgd \
  --byz_type benign \
  --nworkers 10 \
  --nbyz 0 \
  --nepochs 5 \
  --gpu -1
```

Use `--gpu -1` for CPU. Use `--gpu 0`, `--gpu 1`, etc. for CUDA devices.

### Federated learning with lightweight blockchain audit

```bash
python main.py \
  --dataset cifar10 \
  --net cnn \
  --aggregation fedsgd \
  --byz_type full_trim \
  --nworkers 10 \
  --nbyz 2 \
  --nepochs 5 \
  --gpu -1 \
  --enable-blockchain
```

This enables per-round ledger records. Each block contains:

- `previous_hash`: hash pointer to the previous block;
- `records`: client update hashes, update norms, anomaly scores, suspected-client flags, and reputation changes;
- `global_model_hash`: SHA-256 hash of the aggregated global model state;
- `reputation_snapshot`: all client reputation scores after the round;
- `block_hash`: hash of the current block payload.

### Reputation-weighted FedSGD

For FedSGD, the blockchain reputation layer can also reweight aggregation weights:

```bash
python main.py \
  --dataset cifar10 \
  --net cnn \
  --aggregation fedsgd \
  --byz_type full_trim \
  --nworkers 10 \
  --nbyz 2 \
  --nepochs 5 \
  --gpu -1 \
  --enable-blockchain \
  --blockchain-reputation-weighting
```

The reweighting rule multiplies the original data-size weight by the client's current reputation score and then normalizes the result. This keeps the original FedSGD logic while allowing repeated suspicious updates to have less influence.

### CIFAR-10 standalone CNN training

```bash
python cifar10.py --epochs 10 --batch-size 128 --outf ./model/
```

## Blockchain ledger outputs

When `--enable-blockchain` is used, outputs are saved under `blockchain_logs/` by default:

```text
blockchain_logs/
├── <experiment>_blocks.jsonl   # one JSON block per line for streaming inspection
└── <experiment>_ledger.json    # full chain, final reputations, and validity flag
```

The ledger can be checked by calling `LightweightBlockchain.verify_chain()`. The final JSON file also stores a top-level `valid` field.

## Datasets

The scripts download MNIST, CIFAR-10, and CIFAR-100 automatically through torchvision. Tiny ImageNet should be placed at:

```text
data/tiny-imagenet-200/
```

with the standard Tiny ImageNet layout, including `wnids.txt`, `train/`, and `val/`.

## Notes on vendor aggregation options

Some aggregation names ending in `_lib` originally depended on vendor-only or external implementations that are not included here. In `main.py`, these options are mapped to built-in fallback aggregators so the project remains runnable without private dependencies.

Current fallback mapping:

| Requested option | Fallback |
|---|---|
| `krum_lib` | `krum` |
| `tm_lib` | `trim` |
| `med_krum_lib` | `median` |
| `bulyan_lib` | `trim` |
| `rfa_lib`, `sign_lib`, `cc_lib`, `cm_lib`, `lasa_lib`, `signguard_lib`, `flame_lib`, `dnc_lib`, `fedseca_lib` | `fedsgd` |

## Outputs

Experiment logs and generated model/checkpoint files are intentionally ignored by Git. By default, experiment CSV logs are saved under `logs/`, blockchain ledgers are saved under `blockchain_logs/`, while NumPy arrays and model weights are saved using the experiment prefix from `--exp` or the default generated prefix.

## GitHub upload

```bash
git init
git add .
git commit -m "Initial release of blockchain-enabled robust federated learning code"
git branch -M main
git remote add origin <your-repo-url>
git push -u origin main
```
