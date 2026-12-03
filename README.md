# FL-IDS v2: poisoning-robust federated intrusion detection on CICIoT2023

A compact, reproducible study of **federated learning (FL) for IoT intrusion
detection under poisoning attacks**. Twenty non-IID clients train an MLP on
CICIoT2023; up to 40 % of them are malicious. The proposed aggregation rule,
**RTA (Reputation-gated Trust-weighted Aggregation)**, is compared with four
standard defences and with a centralized upper bound.

## What is compared

| Group | Methods |
|---|---|
| Upper bound | centralized MLP (same model and training settings, all data in one place) |
| No defence | FedAvg (McMahan et al., 2017) |
| Robust baselines | Trimmed Mean β = 0.2 (Yin et al., 2018), Multi-Krum f = 40 % (Blanchard et al., 2017), FLTrust (Cao et al., NDSS 2021) |
| **Proposed** | **RTA** (+ ablation `proposed_norep` without the reputation loop) |

Attacks (malicious fraction 0.2 and 0.4, spread over the zones): **sign flip**,
**label flip** (attack → Benign), **ALIE** (Baruch et al., 2019), **Min-Max**
(Shejwalkar & Houmansadr, NDSS 2021). Tasks: **8-class** (main) and **binary**
Benign vs Attack.

**Metrics** (all in `report/summary.csv`; the starred ones get their own table):
accuracy*, balanced accuracy, macro precision*, macro recall*, macro-F1*,
weighted F1, MCC*, Cohen's kappa, ROC-AUC* (macro one-vs-rest; binary: Attack
class), PR-AUC, log loss, Brier score, probability RMSE*, detection rate,
false-alarm rate*, attacks classified as Benign, per-class precision / recall /
F1, share of attackers / honest clients excluded, time per round.
R² and RMSE on class labels are not used: classes are categories, not numbers,
so the probability-based Brier score and probability RMSE are reported instead. FL metrics are the mean of the last 5 rounds; tables give the
mean ± 95 % CI over 3 seeds.

## Proposed method: RTA

Per round, for the updates of the clients that are not in quarantine:

1. **Median-norm clipping**: no update may be longer than the round's median norm.
2. **Root trust**: TSᵢ = ReLU(cos(uᵢ, g₀)), with g₀ the update of the server's
   500-row clean root set (FLTrust idea).
3. **Relative, saturating trust weights**: relᵢ = min(1, TSᵢ / median TS);
   aggregate = Σ nᵢ relᵢ uᵢ / Σ nᵢ relᵢ. Updates keep their own length and every
   client at or above the median trust keeps its full FedAvg weight, so honest
   non-IID clients are not down-weighted. FLTrust instead rescales every update to
   ‖g₀‖ and weights by raw cosine, which costs accuracy on clean data.
4. **Reputation and quarantine**: rᵢ ← 0.8 rᵢ + 0.2 relᵢ. A client with rᵢ < 0.3
   is quarantined and does not train. The k-th quarantine lasts 10 · 2^(k−1) rounds,
   so repeat offenders stay out longer, following FLDetector's idea (Zhang et al.,
   KDD 2022) of judging clients over many rounds. Once attackers are out, RTA
   behaves like FedAvg over the honest clients.

## Blockchain layer (branch `v4-blockchain`): `proposed_bc`

RTA gives robustness; the blockchain layer gives **verifiability and accountability**.
It does not change what is learned: `proposed_bc` reaches exactly the same model as
`proposed` (tested).

* **Option 1 – audit record.** Every round the server writes to the `FLAudit` smart
  contract (`contracts/FLAudit.sol`): the Merkle root of the SHA-256 hashes of all client
  updates (ascending client id) and the SHA-256 of the new global model. Updates and
  weights stay off-chain. Anyone holding the data can re-hash it and compare; a client
  can prove its update was aggregated with a Merkle proof (log₂ n hashes).
* **Option 2 – reputation on-chain.** RTA step 4 (reputation EMA, quarantine
  10·2^(k−1) rounds, release at 0.5, ≤ 45 % quarantined) runs inside the contract. The
  server only submits the round's trust scores; it cannot edit a reputation, let a
  quarantined client back in, count a client twice, submit a score > 1, rewrite a past
  round or skip one — the contract reverts all of these.
* **Chain.** In-process Ethereum (web3.py `EthereumTesterProvider` on py-evm): real EVM
  execution and exact gas, no network, no Ether, runs on Colab CPU. Reputation is fixed
  point (10⁻⁶ steps); a float copy of step 4 runs alongside and the share of rounds with
  identical quarantine decisions is reported.
* **Measurements** (`experiments/chain_bench.py`, written to `<results_dir>/chain/`):
  gas / time / calldata per round for 10–200 clients, hashing cost for the real model
  size, fixed-point vs float agreement, 16 tamper and misuse tests, and RTA vs RTA +
  blockchain on real data (grids `bc_fast`, `bc_binary`).
* **Limits.** A single local node measures execution cost, not consensus latency; a
  deployment would use a permissioned chain (e.g. Hyperledger Besu / Fabric) run by
  several organisations, where the same contract logic applies.

```bash
pip install --pre web3==8.0.0 eth-tester==0.14.0b1 py-evm==0.12.1b1 pycryptodome
python experiments/chain_bench.py                        # benchmark + tamper tests (~10 min)
python experiments/run.py --grid bc_fast bc_binary       # RTA vs RTA + blockchain
python experiments/chain_bench.py --fl-only --runs <results_dir>/runs
```

Colab: `notebooks/colab_blockchain.ipynb`. Results: `MyDrive/fl-ids-results/v4/`.

## Design decisions (and why)

| Decision | Reason |
|---|---|
| sign(x)·log1p(\|x\|) before scaling | heavy-tailed features. Centralized sweep on the real sample: acc 0.711 → 0.743 |
| square-root class weights | balanced weights made the MLP flag ~30 % of Benign flows. sqrt: acc 0.743 → 0.793, F1 0.682 → 0.714 |
| MLP [128, 64] | [256, 128] scored the same and was 2× slower |
| class cap 50k (Benign 200k), de-duplicated | balanced, honest test set. The full dataset is mostly DDoS, which inflates accuracy to ~99 % in many papers |
| 30 rounds, mean of last 5 | real-data curves flatten early and oscillate round to round |
| Trimmed Mean β = 0.2, Multi-Krum f = 40 % | each baseline is configured to survive the attacker fractions studied (fair comparison) |
| run id contains the number of rounds | runs with different settings can never be mixed up |

The accuracy ceiling is set by the data: even a Random Forest trained centrally
reaches only ~0.82 accuracy / 0.73 macro-F1 on the 8-class task. DDoS vs DoS and
the slow attacks (Recon, Web, BruteForce) vs Benign overlap in the CICIoT2023
features.

See [ARCHITECTURE.md](ARCHITECTURE.md) for diagrams of the pipeline, the FL round and every method.

## Repository layout

```
configs/default.yaml   every setting
src/data.py            label mapping, class-capped loading + Drive cache, splits, preprocessing
src/partition.py       zone-based Dirichlet non-IID clients (20 clients, 3 zones)
src/model.py           MLP, local training, metrics
src/attacks.py         sign flip, label flip, ALIE, Min-Max; malicious-client selection
src/aggregators.py     FedAvg, Trimmed Mean, Multi-Krum, FLTrust, RTA
src/fl.py              FL simulation + centralized upper bound
src/chain.py           blockchain layer: FLAudit client, proposed_bc (RTA + on-chain reputation)
contracts/             FLAudit.sol smart contract + compiled FLAudit.json
src/report.py          mean ± CI tables, markdown report, plots
experiments/run.py     one CLI for all grids (resumable)
notebooks/colab.ipynb  Colab workflow
tests/                 pytest on synthetic data
```

## Running

Colab: open `notebooks/colab.ipynb` and run the cells in order (CPU runtime).
Estimated Colab CPU time: quick check ~40 min, main grid ~8 h, binary grid ~4.5 h.
All grids are resumable in slices.

```bash
python experiments/run.py --grid smoke --synthetic    # local, ~1 min
python experiments/run.py --grid quick                # 1 seed, 20 rounds
python experiments/run.py --grid main --max-runs 40   # 8-class, 3 seeds (repeat until done)
python experiments/run.py --grid binary --max-runs 40
python experiments/run.py --grid ablation             # RTA with / without reputation
python experiments/run.py --report-only
```

Local setup: `pip install -r requirements.txt`, then `python -m pytest`.

## Results

To be filled in from `report/report.md` after the Colab runs.
