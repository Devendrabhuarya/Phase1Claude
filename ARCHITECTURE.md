# FL-IDS architecture (branch `v3-classwise`)

Poisoning-robust federated intrusion detection on CICIoT2023. 20 non-IID IoT
clients train one MLP; up to 40 % of them are malicious. Seven aggregation rules
are compared under four attacks, on an 8-class and a binary task.

Diagrams are Mermaid (GitHub renders them). Every setting lives in `configs/default.yaml`.

---

## 1. End-to-end pipeline

```mermaid
flowchart LR
    subgraph DATA["Data  (src/data.py)"]
        CSV["CICIoT2023<br/>63 CSV files on Drive"] --> MAP["Label mapping<br/>raw attack labels → 8 classes<br/>(binary: Benign vs Attack)"]
        MAP --> CAP["Class-capped sampling<br/>50k/class, Benign 200k<br/>dedup, inf→NaN"]
        CAP --> CACHE[(".npz cache<br/>on Drive")]
        CACHE --> SPLIT["Stratified split"]
        SPLIT --> TEST["Test set 20 %"]
        SPLIT --> ROOT["Root set<br/>500 clean rows (server)"]
        SPLIT --> POOL["Client pool"]
        POOL --> PRE["signed log1p →<br/>median impute → standard scale<br/>(fitted on pool only)"]
    end

    subgraph PART["Partition  (src/partition.py)"]
        PRE --> ZONES["3 zones, 20 clients<br/>A: DDoS/DoS (7)<br/>B: Recon/Spoofing/BruteForce (7)<br/>C: Mirai/Web (6)<br/>Dirichlet α = 0.5, 30–50 % Benign"]
    end

    subgraph FL["Federated simulation  (src/fl.py)"]
        ZONES --> CLIENTS["Local training<br/>MLP 128-64, SGD, sqrt class weights"]
        ATT["Attacks  (src/attacks.py)<br/>sign flip · label flip · ALIE · Min-Max"] -.poison.-> CLIENTS
        CLIENTS --> AGG["Aggregator  (src/aggregators.py, src/v5.py)"]
        ROOT --> AGG
        AGG --> GLOBAL["Global model"]
        GLOBAL --> CLIENTS
    end

    GLOBAL --> EVAL["Evaluation on test set<br/>acc, macro-F1, MCC, AUC,<br/>false-alarm rate, ...<br/>mean of last 5 rounds"]
    TEST --> EVAL
    PRE --> CENT["Centralized MLP<br/>(upper bound)"]
    CENT --> EVAL
    EVAL --> REP["Report  (src/report.py)<br/>mean ± 95 % CI tables, plots"]
```

---

## 2. One federated round

```mermaid
sequenceDiagram
    autonumber
    participant S as Server
    participant A as Aggregator
    participant H as Honest clients
    participant M as Malicious clients
    participant R as Root set (server)

    S->>A: excluded(round)  — clients in quarantine
    S->>H: global weights w
    S->>M: global weights w
    H->>S: update uᵢ = w' − w (local SGD, 2 epochs)
    M->>S: poisoned update<br/>(label flip: trained on flipped labels;<br/>sign flip / ALIE / Min-Max: crafted vector)
    S->>A: aggregate(U, active ids, ctx)
    A->>R: root_update()  (lazy, only if the rule needs it)
    R-->>A: g₀
    A-->>S: aggregated update Δ, info (scores, quarantine)
    S->>S: w ← w + Δ ; evaluate on test set
```

---

## 3. Methods compared

| Method | Key idea | Uses root set g₀ | Client memory |
|---|---|---|---|
| Centralized | all data in one place (upper bound) | – | – |
| FedAvg | sample-weighted mean | no | no |
| Trimmed Mean | drop top/bottom 20 % per coordinate | no | no |
| Multi-Krum | keep the n−f updates closest to their neighbours (f = 40 %) | no | no |
| FLTrust | ReLU(cos(uᵢ, g₀)) weights, updates rescaled to ‖g₀‖ | yes | no |
| V5 (earlier proposal) | ABAC + cohorts + Multi-Krum + FLTrust + reputation + ledger | yes | yes |
| **RTA (proposed)** | relative, saturating root trust + reputation quarantine | yes | yes |
| CW-RTA (variant) | RTA with per-class trust on the output layer | yes | yes |
| RTA + blockchain | RTA; reputation and quarantine in a smart contract, audit record per round | yes | yes (on-chain) |

---

## 4. Proposed method: RTA (`Proposed` in `src/aggregators.py`)

```mermaid
flowchart TD
    IN["Updates of non-quarantined clients<br/>u₁ … uₙ"] --> CLIP["1. Median-norm clipping<br/>‖uᵢ‖ ≤ median ‖u‖"]
    CLIP --> TS["2. Root trust<br/>TSᵢ = ReLU(cos(uᵢ, g₀))"]
    G0["g₀ = update trained on<br/>500-row root set"] --> TS
    TS --> REL["3. Relative, saturating weight<br/>relᵢ = min(1, TSᵢ / median TS)"]
    REL --> CHK{"Σ relᵢ > 0 ?"}
    CHK -- no --> FB["Apply g₀"]
    CHK -- yes --> AGG["Aggregate<br/>Σ nᵢ·relᵢ·uᵢ / Σ nᵢ·relᵢ<br/>(nᵢ capped at 2× median)"]
    AGG --> REPU
    FB --> REPU["4. Reputation EMA<br/>rᵢ ← 0.8 rᵢ + 0.2 relᵢ"]
    REPU --> Q{"rᵢ < 0.3 ?"}
    Q -- yes --> QU["Quarantine<br/>k-th time: 10·2^(k−1) rounds<br/>(at most 40 % of clients)"]
    Q -- no --> OUT["Δ to global model"]
    QU --> OUT
    QU -. "released at r = 0.5" .-> IN
```

Why it keeps clean accuracy: every client at or above the median trust keeps its
full FedAvg weight and its own update length, so honest non-IID clients are not
down-weighted (FLTrust rescales and weights every update, which costs accuracy).

### CW-RTA (`ClassWiseRTA`)

```mermaid
flowchart LR
    U["Clipped updates"] --> BODY["Body trust bᵢ<br/>cos on all layers<br/>except output"]
    U --> ROWS["Per-class trust sᵢc<br/>cos of each output row<br/>(weights + bias) with g₀"]
    ROWS --> MIX["Class-mixed trust<br/>Σc aᵢc·sᵢc<br/>(aᵢc = share of change in class c)"]
    BODY --> MIN["TSᵢ = min(bᵢ, mixed)"]
    MIX --> MIN
    MIN --> RTA["RTA weights + reputation<br/>(same as RTA)"]
    ROWS --> ROW["Output row c aggregated with<br/>weight nᵢ·relᵢ·rel(sᵢc)"]
    RTA --> OUT["Δ"]
    ROW --> OUT
```

### V5 (`src/v5.py`, earlier proposal, ported for a fair comparison)

```mermaid
flowchart LR
    J["Join requests<br/>+ 4 unauthorized per round"] --> ABAC["ABAC admission<br/>registered ∧ firmware ok ∧ fresh<br/>∧ reputation ≥ τ ∧ not quarantined"]
    ABAC --> CL["Median-norm clipping"]
    CL --> CO["Cohorts<br/>cosine clustering of final layer<br/>K ∈ {2,3} by silhouette"]
    CO --> MK["Per cohort:<br/>Multi-Krum → FLTrust"]
    MK --> X["Drop cohorts with cos(·, g₀) ≤ 0<br/>trust weights, cap 50 %"]
    X --> RP["Reputation + quarantine<br/>(5 rounds, grace 3)"]
    RP --> LED[("Hash-chain ledger<br/>SHA-256 + Merkle root")]
```

### RTA + blockchain (`proposed_bc`, `src/chain.py` + `contracts/FLAudit.sol`)

```mermaid
flowchart TD
    subgraph OFF["Off-chain (server + clients)"]
        U["Client updates"] --> H["SHA-256 per update"]
        H --> MR["Merkle root"]
        U --> RTA["RTA steps 1-3<br/>clip, root trust, relative weights"]
        RTA --> GM["New global model"]
        GM --> MH["SHA-256 of model"]
        RTA --> SC["Trust scores"]
    end
    subgraph ON["On-chain: FLAudit smart contract"]
        B["beginRound(r)<br/>release finished quarantines"] --> EX["excludedMask()<br/>who may train"]
        C["commitRound(r, ids, scores,<br/>updatesRoot, modelHash)"] --> CHK{"valid?<br/>server only, round open,<br/>ids ascending, not quarantined,<br/>score ≤ 1"}
        CHK -- no --> REV["revert"]
        CHK -- yes --> REP["Reputation EMA +<br/>escalating quarantine<br/>(RTA step 4)"]
        CHK -- yes --> REC[("Round record<br/>updatesRoot, modelHash")]
    end
    EX --> U
    SC --> C
    MR --> C
    MH --> C
    REC -. "re-hash + compare<br/>Merkle proof per client" .-> V["Auditor / client"]
```

---

## 5. Experiment runner

```mermaid
flowchart LR
    CLI["experiments/run.py<br/>--grid fast_all / fast_binary / main / binary / cw_*"] --> GRID["grid_specs()<br/>task × method × attack × fraction × seed × rounds"]
    GRID --> RID["run id<br/>binary__proposed__alie__f0.4__s0__r10"]
    RID --> DONE{"summary.json<br/>exists?"}
    DONE -- yes --> SKIP["skip (resumable)"]
    DONE -- no --> RUN["run_federated() /<br/>run_centralized()"]
    RUN --> FILES[("runs/&lt;id&gt;/<br/>rounds.csv + summary.json")]
    FILES --> REPORT["write_report()"]
    SKIP --> REPORT
    REPORT --> OUTS["report/<br/>overview_*.csv<br/>table_&lt;task&gt;_&lt;metric&gt;.csv<br/>report.md + plots"]
    FILES --> TP["experiments/thesis_plots.py<br/>→ figures/"]
```

| Grid | Task | Methods | Seeds | Rounds | Attacks @ fraction | Runs |
|---|---|---|---|---|---|---|
| `fast_all` | 8-class | all 7 | 1 | 10 | 4 @ 0.4 | 36 |
| `fast_binary` | binary | all 7 | 1 | 10 | 4 @ 0.4 | 36 |
| `main` | 8-class | FedAvg, TM, MK, FLTrust, RTA | 3 | 30 | 4 @ 0.2, 0.4 | 138 |
| `binary` | binary | same | 3 | 30 | 4 @ 0.4 | 78 |
| `cw_*` | both | CW-RTA only | 1–3 | 10 | 4 @ 0.2 / 0.4 | — |

---

## 6. Code map

```mermaid
flowchart TD
    run["experiments/run.py"] --> utils["src/utils.py<br/>config, seeds, I/O"]
    run --> data["src/data.py"]
    run --> part["src/partition.py"]
    run --> fl["src/fl.py"]
    run --> report["src/report.py"]
    data --> syn["src/synthetic.py<br/>(tests / --synthetic)"]
    fl --> model["src/model.py<br/>MLP, train_local, metrics"]
    fl --> attacks["src/attacks.py"]
    fl --> aggs["src/aggregators.py<br/>FedAvg, TM, MK, FLTrust,<br/>RTA, CW-RTA"]
    aggs -. "method = v5" .-> v5["src/v5.py<br/>V5 + ledger"]
    cfg[("configs/default.yaml")] --> utils
```
