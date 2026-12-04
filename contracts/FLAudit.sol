// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title FLAudit: on-chain audit log + reputation/quarantine for RTA
/// @notice Option 1: one record per FL round (Merkle root of the client-update hashes,
///         hash of the new global model). Option 2: RTA step 4 (reputation EMA and
///         escalating quarantine) runs here, so the server cannot change a client's
///         reputation or quarantine on its own. Model weights never go on-chain.
///         Fixed point: every score / reputation is an integer in [0, SCALE].
///         useRep = false (log-only mode): any aggregation method; the round record and the
///         submitted per-client scores are kept, but no reputation / quarantine is applied.
contract FLAudit {
    uint256 public constant SCALE = 1e6;

    address public immutable server;
    uint256 public immutable nClients;
    uint256 public immutable beta;          // EMA weight of the old reputation (scaled)
    uint256 public immutable tau;           // quarantine threshold (scaled)
    uint256 public immutable releaseValue;  // reputation after release (scaled)
    uint256 public immutable qRounds;       // k-th quarantine lasts qRounds * 2^(k-1)
    uint256 public immutable maxQ;          // at most maxQ clients quarantined at once
    bool public immutable useRep;           // false = audit log only (no reputation rule)

    uint256[] public rep;
    uint256[] public qUntil;                // 0 = active, else last quarantined round
    uint256[] public offences;
    uint256 public nQuarantined;
    uint256 public lastRound;               // last committed round
    uint256 public openRound;               // round started by beginRound

    struct RoundRecord {
        bytes32 updatesRoot;                // Merkle root of SHA-256(update_i), ids ascending
        bytes32 modelHash;                  // SHA-256 of the new global weights
        uint64 nUpdates;
        uint64 timestamp;
    }
    mapping(uint256 => RoundRecord) public rounds;

    event RoundStarted(uint256 indexed round, uint256 released);
    event Released(uint256 indexed round, uint256 indexed client);
    event Quarantined(uint256 indexed round, uint256 indexed client, uint256 untilRound);
    event RoundCommitted(uint256 indexed round, bytes32 updatesRoot, bytes32 modelHash);

    modifier onlyServer() {
        require(msg.sender == server, "only server");
        _;
    }

    constructor(uint256 n, uint256 repInit, uint256 beta_, uint256 tau_, uint256 release_,
                uint256 qRounds_, uint256 maxQ_, bool useRep_) {
        require(beta_ <= SCALE && tau_ <= SCALE && release_ <= SCALE && repInit <= SCALE, "scale");
        server = msg.sender;
        nClients = n;
        beta = beta_;
        tau = tau_;
        releaseValue = release_;
        qRounds = qRounds_;
        maxQ = maxQ_;
        useRep = useRep_;
        for (uint256 i = 0; i < n; i++) {
            rep.push(repInit);
            qUntil.push(0);
            offences.push(0);
        }
    }

    /// Start round r: release every client whose quarantine ended before r.
    function beginRound(uint256 r) external onlyServer {
        require(r == lastRound + 1 && openRound == lastRound, "round order");
        openRound = r;
        uint256 released = 0;
        for (uint256 i = 0; i < nClients; i++) {
            if (qUntil[i] != 0 && qUntil[i] < r) {
                qUntil[i] = 0;
                rep[i] = releaseValue;
                nQuarantined--;
                released++;
                emit Released(r, i);
            }
        }
        emit RoundStarted(r, released);
    }

    /// Clients that must not train in the open round.
    function excludedMask() external view returns (bool[] memory mask) {
        mask = new bool[](nClients);
        for (uint256 i = 0; i < nClients; i++) mask[i] = qUntil[i] != 0;
    }

    function reputations() external view returns (uint256[] memory) {
        return rep;
    }

    /// Close round r: store the audit record, update reputations from this round's
    /// trust scores and quarantine the lowest clients below tau (RTA step 4).
    /// ids must be the active clients in ascending order (no duplicates, none quarantined).
    function commitRound(uint256 r, uint256[] calldata ids, uint256[] calldata scores,
                         bytes32 updatesRoot, bytes32 modelHash) external onlyServer {
        require(r == openRound && r == lastRound + 1, "round not open");
        require(ids.length == scores.length, "length");
        uint256[] memory below = new uint256[](ids.length);
        uint256 nb = 0;
        for (uint256 k = 0; k < ids.length; k++) {
            uint256 id = ids[k];
            require(id < nClients, "unknown client");
            require(k == 0 || id > ids[k - 1], "ids not ascending");
            require(qUntil[id] == 0, "client quarantined");
            require(scores[k] <= SCALE, "score > 1");
            if (!useRep) continue;
            rep[id] = (beta * rep[id] + (SCALE - beta) * scores[k]) / SCALE;
            if (rep[id] < tau) below[nb++] = id;
        }
        // stable insertion sort by reputation, lowest first (same order as the Python RTA)
        for (uint256 j = 1; j < nb; j++) {
            uint256 c = below[j];
            uint256 i = j;
            while (i > 0 && rep[below[i - 1]] > rep[c]) {
                below[i] = below[i - 1];
                i--;
            }
            below[i] = c;
        }
        uint256 free = maxQ > nQuarantined ? maxQ - nQuarantined : 0;
        for (uint256 j = 0; j < nb; j++) {
            uint256 c = below[j];
            if (j < free) {
                offences[c] += 1;
                qUntil[c] = r + qRounds * (2 ** (offences[c] - 1));
                nQuarantined++;
                emit Quarantined(r, c, qUntil[c]);
            } else {
                rep[c] = tau;                    // no free slot: hold at tau
            }
        }
        rounds[r] = RoundRecord(updatesRoot, modelHash, uint64(ids.length), uint64(block.timestamp));
        lastRound = r;
        emit RoundCommitted(r, updatesRoot, modelHash);
    }
}
