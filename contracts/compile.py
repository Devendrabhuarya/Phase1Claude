"""Compile FLAudit.sol into FLAudit.json (ABI + bytecode).

The compiled JSON is committed, so Colab and the tests never need the Solidity
compiler. Re-run only after changing the contract:

    pip install py-solc-x
    python contracts/compile.py
"""

from __future__ import annotations

import json
from pathlib import Path

import solcx

SOLC = "0.8.28"
EVM = "cancun"
HERE = Path(__file__).resolve().parent


def main() -> None:
    if SOLC not in [str(v) for v in solcx.get_installed_solc_versions()]:
        solcx.install_solc(SOLC)
    src = (HERE / "FLAudit.sol").read_text(encoding="utf-8")
    out = solcx.compile_standard({
        "language": "Solidity",
        "sources": {"FLAudit.sol": {"content": src}},
        "settings": {"optimizer": {"enabled": True, "runs": 200}, "evmVersion": EVM,
                     "outputSelection": {"*": {"*": ["abi", "evm.bytecode.object"]}}},
    }, solc_version=SOLC)
    c = out["contracts"]["FLAudit.sol"]["FLAudit"]
    art = {"contract": "FLAudit", "solc": SOLC, "evm": EVM, "optimizer_runs": 200,
           "abi": c["abi"], "bytecode": "0x" + c["evm"]["bytecode"]["object"]}
    (HERE / "FLAudit.json").write_text(json.dumps(art, indent=1), encoding="utf-8")
    print(f"FLAudit.json written ({len(art['bytecode']) // 2 - 1} bytes of bytecode)")


if __name__ == "__main__":
    main()
