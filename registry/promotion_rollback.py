#!/usr/bin/env python3
"""Automated Model Registry Promotion & Instant Rollback Controller."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from registry.storage_backend import ModelRegistryStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Model Registry Promotion & Rollback")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("active_model_manifest.json"),
        help="Path to registry manifest JSON",
    )
    sub = parser.add_subparsers(dest="action", required=True)

    reg = sub.add_parser("register")
    reg.add_argument("--model-id", required=True)
    reg.add_argument("--version", required=True)
    reg.add_argument("--artifact", type=Path, required=True)
    reg.add_argument("--metrics", type=Path, required=True)

    prom = sub.add_parser("promote")
    prom.add_argument("--model-id", required=True)
    prom.add_argument("--version", required=True)

    rb = sub.add_parser("rollback")
    rb.add_argument("--model-id", required=True)
    rb.add_argument("--reason", default="manual_or_canary_regression")

    sub.add_parser("status")

    args = parser.parse_args()
    store = ModelRegistryStore(args.manifest)

    if args.action == "register":
        metrics = json.loads(args.metrics.read_text(encoding="utf-8"))
        state = store.register_candidate(args.model_id, args.version, args.artifact, metrics)
        print(f"[registry] Registered candidate {args.model_id}:{args.version}")
    elif args.action == "promote":
        state = store.promote(args.model_id, args.version)
        print(f"[registry] Promoted {args.model_id}:{args.version} -> PRODUCTION")
    elif args.action == "rollback":
        state = store.rollback(args.model_id, reason=args.reason)
        print(f"[registry] Rolled back {args.model_id} -> {state['active_version']}")
    elif args.action == "status":
        state = store.load()
        print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
