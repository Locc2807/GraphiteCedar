"""CLI: retry partial/failed ingestion runs from their stored raw artifacts.

Usage: python -m ingestion.reconcile [--status partial,failed] [--limit N]
Exit code is 1 if any run is still not ``succeeded`` afterwards.
"""
from __future__ import annotations

import argparse

from app.api import build_ingestion_service
from config.config import get_settings
from ingestion.service import RECONCILABLE_STATUSES, STATUS_SUCCEEDED


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status", default=",".join(RECONCILABLE_STATUSES))
    parser.add_argument("--limit", type=int, default=100)
    args = parser.parse_args(argv)

    statuses = tuple(s.strip() for s in args.status.split(",") if s.strip())
    service = build_ingestion_service(get_settings())
    results = service.reconcile_pending(statuses=statuses, limit=args.limit)

    unresolved = 0
    for r in results:
        ok = r.get("status") == STATUS_SUCCEEDED
        unresolved += 0 if ok else 1
        detail = "" if ok else f" ({r.get('error') or ', '.join(r.get('failed_steps', []))})"
        print(f"{r.get('ingestion_run_ref_code')}: {r.get('status')}{detail}")
    print(f"Reconciled {len(results)} runs, {unresolved} still unresolved")
    return 1 if unresolved else 0


if __name__ == "__main__":
    raise SystemExit(main())
