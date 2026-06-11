#!/usr/bin/env python3
from pathlib import Path
import sys

REQUIRED = [
    'README.md',
    'PROJECT_SPEC.md',
    'IMPLEMENTATION_CONTRACT.md',
    'schemas/postgres_schema.sql',
    'schemas/neo4j_constraints.cypher',
    'schemas/qdrant_collection_schema.json',
    'schemas/chunk_contracts.yaml',
    'langflow/component_io_contracts.yaml',
    'tests/TEST_SPEC.md',
]

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('.')
missing = [p for p in REQUIRED if not (root / p).exists()]
if missing:
    print('Missing required spec files:')
    for p in missing:
        print(f'- {p}')
    sys.exit(1)
print('Spec structure OK')
