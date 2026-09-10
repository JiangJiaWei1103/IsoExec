#!/usr/bin/env python3
"""Add job-scoped Ray namespaces to the pinned TransferQueue installation.

Upstream 434f8c4 hardcodes one cluster-global controller and storage actor. One
job exiting kills that controller and strands other jobs' ZMQ clients. Preserve
its default while allowing each launch to select TRANSFER_QUEUE_RAY_NAMESPACE.
Only the two exact audited source files can be patched; unrelated revisions fail.
"""

import hashlib
import importlib.metadata
import json
from pathlib import Path

SOURCES = {
    "interface.py": "976bd1714334cbb7776ecac3881918a899976bfaf5c9e6761c98a894ed2b2e76",
    "storage/clients/ray_storage_client.py": "e7fc78e5185f2aa2a8500f7ea799b168fd8c107d6e932bd72a03036137a492d7",
}
OLD = 'namespace="transfer_queue"'
NEW = 'namespace=os.environ.get("TRANSFER_QUEUE_RAY_NAMESPACE", "transfer_queue")'


def patched_source(relative, source):
    original = source.replace(NEW, OLD)
    if relative.endswith("ray_storage_client.py"):
        original = original.replace("import itertools\nimport os\n", "import itertools\n")
    actual = hashlib.sha256(original.encode()).hexdigest()
    if actual != SOURCES[relative] or original.count(OLD) != 2:
        raise RuntimeError(f"Unrecognized TransferQueue source {relative}: {actual}; review before patching")
    result = original.replace(OLD, NEW)
    if relative.endswith("ray_storage_client.py"):
        result = result.replace("import itertools\n", "import itertools\nimport os\n")
    compile(result, relative, "exec")
    return result


def main():
    distribution = importlib.metadata.distribution("TransferQueue")
    package = Path(distribution.locate_file("transfer_queue"))
    updates = {name: patched_source(name, (package / name).read_text()) for name in SOURCES}
    # Validate both before modifying either, and retain an auditable receipt.
    for name, source in updates.items():
        if (package / name).read_text() != source:
            (package / name).write_text(source)
    print(
        json.dumps(
            {
                "patch": "job-scoped-ray-namespace-v1",
                "package": str(package),
                "upstream_sha256": SOURCES,
                "patched_sha256": {
                    name: hashlib.sha256(source.encode()).hexdigest() for name, source in updates.items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
