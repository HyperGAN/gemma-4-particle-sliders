from pathlib import Path
import subprocess

import pytest
import torch


@pytest.fixture(autouse=True)
def cpu_threads():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _shallow(checkout):
    result = subprocess.run(["git", "rev-parse", "--is-shallow-repository"], cwd=checkout,
                            capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == "true"


@pytest.fixture(scope="session", autouse=True)
def archived_evidence():
    from gemma_particle.archive_evidence import ARCHIVED_FILES, restore_file

    checkout = Path(__file__).resolve().parents[1]
    # A shallow clone (CI) lacks the archive commit; fetch its pinned bytes,
    # which restore_file still checks against the recorded size and SHA-256.
    allow_network = _shallow(checkout)
    for relative in ARCHIVED_FILES:
        restore_file(checkout, relative, allow_network=allow_network)
