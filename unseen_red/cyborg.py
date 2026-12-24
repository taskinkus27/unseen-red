"""The debugged CybORG with one more correction."""

import inspect
import random
from pathlib import Path

import numpy as np
from CybORG import CybORG
from CybORG.Simulator.Host import Host

SCENARIO = Path(inspect.getfile(CybORG)).parent / "Shared" / "Scenarios" / "Scenario2.yaml"

_original_create_backup = Host.create_backup


def _create_backup(self):
    """Keep the process number of every service in the backup of a host.

    CybORG stores it as `process` but reads it as `PID`, for the backup and for the restore.
    A restored host then has services without a process number. On Op_Server0, Impact could
    no longer stop OTService, so it cost nothing after the first restore.
    """
    _original_create_backup(self)
    for name, service in self.services.items():
        self.original_services[name]["PID"] = service["process"]


Host.create_backup = _create_backup


def make_cyborg(red_agent, seed=None):
    """CAGE Challenge 2 with a red agent class. CybORG uses both global generators."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
    cyborg = CybORG(str(SCENARIO), "sim", agents={"Red": red_agent})
    cyborg.reset()
    return cyborg
