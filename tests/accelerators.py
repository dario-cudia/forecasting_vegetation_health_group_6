"""Device su cui ripetere i test: quelli che mancano sulla macchina vengono saltati con il motivo."""
from __future__ import annotations

import pytest
import torch

ACCELERATORS = [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA non disponibile")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS non disponibile")),
]
ALL_DEVICES = ["cpu", *ACCELERATORS]
