# tests/

Test `pytest` (`python -m pytest -q`). Devono girare senza `DATA/`, usando le fixture generate da script.

File previsti: `test_contracts.py` (stessi test su fake e moduli reali), `test_schema.py`, `test_split.py`, `test_scaling.py`, `test_collate.py`, `test_pyramid.py`, `test_causality.py`, `test_quantiles.py`, `test_losses.py`, `test_metrics.py`, `test_calibration.py`, `test_integration.py`.

Chi trova un bug conserva il caso minimo come test. Riferimenti: [Roadmap §1](../docs/AGROMIXER_ROADMAP.md), [Esperimenti §3.1](../docs/AGROMIXER_EXPERIMENTS.md) per le fixture numeriche delle metriche.
