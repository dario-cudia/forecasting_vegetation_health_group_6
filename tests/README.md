# tests/

Test `pytest` (`python -m pytest -q`). Devono girare senza `DATA/`, usando le fixture generate da script.

File previsti: `test_contracts.py` (stessi test su fake e moduli reali), `test_schema.py`, `test_split.py`, `test_scaling.py`, `test_collate.py`, `test_pyramid.py`, `test_causality.py`, `test_quantiles.py`, `test_losses.py`, `test_metrics.py`, `test_calibration.py`, `test_integration.py`.

Già presenti per la valutazione (C): `test_metrics.py`, `test_evaluate.py` (lettore delle aree e formato del test nascosto), `test_evaluate_frozen.py` (valutazione finale su manifest congelato, solo aree finte), `test_freeze.py` (manifest congelato), `test_baselines.py` (E0a), `test_report.py` (una run), `test_report_comparison.py` (confronto fra run), più i test dei fake F-MODEL. `area_files.py` scrive aree finte nel formato dei `.npz`/`.json` forniti, con nome a cella di latitudine e `target_mask` parziale; l'unico test che legge `DATA/` (formato di OOD-S, senza metriche) viene saltato se la cartella manca.

Per i dati (A): `test_data_audit_split.py` (lettura, audit, split e file versionati in `splits/`), `test_dataset.py` (dataset, collate, 136 aggregati confrontati con un calcolo giorno per giorno, causalità), `test_fakes_data.py` (fake di A, snapshot, seed).

`test_device.py` prova la scelta del device e il contratto su GPU. Su GPU girano anche la causalità, il training di E4a/E4b e lo scaler: `accelerators.py` elenca CUDA e MPS, e i test di un device assente vengono saltati con il motivo. Con una GPU NVIDIA e `DATA/` presente gli unici skip attesi sono quelli MPS.

`test_scaling.py` prova lo scaler: statistiche, assenza di leakage, trasformazioni, inverse e file salvato.

`test_dual_pathway.py` prova E4a/E4b, `test_experiment_configs.py` le loro config. `test_causality.py` vale per tutti i modelli ricorrenti: per E3, E5 ed E6 basta aggiungere una voce in `MODELS`. Ingressi e testa minima finta sono in `recurrent_inputs.py`.

`test_calibration.py` prova ensemble (E10a) e CQR (E10b) su predizioni generate, `test_calibrate_command.py` il comando che le legge dalle run.

`test_lightgbm.py` prova E0b (LightGBM) su feature finte con segnale noto; i 136 aggregati veri sono di A.

Chi trova un bug conserva il caso minimo come test. Riferimenti: [Roadmap §1](../docs/AGROMIXER_ROADMAP.md), [Esperimenti §3.1](../docs/AGROMIXER_EXPERIMENTS.md) per le fixture numeriche delle metriche.
