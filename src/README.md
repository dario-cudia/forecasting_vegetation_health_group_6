# src/

Codice del progetto, importabile come pacchetto (`python -m src.<modulo>`). Struttura e responsabilità: [Roadmap §1 e §11](../docs/AGROMIXER_ROADMAP.md).

| Percorso | Contenuto | Owner |
|---|---|---|
| `contracts.py` | Contratto comune: `Batch`, `QuantileModel`, `TargetScaler`, `gather_days`, controlli. Si scrive insieme nella riunione iniziale | tutti |
| `data/` | Schema, audit, split, scaler, dataset, collate, feature | A |
| `models/` | Testa a quantili, MLP, GRU, piramide, attenzione, AgroMixer, factory | B |
| `fakes/` | Sostituti per sviluppo e test, mai nei risultati | chi non è owner dell'area |
| `losses.py`, `train.py`, `predict.py` | Pinball loss, loop di training, inferenza senza etichette | B |
| `metrics.py` | Script **invariato** dei docenti, spostato dalla radice; un test ne controlla l'hash | C |
| `metrics_wrapper.py`, `baselines.py`, `calibrate.py`, `evaluate.py`, `freeze.py`, `report.py` | Wrapper delle metriche, E0a/E0b, ensemble e CQR, valutazione finale, manifest congelato, report | C |
| `files.py` | `write_json` (scrittura atomica dei JSON), hash dei file e di `splits.json` | C |
| `device.py` | `resolve_device` (`auto` = CUDA → MPS → CPU con avviso; `cuda` esplicito fallisce se la GPU manca) e `batch_to_device` | C |
| `config.py`, `reproducibility.py` | Config YAML risolta, seed e versioni | A |

Regole: un'unica implementazione per scaler, metriche, split, pooling, head e loop. Nessun path assoluto. Solo `evaluate.py` legge gli split ufficiali.
