# tests/fixtures/

Dati piccoli per i test, **generati da script e mai copiati dai dati reali**.

| Cartella prevista | Contenuto | La scrive |
|---|---|---|
| `mini_tile/` | F-DATA.2: NPZ/JSON nel formato reale, incluso un'area a cella di latitudine con `target_mask` parziale | B |
| `fake_run/` | F-MODEL.2: run finta con `run_manifest.json`, log e predizioni. Rigenerare con `python -m src.fakes.fake_run tests/fixtures/fake_run` | C |
| `fake_predictions/` | F-EVAL.2: predizioni finte di 5 seed più calibrazione. Rigenerare con `python -m src.fakes.fake_predictions tests/fixtures/fake_predictions` | A |

Le fixture sono confrontate con una rigenerazione: struttura, ID e campi discreti esatti, float con una piccola tolleranza, perché le ultime cifre cambiano tra piattaforme. `.gitattributes` le tiene in LF su ogni sistema.
