# src/data/ — owner A

Moduli previsti: `schema.py`, `audit.py`, `split.py`, `scaling.py` (scritto da C in prestito), `dataset.py`, `collate.py`, `features.py`.

`scaling.py` è pronto: `fit_scaler(areas, fit_ids, split_hash=...)` stima le statistiche sulle sole finestre di fit, `load_scaler(path, split_hash=..., fit_ids_hash=hash_ids(...))` rifiuta uno scaler stimato su un altro split o su altre finestre (ad esempio quello del tuning al posto di quello del refit). Il dataset usa `transform_weather` (storia e futuro), `transform_vegetation` (indici storici) e `transform_targets` (target e ancora `last`), poi fa lo zero-fill. Il comando `python -m src.data.scaling` arriva quando è fissato il formato di `splits.json`.

Riferimenti: [Architettura §1.2 e §2](../../docs/AGROMIXER_ARCHITECTURE.md), [Roadmap §3](../../docs/AGROMIXER_ROADMAP.md), [PIANO_AZIONE, protocollo punti 1–5](../../docs/PIANO_AZIONE.md).

Vincoli: filtro sui 31 tile di `splits/train_tiles_crop60.txt`, split opzione (a), maschere `True` = mancante, mai leggere `future_noise` né gli `scaler.json` dei test, nome d'area come stringa opaca.
