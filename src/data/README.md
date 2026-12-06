# src/data/ — owner A

Moduli previsti: `schema.py`, `audit.py`, `split.py`, `scaling.py` (scritto da C in prestito), `dataset.py`, `collate.py`, `features.py`.

Riferimenti: [Architettura §1.2 e §2](../../docs/AGROMIXER_ARCHITECTURE.md), [Roadmap §3](../../docs/AGROMIXER_ROADMAP.md), [PIANO_AZIONE, protocollo punti 1–5](../../docs/PIANO_AZIONE.md).

Vincoli: filtro sui 31 tile di `splits/train_tiles_crop60.txt`, split opzione (a), maschere `True` = mancante, mai leggere `future_noise` né gli `scaler.json` dei test, nome d'area come stringa opaca.
