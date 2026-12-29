# splits/ — owner A

Artefatti dello split interno, generati solo dal train e versionati in git.

| File | Contenuto |
|---|---|
| `train_tiles_crop60.txt` | Lista dei 31 tile dei docenti, copia invariata di quella nella radice; hash nel manifest |
| `manifest.json` | Audit del train: hash dei file, conteggi, nomi delle feature, date, avvisi |
| `splits.json` | Opzione (a), liste dei tile, `sample_id` per subset, esclusi e motivo, cutoff, seed, hash |

Si rigenerano con `python -m src.data.audit` e `python -m src.data.split`, sempre identici. Non vanno modificati a mano: scaler, baseline e run registrano l'hash dello split.

Lo split è l'opzione (a), scelta il 06/12/2026: 13 tile di fit con cutoff al 01/06/2019, 9 di validazione spaziale, 9 di calibrazione. [Protocollo](../docs/protocol_decisions.md) · [PIANO_AZIONE, punto 2](../docs/PIANO_AZIONE.md)
