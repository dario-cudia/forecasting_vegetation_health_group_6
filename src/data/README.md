# src/data/ — owner A

| Modulo | Cosa fa |
|---|---|
| `schema.py` | Legge le finestre con il futuro (mai `future_noise`), le mette in fila e ne controlla le regole |
| `audit.py` | Controlla tutto il train e scrive `splits/manifest.json` |
| `split.py` | Split interno, opzione (a): scrive `splits/splits.json`; `load_splits` e `subset_ids` lo rileggono |
| `scaling.py` | Scaler di meteo, indici e target, stimato solo sul fit (scritto da C in prestito) |
| `dataset.py` | `load_subset(subset, cfg)`: campioni normalizzati, con zero-fill dopo lo scaler |
| `collate.py` | `collate`: padding in coda, restituisce il `Batch` del contratto |
| `features.py` | 136 aggregati causali (E0b, E1, E2, E2F) e indici sparsi (E3), calcolati dai tensori del `Batch` |
| `snapshot.py` | Snapshot reale v0: 1.001 finestre di fit per debug, in `runs/snapshots/real_v0/` |

## Comandi

`splits/` è già in git. Dopo un clone serve solo lo scaler; gli altri comandi rigenerano gli stessi file.

```bash
python -m src.data.audit      # splits/manifest.json
python -m src.data.split      # splits/splits.json
python -m src.data.scaling    # runs/scaler_fit.json
python -m src.data.snapshot   # runs/snapshots/real_v0/
```

## Uso

```python
cfg = load_config()
dataset = load_subset("fit", cfg)   # anche val_spatial, val_temporal, calibration
loader = DataLoader(dataset, batch_size=256, shuffle=True, collate_fn=collate, generator=set_seed(42))

# E1/E2 (senza meteo futuro) ed E2F: B×R×136
x = aggregate_at_queries(veg, last, wx, wx_valid, query_idx, horizon_days, use_future_weather=False)
# E3: B×L×6, da concatenare a wx
sparse = veg_daily_sparse(veg, wx, wx_valid)
# E0b: DataFrame (sample_id, query) per LightGBMBaseline; con lightgbm_loader usare features_for(scaler)
table = aggregates_table(dataset)
```

Un batch reale del fit (`batch_size=256`, L = finestra più lunga del batch): `veg` 256×18, `last` 256×3, `wx` 256×L×23 float32, `wx_valid` 256×L bool, `query_idx` e `horizon_days` 256×3 int64, `y`, `y_raw` e `y_valid` 256×3×3.

Le pendenze in `veg` non sono limitate, come da specifica: il 99% sta sotto 13 in valore assoluto, ma con osservazioni a pochi giorni di distanza arrivano a circa 70.

Per il refit: `python -m src.data.scaling --subset refit --out runs/scaler_refit.json`, poi `load_subset("refit", cfg, scaler=...)`.

Riferimenti: [Architettura §1.2 e §2](../../docs/AGROMIXER_ARCHITECTURE.md), [Roadmap §3](../../docs/AGROMIXER_ROADMAP.md), [PIANO_AZIONE, protocollo punti 1–5](../../docs/PIANO_AZIONE.md).

Vincoli: filtro sui 31 tile di `splits/train_tiles_crop60.txt`, split opzione (a), maschere `True` = mancante, mai leggere `future_noise` né gli `scaler.json` dei test, nome d'area come stringa opaca.
