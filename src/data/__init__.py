"""Dati: schema, audit, split, scaler, dataset, collate e feature (owner A).

Moduli previsti (Roadmap §1 e §3): schema.py, audit.py, split.py, scaling.py, dataset.py,
collate.py, features.py.

Vincoli: filtro sui 31 tile di splits/train_tiles_crop60.txt, split opzione (a), maschere
True = mancante, mai leggere future_noise né gli scaler.json dei test, nome d'area come
stringa opaca. I batch prodotti devono passare src.contracts.check_batch.
"""
