"""Modelli: testa a quantili, MLP, GRU, piramide, attenzione, AgroMixer, factory (owner B).

Moduli previsti (Roadmap §1 e §5–6): quantile_head.py, mlp.py, gru.py, pyramid.py,
attention.py, agromixer.py, factory.py.

Vincoli: ogni modello rispetta src.contracts.QuantileModel, con uscita B×R×3×3 (batch,
giorno richiesto, indice NDVI/GNDVI/EVI, quantile .1/.5/.9) e quantili ordinati per
costruzione; GRU unidirezionali; gather solo su giorni reali (src.contracts.gather_days);
il modello non legge file né scaler.
"""
