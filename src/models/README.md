# src/models/ — owner B

Moduli previsti: `quantile_head.py`, `mlp.py` (E1/E2/E2F, scritto da A in prestito), `gru.py` (E3; E4a/E4b scritti da C in prestito), `pyramid.py`, `attention.py`, `agromixer.py`, `factory.py`.

Riferimenti: [Architettura §3–4](../../docs/AGROMIXER_ARCHITECTURE.md), [Esperimenti §4](../../docs/AGROMIXER_EXPERIMENTS.md), [Roadmap §5–6](../../docs/AGROMIXER_ROADMAP.md).

Vincoli: uscita `B×R×3×3` (batch, giorno richiesto, indice NDVI/GNDVI/EVI, quantile .1/.5/.9), quantili ordinati per costruzione, GRU unidirezionali, gather solo su giorni reali, il modello non legge file né scaler.
