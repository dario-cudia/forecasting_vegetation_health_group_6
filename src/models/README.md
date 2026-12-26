# src/models/ — owner B

Moduli previsti: `quantile_head.py`, `mlp.py` (E1/E2/E2F, scritto da A in prestito), `gru.py` (E3; E4a/E4b scritti da C in prestito), `pyramid.py`, `attention.py`, `agromixer.py`, `factory.py`.

In `gru.py` ci sono già E4a ed E4b: `DualPathway(head, use_future_weather=False | True)`. La testa a quantili si passa da fuori, con interfaccia `head(features, last) -> B×R×3×3` e `features` B×R×128; quella vera è di B. `mask_future_weather` serve anche a E3. Le config sono `configs/e4a_dual.yaml` e `configs/e4b_dual_future.yaml`, con `model.name: dual_pathway`. Manca la factory.

Riferimenti: [Architettura §3–4](../../docs/AGROMIXER_ARCHITECTURE.md), [Esperimenti §4](../../docs/AGROMIXER_EXPERIMENTS.md), [Roadmap §5–6](../../docs/AGROMIXER_ROADMAP.md).

Vincoli: uscita `B×R×3×3` (batch, giorno richiesto, indice NDVI/GNDVI/EVI, quantile .1/.5/.9), quantili ordinati per costruzione, GRU unidirezionali, gather solo su giorni reali, il modello non legge file né scaler.
