# Decisioni di protocollo

Registro delle domande ai docenti, delle risposte e delle modifiche di configurazione che ne derivano. Le voci non si cancellano: una risposta successiva aggiunge una nuova voce.

## Email di chiarimenti dei docenti · registrata il 06/12/2026

Allegati: [`train_tiles_crop60.txt`](../train_tiles_crop60.txt) (lista dei tile di train) e [`metrics.py`](../metrics.py) (script ufficiale delle metriche). Entrambi vanno copiati senza modifiche in `splits/` e `src/official_metrics.py`, con hash nel manifest.

| § | Risposta dei docenti                                                                                                                                                                               | Conseguenza per il progetto                                                                                                                                                                                               | Configurazione                        |
| -- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------- |
| 1  | Il modello dei docenti è addestrato solo sulle aree con almeno il 60% di terreno coltivabile. Il 20% delle finestre filtrate è la validazione interna per early stopping e iperparametri.        | Train filtrato sui 31 tile: 55.298 finestre, contro 55.338 nelle slide. Lo split 58/13/13 sugli 84 tile decade. Tre opzioni di split in [PIANO_AZIONE.md](../PIANO_AZIONE.md), protocollo punto 2; scelta (a), vedi sotto. | `split.tile_list`, `split.option` |
| 2  | I dati del 2020 per alcune aree non sono un problema.                                                                                                                                              | Il 2020 resta nel train filtrato (777 finestre).                                                                                                                                                                          | —                                    |
| 3  | `val_chopped_multi_output_clear_sky` è lo split ID delle slide, non la validazione interna.                                                                                                     | Confermato: si usa solo nella valutazione finale.                                                                                                                                                                         | —                                    |
| 4  | MASE per indice sullo stesso split, contro la persistenza dell'ultimo valore valido, ripetuto per i tre passi. Rapporto dei MAE su tutte le finestre e i passi validi. La persistenza ha MASE = 1. | MASE ufficiale per indice; quello per passo è solo diagnostica. Test: E0a ha MASE = 1.                                                                                                                                   | `metrics.implementation: official`  |
| 5  | La pinball loss è la media sui tre quantili. Lo script allegato definisce il calcolo delle metriche.                                                                                              | Tabelle ufficiali solo con `metrics.py`. CRPS = 2 · trapezio su .1/.5/.9, come la nostra fixture. Esclusi i target con valore assoluto maggiore di 1. Niente Winkler Score.                                            | `metrics.target_threshold: 1.0`     |
| 6  | Il test nascosto ha lo stesso formato degli altri split (`.npz` + `.json` per area, con `target` e `target_mask`). Le aree sono celle di latitudine, come in OOD-S.                        | Il caricatore tratta il nome d'area come stringa opaca. Valutatore e inferenza gestiscono `target_mask`. Prova sul formato di OOD-S senza guardare le metriche.                                                         | —                                    |

## Decisioni del gruppo

| Decisione     | Opzioni                                                                                                                 | Scelta                                                                                                                                                                                                        | Data       |
| ------------- | ----------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| Split interno | (a) per tile con calibrazione · (b) casuale per finestre, variante b′ per minicubo · (c) per tile senza calibrazione | **(a)**: 13 tile di fit (cutoff `strict_nonoverlap` al 01/06/2019), 9 di validazione spaziale, 9 di calibrazione; seed 42. Liste dei tile in [PIANO_AZIONE.md](../PIANO_AZIONE.md), protocollo punto 2 | 06/12/2026 |

**Motivazione della scelta (a).** La validazione spaziale su tile mai visti imita OOD-S e il test nascosto a celle di latitudine. I 9 tile di calibrazione, mai usati per pesi, scaler o selezione, rendono la CQR (E10b) indipendente. La (b) è stata scartata perché, con stride 4, finestre sovrapposte dello stesso minicubo finirebbero fra fit e validazione. La (c) è stata scartata perché la CQR si stimerebbe sulla validazione dell'early stopping.

**Conseguenze in configurazione.** `split.option: a`, `split.quotas: {fit: 0.70, val: 0.20, cal: 0.10}`, `split.force_fit_min_share: 0.10`, `split.temporal_cutoff: '2019-06-01'`. Il checkpoint si sceglie sulla validazione spaziale, la temporale fa da controllo. Il refit finale usa 22 tile e 49.872 finestre. Il bootstrap per tile ricampiona i 9 tile di validazione spaziale.

**Limiti dichiarati.** Durante il tuning i pesi vedono il 54% delle finestre filtrate, contro l'80% dei docenti. Con 9 tile il bootstrap resta largo. I numeri sono meno confrontabili con quelli dei docenti, se loro hanno usato uno split casuale (domanda aperta 3).

## Domande ancora aperte

1. Lo `scaler.json` del train fornito è calcolato su tutti gli 84 tile o sui 31 filtrati? Le 40 finestre di differenza dalle slide sono attese?
2. Sono ammesse le feature derivate e l'esclusione delle nubi?
3. Lo split 80/20 dei docenti è casuale per finestra, per minicubo o per area?
4. Gli zeri del vento sono valori reali o dati mancanti?
5. Il modello di riferimento dei docenti sarà disponibile? È ammesso riusare codice pubblico citandolo?
