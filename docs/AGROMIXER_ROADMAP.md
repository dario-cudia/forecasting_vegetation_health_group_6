# AgroMixer — Roadmap operativa di implementazione

**Versione:** 2.2 · 6 dicembre 2026 · piano di sviluppo (2.1: allineata alla divisione del lavoro rev. 3; 2.2: split interno opzione a)
**Documenti complementari:** [Specifica architetturale](AGROMIXER_ARCHITECTURE.md) · [Protocollo esperimenti](AGROMIXER_EXPERIMENTS.md) · [Divisione del lavoro](DIVISIONE_LAVORO_APPRENDIMENTO.md)

## 0. Obiettivo e regole di lavoro

Realizzare una pipeline Python/PyTorch completamente riproducibile, iniziando dai dati, poi metriche e baseline, quindi modelli neurali incrementali. Il modello candidato E6 è AgroMixer (MLP vegetativa + GRU meteorologiche 1/3/7 + attention + residual quantile heads). Non partire implementando E6 completo. Non aggiungere moduli non pianificati prima di avere risultati interni. I test ufficiali vengono aperti per valutare un modello congelato, non per fare tuning. I piani precedenti e le slide sono le fonti; la specifica architetturale è il contratto tecnico consolidato. Nessun file qui descritto è da considerarsi già implementato.

Principi per Codex e per chi sviluppa:

1. Leggere i tre Markdown prima di modificare il progetto; verificare stato Git e file già esistenti, non sovrascrivere lavoro dei colleghi.
2. Una PR o commit logico per componente; test prima di training lungo. Se un'ipotesi sui dati non è verificata, generare diagnostica e fermarsi, non correggere arbitrariamente il dato.
3. Un'unica implementazione di scaler, metriche, split, pooling, head e loop di training; esperimenti definiti da YAML, niente copia-incolla di modelli. I *fake* di `src/fakes/` (§1.2) non sono seconde implementazioni: servono come sostituti temporanei durante lo sviluppo e come oracoli nei test, mai per produrre risultati.
4. Ogni run deve essere ripetibile a partire da config, seed, commit, dati, split e scaler. Risultati negativi conservati.
5. Training, validation, calibration e test distinti per responsabilità. Test ufficiali non accessibili dal training CLI. Nessuna ricerca di iperparametri su ID/OOD.

## 1. Organizzazione repository

Struttura target (adattare all'albero già presente senza duplicazioni):

```text
repo/
├── README.md
├── requirements.txt                  # dipendenze effettive bloccate dopo setup
├── pyproject.toml                    # opzionale, configurazione pytest/ruff
├── .gitignore
├── docs/
│   ├── AGROMIXER_ARCHITECTURE.md
│   ├── AGROMIXER_ROADMAP.md
│   ├── AGROMIXER_EXPERIMENTS.md
│   ├── DIVISIONE_LAVORO_APPRENDIMENTO.md
│   └── protocol_decisions.md         # risposte docenti + decisioni datate
├── DATA/                             # raw immutabile, escluso da git
├── configs/
│   ├── base.yaml
│   ├── e0a_persistence.yaml
│   ├── e0b_lightgbm.yaml
│   ├── e1_mlp.yaml ... e6_agromixer.yaml
│   └── variants/                     # esperimenti facoltativi
├── splits/                           # manifest/split generati solo da train
│   ├── train_tiles_crop60.txt        # lista dei docenti, copia invariata
│   ├── manifest.json
│   └── splits.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── contracts.py                  # Batch, QuantileModel, TargetScaler, check_batch, check_predictions
│   ├── reproducibility.py
│   ├── fakes/                        # sostituti per sviluppo e test (§1.2), mai nei risultati
│   │   ├── synthetic.py              # batch sintetici con segnale noto, aggregati finti
│   │   ├── scaler.py                 # IdentityScaler
│   │   ├── models.py                 # DummyPersistence
│   │   └── (metrics_ref.py eliminato nella rev. 4: l'oracolo è official_metrics.py)
│   ├── data/
│   │   ├── schema.py                 # nomi, chiavi, enum split, ordine
│   │   ├── audit.py                  # audit raw train, manifest
│   │   ├── split.py                  # aree e cutoff temporale
│   │   ├── scaling.py                # fit/transform/inverse
│   │   ├── dataset.py                # lettura, preprocess, campione
│   │   ├── collate.py                # padding unico dopo concat
│   │   └── features.py               # pendenze, feature sparse/dense/aggregate
│   ├── models/
│   │   ├── quantile_head.py
│   │   ├── mlp.py
│   │   ├── gru.py                    # single/joint/dual
│   │   ├── pyramid.py
│   │   ├── attention.py
│   │   ├── agromixer.py
│   │   └── factory.py
│   ├── losses.py
│   ├── official_metrics.py           # copia invariata di metrics.py dei docenti, mai modificata
│   ├── metrics.py                    # wrapper: tabella predizioni → official_metrics.metrics(); diagnostiche per passo
│   ├── baselines.py
│   ├── train.py
│   ├── predict.py
│   ├── calibrate.py
│   ├── evaluate.py
│   └── report.py
├── tests/
│   ├── fixtures/                     # mini_tile/ generati da script, fake_run/, fake_predictions/
│   ├── test_contracts.py             # stessi test su fake e moduli reali
│   ├── test_schema.py
│   ├── test_split.py
│   ├── test_scaling.py
│   ├── test_collate.py
│   ├── test_pyramid.py
│   ├── test_causality.py
│   ├── test_quantiles.py
│   ├── test_losses.py
│   ├── test_metrics.py
│   ├── test_calibration.py
│   └── test_integration.py
├── notebooks/                        # solo analisi/plot, no training canonico
├── results/                          # tabella leggera versionabile
└── runs/                             # checkpoint, cache, predizioni; escluso da git
```

I nomi sono proposti come interfaccia; se la repo usa già `src/data.py`, mantenere quel file o migrare in modo atomico, mai entrambi (conflitti import). `.gitignore` esclude DATA, `runs`, cache, venv, `.DS_Store`, `__MACOSX`, checkpoint e grandi predizioni. Conservare configurazioni, codice, documenti, piccoli CSV aggregati e split deterministici. Per i dati esterni indicare percorso e istruzioni, non pubblicarli senza permesso.

### 1.1 Ambiente e comandi previsti

Python 3.11 come default del piano, PyTorch, NumPy, scikit-learn, LightGBM, PyYAML, pandas, matplotlib, pytest; aggiungere librerie solo se necessarie. Non fissare versioni inventate: creare ambiente, testare installazione, bloccare le versioni effettive in `requirements.txt` (e documentare eventuali varianti CPU/CUDA/MPS). PyTorch device `auto` con CUDA → MPS → CPU, override `--device`. Iniziare float32; statistiche float64; evitare AMP fino a test superati. Seed Python/NumPy/Torch e generatori worker, registrare versione software e determinismo; riproducibilità bitwise cross-hardware non garantita. LightGBM su macOS può richiedere OpenMP/libomp: documentare solo se necessario.

Comandi **da implementare**, non comandi già disponibili:

```bash
python -m venv .venv
# attivare l'ambiente secondo il sistema operativo
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.data.audit --data-root DATA --split train --out splits/manifest.json
python -m src.data.split --manifest splits/manifest.json --seed 42 --out splits/splits.json
python -m src.data.scaling --data-root DATA --splits splits/splits.json --out runs/scaler_fit.json
python -m src.baselines --config configs/e0a_persistence.yaml
python -m src.baselines --config configs/e0b_lightgbm.yaml
python -m src.train --config configs/e2_residual_mlp.yaml --seed 42 --device auto
python -m src.train --config configs/e6_agromixer.yaml --seed 42 --device auto
python -m src.report --runs runs --out results/experiments.csv
python -m src.calibrate --run-list runs/final_ensemble.json --splits splits/splits.json
python -m src.evaluate --frozen-config runs/final_manifest.json --split id
python -m src.evaluate --frozen-config runs/final_manifest.json --split ood-s
python -m src.evaluate --frozen-config runs/final_manifest.json --split ood-t
```

Ultimi tre comandi solo dopo il freeze e l'autorizzazione del protocollo. `predict.py` deve poter restituire quantili per richieste generiche senza ground truth. Validare parametri CLI e YAML, errore su chiavi non riconosciute. Nessun path assoluto di una macchina nel codice.

### 1.2 Contratto comune e fake

Il primo giorno il gruppo scrive insieme `src/contracts.py`: chiavi e shape del batch (Architecture §2.4), firma `forward` con uscita `B×R×3×3`, interfaccia dello scaler, funzione comune `gather_days` per i modelli ricorrenti e schema della tabella delle predizioni (`run_id, sample_id, query, index, target_date, horizon_days, q10, q50, q90, y_raw, y_valid, last_raw`). Ogni dipendenza fra persone è coperta da un fake con la stessa interfaccia, così nessuno aspetta il modulo di un collega per scrivere e provare il proprio codice. Catalogo, autori e date di sostituzione sono in [Divisione del lavoro §3](DIVISIONE_LAVORO_APPRENDIMENTO.md).

- Il generatore sintetico ha un segnale noto (il target dipende dalla pioggia media degli ultimi 7 giorni e dalla temperatura media degli ultimi 3, fino al giorno della query) e il meteo dopo la query non influenza il target. Pinball della persistenza e dell'oracolo sono note: servono a verificare training e causalità, non sono evidenza scientifica.
- I mini-tile in `tests/fixtures/mini_tile/` hanno il formato NPZ/JSON reale ma sono generati da script, non copiati dai dati. Permettono di eseguire i test senza `DATA/`.
- Gli stessi test di contratto girano sul fake e sul modulo reale; il modulo reale sostituisce il fake solo se li passa. Dopo la sostituzione il fake resta come fixture o oracolo.
- A fine settimana 1 A pubblica uno **snapshot reale v0** (circa 1.000 finestre dei soli tile di fit, caricatore minimo, `IdentityScaler`) nell'archivio condiviso. B e C lo usano per overfit, smoke ed E0a prima del dataset completo. Contiene dati veri ma serve solo al debug: nessun numero entra nelle tabelle.
- I prestiti non aspettano moduli di B: B pubblica testa, loss e scheletro del loop in settimana 1; E4a/E4b si scrivono con `nn.GRU` standard e `gather_days`, poi B li integra in `gru.py` in review.
- I fake si attivano solo da config esplicita (`data.source: synthetic`, `model.name: dummy_persistence`). Ogni run registra `synthetic: true/false` nel manifest; il report rifiuta di mescolare run sintetiche e reali; `evaluate.py` termina con errore se riceve un fake o una run sintetica.

## 2. Fase 0 — Setup, protocollo, configurazioni (gate G0)

### 2.1 Chiarimenti esterni in parallelo

Scrivere in `docs/protocol_decisions.md` domande, risposte con data e modifiche di config. L'email di chiarimenti dei docenti (registrata il 06/12/2026) ha risolto:

- **Release e conteggi.** Il train va filtrato sui 31 tile con almeno il 60% di terreno coltivabile (`train_tiles_crop60.txt`): 55.298 finestre, contro le 55.338 delle slide. Il 2020 non è un problema. I test non si filtrano.
- **Validazione dei docenti.** Il 20% delle finestre filtrate, usato per early stopping e iperparametri. Il nostro split interno è l'opzione (a), scelta il 06/12/2026 (§3.2).
- **Split ID.** `val_chopped_multi_output_clear_sky` è lo split ID delle slide, non la validazione interna.
- **Metriche.** Script ufficiale `metrics.py`: MASE per indice contro la persistenza dell'ultimo valore valido, pinball come media sui quantili, CRPS trapezoidale ×2. Niente Winkler Score.
- **Test nascosto.** Stesso formato degli altri split, con `target` e `target_mask`; aree come celle di latitudine. Le posizioni dei target saranno quindi disponibili come negli altri split.

Restano aperte: scaler di riferimento e 40 finestre di differenza; feature derivate ed esclusione delle nubi; tipo di split 80/20 dei docenti (per finestra, minicubo o area); zeri del vento; modello di riferimento e riuso di codice pubblico. Il 27/11 il docente ha consentito il riempimento causale secondo PIANO_AZIONE; niente interpolazione che legga in avanti. Se cambia release, rigenerare manifest/split/scaler e rifare confronti prima di valutare ufficialmente.

Nel frattempo si procede con i default: vento zero osservato se mask valida, nubi escluse, posizioni usate solo per gather. Nessuna analisi di performance sui test durante lo sviluppo.

### 2.2 Config base proposta

```yaml
protocol_version: 3
data:
  source: real                      # synthetic solo per sviluppo e test (§1.2)
paths:
  data_root: DATA
  splits: splits/splits.json
  scaler: runs/scaler_fit.json
  runs: runs
split:
  tile_list: splits/train_tiles_crop60.txt   # filtro crop >= 60%, solo train
  option: a                         # scelta del gruppo il 06/12/2026 (§3.2), congelata
  seed: 42
  quotas: {fit: 0.70, val: 0.20, cal: 0.10}
  force_fit_min_share: 0.10         # tile con >= 10% delle finestre sempre nel fit
  temporal_cutoff: '2019-06-01'
  temporal_policy: strict_nonoverlap
preprocessing:
  weather_scaler: standardization_arcsinh
  vegetation_scaler: standardization
  target_scaler: standardization
  eps: 0.00001
  missing_fill: zero
  use_past_clouds: false
  use_future_clouds: false
model:
  name: agromixer
  use_future_weather: true
  scales: [1, 3, 7]
  veg_hidden: 64
  gru_hidden: 64
  horizon_dim: 16
  shared_hidden: 128
  dropout: 0.1
  fusion: attention
  residual: true
  lateral: false
train:
  batch_size: 256
  max_epochs: 60
  patience: 8
  lr: 0.001
  weight_decay: 0.0001
  grad_clip: 1.0
  seed: 42
  early_stop_metric: val_pinball_raw_macro   # media sui 3 indici di official pinball_loss
metrics:
  implementation: official          # src/official_metrics.py, copia invariata di metrics.py
  target_threshold: 1.0
  quantiles: [0.1, 0.5, 0.9]
```

Default e policy temporale proposti per eliminare ambiguità: congelare prima degli esperimenti. Config override per ogni E-ID con merge esplicito, salvare il YAML risolto. Non consentire config che attivi input vietati (`future_noise`, future vegetation/clouds nel protocollo corrente). Registrare versioni del dataset e delle metriche.

**Gate G0:** un'altra persona clona, installa, importa `src` e lancia i test minimi; `src/contracts.py` concordato e test di contratto superati da tutti i fake; configurazione risolta e questioni pendenti registrate. Nessuna dipendenza dall'ambiente personale.

## 3. Fase 1 — Dati, split e preprocessing (gate G1)

### 3.1 Audit del train

Implementare `schema.py` e `audit.py`: enumerare coppie NPZ/JSON senza cartelle spurie; confrontare `feature_names`/`target_names`; contare finestre e tile; verificare lunghezze degli array, corrispondenza metadata_records e target; leggere gli array con `allow_pickle=True` soltanto da archivio fidato. Non accedere al contenuto di `future_noise` in alcun loader. Identificatore immutabile `(split,tile,row)`; hash file, release, conteggi; record di source CSV, date di history/future/target e maschere. Separare metadati dai tensori. Validare esattamente tre osservazioni reali, date giornaliere contigue, `future_timestamps[pos]==target_timestamps`, `history_timestamps[-1] < future_timestamps[0]`, nessuna query su padding. Verificare ordine degli indici. Contare target validi, durate, quantità di missing per feature, quota zeri vento senza trasformarli in mancanti. Non imputare automaticamente anomalie. I conteggi riportati sono 84 tile train/104699 finestre prima del filtro, 31 tile/55.298 finestre dopo il filtro con `train_tiles_crop60.txt`; se diversi stampare differenza e non forzare il risultato. Fallire se un tile della lista manca dai dati. Il nome d'area è una stringa opaca: tile in train, ID e OOD-T, cella di latitudine in OOD-S e nel test nascosto.

Output `manifest.json`: versione schema, cartella, lista file/hash SHA-256, numero finestre per file, nomi feature, date min/max, audit warnings e riferimenti a indice di righe. Separare eventuale manifest ufficiale test (solo in evaluate) da quello utilizzato in fit. I piani esistenti riportano audit dei test già effettuati; non riutilizzarne statistiche per modificare il modello.

### 3.2 Split interno sui 31 tile filtrati

Prima si filtra il train con `splits/train_tiles_crop60.txt` (55.298 finestre). Poi si applica l'**opzione (a)**, scelta dal gruppo il 06/12/2026 e registrata in `docs/protocol_decisions.md`: fit 13 tile, validazione spaziale 9 tile (12.200 finestre, 22%), calibrazione 9 tile (5.426, 10%). Conteggi e liste dei tile sono in [PIANO_AZIONE.md](../PIANO_AZIONE.md), protocollo punto 2. L'opzione non si cambia dopo aver visto le metriche. Le opzioni scartate (b, casuale per finestre; c, per tile senza calibrazione) e il motivo sono nello stesso punto del piano.

Algoritmo: ordinare alfabeticamente i 31 tile, permutarli con `numpy.random.default_rng(42).permutation(31)`, mettere nel fit i tile con almeno il 10% delle finestre (`29SND`, `31TBF`, `29TQF`). Assegnare gli altri, nell'ordine della permutazione, al gruppo con massimo deficit relativo `(quota·N − assegnate)/(quota·N)`; a parità vince fit, poi val, poi cal. Un test riproduce le liste di PIANO_AZIONE. Dentro i tile di fit:

- fit: ultimo giorno di future/ultimo target < 2019-06-01;
- temporal validation: primo giorno di history ≥ 2019-06-01 (policy rigorosa senza condivisione dei giorni delle finestre; include 2020); tutto il target successivo;
- finestre che attraversano il cutoff escluse dal tuning; spatial validation/calibration usano tutti gli anni disponibili dei rispettivi tile.

La policy `strict_nonoverlap` elimina anche le finestre con origine prima del cutoff o history sovrapposta. Se il gruppo preferisce un protocollo rolling-origin meno restrittivo, documentarlo e congelarlo **prima** dei risultati. I tile di fit e temporal val coincidono per definizione; sono le finestre/date a essere disgiunte. `splits.json` contiene opzione, liste tile, sample_id per subset, esclusi e motivazione, cutoff, seed, hash della lista dei tile e del manifest. Assert: solo tile della lista, disgiunzione dei tile fra fit, validazione spaziale e calibrazione, disgiunzione dei sample_id, policy temporale.

### 3.3 Scaler

`fit_scaler(fit_samples) -> ScalerState`: statistiche popolazione su valori validi raw, meteo storico 8 colonne, 3 indici storici, 3 target. Usare accumulo float64 (Welford/merge batch); usare lo stesso scaler meteo per storia e futuro; nessuna statistica da padding, imputation, validation o test. Implementare trasformazioni selettive come Architecture §2.2. Feature temporali e flag invariati. Salvare JSON atomico con `mean`, `var`, `count`, nomi, tipo trasformazione, eps, split hash. `inverse_targets(pred)` accetta asse indice `-2` con quantili e `-1` senza; evitare broadcasting accidentale. Test: round-trip, var=0, valori estremi, broadcast, nessun fit su altri subset, stesso input produce stesso output indipendentemente dal subset.

### 3.4 Dataset, features e collate

Implementare `VegetationDataset` con indice di sample_id e cache per tile. Evitare caricamento ripetuto di tutti gli object array: cache locale LRU o conversione raw→array compatti con offset, solo dopo profilazione; includere hash input, versione preprocess e scaler/split nella chiave di cache per evitare riuso scorretto. Non includere future_noise in cache. Nessun caching in memoria enorme senza misurare RAM. Worker multipli solo dopo test su piattaforma; `num_workers=0` iniziale.

Per ogni campione: costruire `veg`, `last`, `wx`, `wx_valid`, `history_len`, `future_len`, `query_idx`, `horizon_days`, `y`, `y_valid`, `y_raw`, `last_raw`, `sample_id` come Architecture §2.4. Convertire mask raw True=missing, verificare finitezza, zero-fill dopo scaling. Usare solo timestamp effettivi e non i nomi dei campi `future_start` per trovare la prima riga giornaliera. Estrarre `veg_daily_sparse` per E3 e l'adapter MLP quando richiesto. Calcolare slope per 30 giorni e ages/30 una sola volta, non dividere nuovamente nel model; horizon_days resta in giorni interi e viene riscalato dalla head. La funzione collate costruisce sequenze `history+future` per campione, poi padding in coda fino a L max. Target e last fissi. `query_idx=Th+pos`, verificare ogni indice e mask. Metadati non spediti a GPU. Batch di B=1 e B>1, lunghezze variabili, target mask anche se completa nei file attuali.

**Gate G1:** test sintetici + smoke su un tile train e batch reali; audit del train salvato; split e scaler congelati; round-trip; nessun dato vietato. Verificare caso esemplificativo `32TPS` con `future_target_positions=[4,14,19]` e date target 23/06,03/07,08/07/2018, history ultima data 18/06 e future prima 19/06 (se ultima osservazione coincide con origin, dt=5,15,20). Non codificare tale esempio come universale. Stampare un batch con shape, dtype e frazione mask; tutte le feature numeriche finite.

## 4. Fase 2 — Metriche e baseline (gate G2)

`src/losses.py`: pinball normalizzata e masking, verifica ordinamento per monitoraggio. `src/official_metrics.py`: copia invariata di `metrics.py` dei docenti, con hash nel manifest; non si modifica. `src/metrics.py`: wrapper che ricostruisce dalla tabella delle predizioni `pred (N,3,3,3)` e `target (N,3,3)` con NaN dove `y_valid` è falso, chiama `last_observation()` sugli array `history`/`history_mask` grezzi del `.npz` e `metrics()` per ogni indice. Aggiunge solo diagnostiche nostre (per passo, per bin di anticipo, frequenze `y<=q_tau`), con le stesse formule. Formule/aggregazione in Experiments §3. Test: fixture di Experiments §3.1 identica fra wrapper e script; E0a con MASE = 1; target mascherati; soglia `abs(target) > 1`. Non sommare media di batch senza pesare. Test di allineamento index/quantile. Predizioni e metadati esportabili; no sort basato su ground truth.

Baseline E0a: ultimo indice raw, residual quantiles empirici per passo/indice stimati fit; q50 fissato a last, quantili inferiori/superiori eventualmente estesi fino a mediana e crossing loggato; baseline deterministica per point metrics. E0b: LightGBM con `objective=quantile, alpha=...` tre modelli per indice (9 totali, righe campione×giorno target), modello condiviso fra passi senza ordinali di acquisizione; feature causali e stesse informazioni delle reti, input come Experiments §4. Fit solo train interno. Sort dei tre quantili per riga se crossing e registrare tasso pre-sort. Evitare scaler/early stop su test. Riprodurre risultati interni su **nuovo split**; numeri preliminari della collega non sono test di uguaglianza né soglia da raggiungere obbligatoriamente. Baseline persistenza e LightGBM con meteo futuro ammesso sono riferimenti finali; registrare anche variante LightGBM past-only se serve a confronti diagnostici.

**Gate G2:** metriche testate con fixture; baseline su entrambe validation; CSV e artefatti; errore se scaler/split non corrispondono. Non procedere se NaN, shape o anomalie di matching non spiegati.

## 5. Fase 3 — Modelli neurali semplici e training loop (gate G3)

### 5.1 Moduli comuni

`quantile_head.py`: `NonCrossingQuantileHead`, input B×R×H, tre lineari, output B×R×3×3; modalità `residual=False/True`; inizializzazione output, softplus, inverse scale separato. `mlp.py`: QuantileMLP E1 e E2 stessa architettura, aggregati causali, past-only per confronto incrementale; versione con meteo futuro per confronto equo. `factory.py`: registry dei model_name; assert compatibilità config; model non legge file/scaler. Il forward riceve solo tensori permessi (features, last, query, mask), supervision separata. L'ancora viene utilizzata dalla head solo se residual=True; `last` può comunque essere inclusa tra feature storiche comuni.

### 5.2 Loop di training

1. Risolvere config, seed, device, load manifest/split/scaler e controllare hash.
2. Creare DataLoader fit shuffled con generator seed; validation senza shuffle; nessun calibration/test loader qui.
3. Costruire modello/AdamW. Iterare batch, spostare solo tensori richiesti, `model.train()`, `zero_grad(set_to_none=True)`, forward, masked pinball, check finite, backward, grad clip 1, step. Registrare batch saltati e gradient norm; se loss non finita fermarsi e salvare sample_id diagnostico.
4. Alla fine di ogni epoca: `eval()` + `torch.inference_mode()`, pred raw con inverse scaling, metriche per indice/passo e macro; log fit loss, val spaziale e temporale, lr, durata e memoria. Non ottimizzare su calibration.
5. Checkpoint best per pinball spaziale raw macro (minore è meglio); tie: prima epoca; patience 8 epoche senza miglioramenti >1e-8 (default numerico). Salvataggio atomico di state_dict, optimizer per resume, epoch, rng states, config, scaler, split hash. Alla fine ricaricare best, salvare predizioni validation e testare equivalenza dopo reload.
6. `run_id=experiment_id_seed_timestamp_or_hash` univoco, `status` success/fail, flag `synthetic`, log e config immutabile. Resume solo con stesso config/scaler/data; non confondere ripresa con nuovo seed.

### 5.3 Debug obbligatori

- Forward/backward su batch sintetico (CPU e acceleratore se disponibile), test di device/dtype.
- Sul generatore sintetico (§1.2) la loss deve scendere verso la pinball dell'oracolo e restare sotto quella della persistenza.
- Overfit su 64 finestre train fisse, senza dropout/weight decay per debug, curva deve scendere nettamente; nessuna pretesa di zero loss se task ambiguo. Si può iniziare su 64 finestre sintetiche, ma il gate richiede finestre reali.
- Smoke 2 epoche su 1000 finestre train, subset deterministico; output finiti, checkpoint/metriche e tempo misurati.
- E1→E2→E2F su fit completo e validation, stessi seed/feature. La mediana residuale iniziale uguale a persistence. Confrontare modelli ma non scambiare una performance negativa per bug automaticamente.

**Gate G3:** training riproducibile e debug passati; E1/E2 valutati con confronto persistence/LightGBM. Se non battono baseline investigare dati, loss, under/overfit e capacità; non bloccare per sempre E3 se pipeline corretta. Non usare il test per capire dove migliorare.

## 6. Fase 4 — Costruzione incrementale AgroMixer (gate G4)

Implementare in ordine E3, E4a, E4b, E5, E6. I dettagli dei controlli sono in Experiments §4; non cambiare insieme tipo di modello e disponibilità del meteo futuro senza un confronto separato.

| Passo | Codice da implementare                                                                                                                               | Test di accettazione                                                  |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- |
| E3    | GRU unica su griglia storica con meteo/calendario/maschere e indici sparsi; futuro con meteo mascherato, calendario noto, gather query; horizon head | padding invariance; causalità e assenza di meteo futuro              |
| E4a   | MLP slow distinta e GRU fast singola, meteo solo passato                                                                                             | stesso set informativo storico; verifica shapes 18→64 e GRU 23→64   |
| E4b   | concat meteo futuro perturbato, flag futuro, gather query                                                                                            | alterare giorni dopo query non altera output; niente target ordinal   |
| E5    | piramide causale 1/3/7, 3 GRU separate, media di V                                                                                                   | pooling numerico con mask, shape, missing totale, confronto una scala |
| E6    | attention dot-product 1 testa, query z+dt, keys/values scale                                                                                         | softmax su scale, pesi somma 1, invariance query, gather=dense        |

`pyramid.py` deve funzionare su x finito, missing flags e wx_valid; mai `NaN*0`. Validare output rispetto a un loop Python piccolo. `attention.py`: E5 ed E6 condividono value projection e shared head; nessuna normalizzazione/attention fra R; `return_attention` solo diagnostico, non necessario nel train. `agromixer.py`: `encode`, `predict_at`, `forward`, `predict_dense` opzionale. E3 ed E4a past-only conservano la sequenza giornaliera futura e il calendario noto, ma azzerano gli 8 valori meteo futuri e impostano i relativi missing flag a 1 prima di qualunque aggregazione o encoder. Gather ai giorni richiesti in tutti i modelli ricorrenti. E4b attiva solo meteo futuro perturbato e maschere reali, mantenendo invariato il percorso temporale e la head. In questo modo H4 misura il meteo futuro, non il numero di passi ricorrenti o la disponibilità del calendario. E2F è la stessa MLP residuale con aggregati meteo futuri attivi e costituisce il confronto neurale equo con E6.

Test `test_causality.py`: modello eval e input identico, modificare valori, maschere, Fourier dopo prima query; prima pred invariata. Aggiungere giorni/padding o cambiare numero di query; risultato query comune invariato. Dense vs gather su R arbitrario. Assert che indice richiesto sia reale. Alterare metadati non in input non altera nulla. Verificare passato/futuro flag. Test per aggregazione `k=1` identità sui giorni reali; `k=3` medie retrospettive, `k=7` start incompleto; CPU/MPS/CUDA se disponibili (skip con motivazione). Test backward su E6 e verifica gradiente non nullo dei blocchi con input non degeneri.

**Gate G4:** E3–E6 completati o fallimenti documentati, almeno 3 seed per confronto principale e report; nessun tuning su test; tutti i test di causalità superati. Se E6 non batte E4b/E5, conservare il migliore modello interno e raccontare l'ablation negativa. Non forzare E6 come finale.

## 7. Fase 5 — Varianti facoltative (gate G5)

Solo dopo G4 e se tempo disponibile. Ordine consigliato: capacità single-scale simile (diagnostica multiscala), E5b physical pooling, E6b lateral h0, E7 ffill, E8 masked reconstruction, E9 gradient. Nubi storiche e fill meteo separati e subordinati al protocollo. Ogni variante parte dal suo riferimento congelato (E5 o E6, secondo tabella esperimenti); non sommarle tutte. E8 usa pass pulito + masked ausiliario e non usa target futuri per ricostruire. E9 usa differenze corrette per intervalli temporali e maschera sulle coppie. Non aprire nuove famiglie (RevIN, CLIP, PDM/FMM, SAM) nel core. Se non c'è tempo, fermarsi a G4 e andare al finale.

**Gate G5:** ogni esperimento eseguito ha config, confronto, decisione e motivazione; se più modifiche sono mantenute, testare anche combinazione finale con validation e non assumere additività. Nessun allargamento della roadmap durante training.

## 8. Fase 6 — Freeze, refit, ensemble e calibrazione (gate G6)

Selezione modello su pinball spaziale macro raw, controllo temporale con tolleranza prefissata (Experiments §2). Congelare architettura, iperparametri, feature, split, criterio, numero seed e decisione su E10a/b prima dei test. Due scelte esplicite di refit: (A) riusare fit e checkpoint selezionati; (B) refit su tutte le finestre filtrate non riservate alla calibrazione (22 tile e 49.872 finestre, opzione a), tutti i periodi ammessi, usando numero epoche prefissato (mediana delle best epoch dei seed di tuning, almeno 1) e scaler rifatto sui dati di refit. **Default proposto B**, applicato a tutti i modelli finali che richiedono fit, incluse baseline; niente selezione su spatial/temporal val dopo refit. Se il tempo macchina misurato non basta per il refit di tutti i seed, scegliere A prima del freeze, applicarla a tutti i modelli e dichiararla. Conservare i 9 tile calibration mai usati per pesi/scaler/early stopping. Se cambia release, ricongelare l'intero protocollo prima di refit. Il confronto di validation rimane quello sui vecchi fit, non su refit che ha già visto tali aree.

E10a: 5 seed predefiniti, predizioni raw per sample_id e medesime query; verificarne l'allineamento prima della media dei quantili. Non mediare checkpoint o livelli non corrispondenti. E10b: CQR sui 9 tile di calibrazione, dopo ensemble; score per indice/passo, finite-sample correction, ordine verificato, coefficienti e n salvati. CQR non è tuning fino a 80%; non utilizzare calibration per scegliere architettura, seed, lambda o configurazione. Se si vuole validare la calibrazione prima dei test, definire un protocollo interno indipendente *prima* del freeze; la coverage sul calibration set usato per stimare s è descrittiva, non indipendente. Scelta di riportare raw+ensemble+CQR già dichiarata, nessun cherry-picking. Se n insufficiente o correzione non finita, riportare variante non disponibile per cella.

**Gate G6:** manifest finale con commit/tag, hash scaler e split, checkpoint per seed, baseline finali, coefficienti, versione metrica, flag feature, protocollo docenti, data freeze. Modello in inferenza non può ricalcolare statistiche. Test ordinamento e reload. Nessun test ufficiale ancora usato per scegliere.

## 9. Fase 7 — Valutazione finale e risultati (gate G7)

`evaluate.py` unico entrypoint autorizzato a caricare split ufficiali. Legge manifest congelato; confronta feature schema e versione release; rifiuta fake e run `synthetic`; non contiene `.fit()` o `.backward()`; `model.eval()`; applica scaler di ciascun modello; restituisce predizioni raw per sample_id e posizioni richieste. `predictions.parquet` o `.npz` con `sample_id`, date, y_raw, y_valid, last_raw, q10/q50/q90, indice/passo; formato e versione dichiarati; evitare duplicati di chiave senza deduplicare finestre reali. Metriche aggregabili via script comune. Eseguire benchmark persistenza, LightGBM, miglior modello singolo, ensemble e CQR previsti, e riferimento dei docenti se disponibile e comparabile (non usare pesi esterni senza autorizzazione). Eseguire ID/OOD-S/OOD-T una volta per configurazione congelata; se bug tecnico, documentare motivazione e invalidare/ripetere l'intero risultato senza tuning. Hidden test: stesso formato degli altri split (`.npz` + `.json` per area, con `target` e `target_mask`), aree come celle di latitudine. Comando predict riusabile anche senza labels, provato prima sul formato di OOD-S senza guardare le metriche.

Grafici: tabella per split×indice con metriche ufficiali; pinball/RMSE/coverage per lead time effettivo (bin predefiniti), step, area e stagione; ampiezza intervalli; curve di training; attenzione media per horizon (descrittiva), esempi selezionati con regola predefinita, non solo successi; ablation media±std seed, parametri e tempo. Analisi climatica solo dove label disponibili, non usata in train; OOD-S `unknown` secondo il piano. Conservare test raw con accesso limitato e non riutilizzarli per un nuovo ciclo di ricerca.

**Gate G7:** report riproducibile con numeri effettivi, versioni e limiti; comparazioni fair; se script ufficiale differisce, ricalcolare metriche di tutte le predizioni congelate, non ritrainare in risposta ai test.

## 10. Fase 8 — Consegna (gate G8)

README, PPTX e orale sono lavoro comune del gruppo, non divisi per ruolo ([Divisione del lavoro §9](DIVISIONE_LAVORO_APPRENDIMENTO.md)). README principale: task, struttura, setup, download/posizionamento dati, comandi audit/split/scale/train/evaluate, mapping output, config finale, risultati veri, caveat e fonti. `requirements.txt` con versioni verificate; repository senza dati o segreti; script end-to-end e README provati insieme da un clone pulito. Includere documenti architettura/roadmap/esperimenti/divisione del lavoro. PPTX 12 minuti (requisito slide), gruppo invariato, progetto 25% del voto; deadline da confermare. Scaletta per argomento, da decidere insieme: 1 min task, 1.5 dati/protocollo, 1 baseline, 3 architettura, 2.5 ablation, 2 risultati/incertezza, 1 conclusioni. Ognuno deve saper rispondere su qualunque parte. Slide backup: shape, causalità, limiti CQR e confronto capacità. Nessuna affermazione di novità/performance non verificata.

## 11. Divisione del lavoro e milestones

Il dettaglio (ore, settimane, fake, prestiti, teach-back) è in [Divisione del lavoro](DIVISIONE_LAVORO_APPRENDIMENTO.md); questa sezione ne riassume l'effetto sulla roadmap. Si dividono solo programmazione e valutazione; README, PPTX, orale, riunioni e domande ai docenti sono lavoro comune. Ogni area ha un **owner** che ne revisiona tutto il codice, ma alcuni moduli sono scritti da colleghi in **prestito**, così ognuno lavora su tutte e tre le aree.

| Owner (ruoli da assegnare) | Moduli scritti dall'owner                                                                                                          | Moduli dell'area scritti da altri                                     | Prestiti dell'owner in altre aree                                     |
| -------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------- |
| A — Dati                  | `schema`, `audit`, `split`, `dataset`, `collate`, `features` (aggregati, indici sparsi), ambiente e artefatti di refit | `scaling` (C), fake F-DATA (B)                                      | MLP E1/E2/E2F (`mlp.py`); bootstrap e analisi per tile; fake F-EVAL |
| B — Modelli/training      | `quantile_head`, `losses`, `train`, `predict`, `gru` (E3), `pyramid`, `attention`, `agromixer`, `factory`        | MLP E1/E2/E2F (A), E4a/E4b dual pathway (C), fake F-MODEL (C)         | analisi dell'attenzione, per anticipo e grafici finali; fake F-DATA   |
| C — Metriche/esperimenti  | `metrics`, `baselines` (E0a/E0b), `report`, `calibrate` (ensemble, CQR), `evaluate`                                      | bootstrap e analisi per tile (A), grafici finali (B), fake F-EVAL (A) | `scaling`; E4a/E4b; fake F-MODEL; E5c dalla riserva se E5 vince     |

Sviluppo parallelo da subito: dopo la riunione sul contratto (§1.2) ognuno lavora contro i fake e li sostituisce con i moduli reali quando passano i test di contratto. Restano dipendenze vere solo per i risultati (numeri dell'ablation, freeze, refit, test finali). Ogni PR ha un revisore di un'area diversa da quella dell'autore, e l'owner dell'area revisiona sempre; chi scrive un modulo non è l'unico a testarlo. Il pooling 1/3/7 lo scrive B e lo revisiona A. Nessun merge di moduli che cambiano schema o contratto senza aggiornare doc e test.

Milestones relative, non promesse temporali:

| Settimana | Gate                             | Contenuto                                                                                                                                                                                     |
| --------- | -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1         | G0, G1 parziale                  | contratto e fake; ambiente e `.gitignore`; audit, filtro dei 31 tile, manifest e split (opzione a); caricatore minimo e snapshot reale v0; testa e loss, metriche e E0a sviluppati sui fake |
| 2         | G1, G2, inizio G3                | overfit, smoke ed E0a sullo snapshot reale; dataset, collate, scaler e aggregati completi; E0a/E0b sulle validazioni; loop e checkpoint                                                       |
| 3         | G3, G4 (+ G5 se resta capacità) | E1/E2/E2F, E3–E6 con test di causalità; seed 42 e repliche 43/44; report, ensemble, CQR e bootstrap collaudati sui fake                                                                     |
| 4         | G6, G7; G8 in comune             | freeze, refit, ensemble e CQR, test autorizzati, analisi e grafici; README, PPTX e orale insieme                                                                                              |

Adeguare alle disponibilità del gruppo e ai tempi misurati nello smoke; se budget limitato rinunciare a varianti, non a test e riproducibilità. Il piano precedente suggeriva fine corso come deadline approssimativa; verificare annuncio ufficiale.

## 12. Definition of Done generale

- [ ] Protocollo versionato e chiarimenti esterni tracciati.
- [ ] Unica pipeline dati e metriche verificata con test sintetici e train reale; i fake restano solo come fixture/oracoli e nessun risultato proviene da run `synthetic`.
- [ ] Modello riproducibile senza informazioni future indebite e senza usare test nel tuning.
- [ ] Confronti E0a/E0b/E1–E6 (incluso E2F) con seed e risultati documentati (o motivo esplicito del mancato completamento).
- [ ] Freeze prima di test, calibration riservata, risultati e limiti CQR dichiarati.
- [ ] README, requirements, documenti, codice e presentazione; riproduzione da un altro computer.

**Limiti:** nessun training è stato eseguito per scrivere questa roadmap; tempi, configurazioni e struttura sono proposte implementative. Le domande ufficiali sulla release, metriche, feature e vento rimangono pendenti; non impediscono la costruzione delle basi ma devono essere risolte o dichiarate prima della valutazione finale.
