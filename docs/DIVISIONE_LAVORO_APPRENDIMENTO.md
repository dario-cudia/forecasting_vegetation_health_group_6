# AgroMixer — Divisione del lavoro orientata all'apprendimento

**Revisione 4 · 6 dicembre 2026 · proposta da discutere nel gruppo** · *Aggiornamento 06/12/2026: split interno deciso, opzione (a).*
**Novità della revisione 4:** recepisce l'email dei docenti, cioè il filtro sui 31 tile, lo script ufficiale delle metriche e il formato del test nascosto. Cambiano tre pacchetti e il totale resta di 47 ore a testa (§10.1).
**Sostituisce, se approvata:** `Proposta_divisione_lavoro_AgroMixer_v2.pdf` e la sezione "Divisione del lavoro" di [PIANO_AZIONE.md](PIANO_AZIONE.md) e di [Roadmap §11](AGROMIXER_ROADMAP.md).
**Non cambia:** architettura, protocollo, esperimenti e gate restano quelli di [Architettura](AGROMIXER_ARCHITECTURE.md), [Roadmap](AGROMIXER_ROADMAP.md) ed [Esperimenti](AGROMIXER_EXPERIMENTS.md).

## 0. In breve

Questo documento divide fra tre persone **solo la programmazione e la valutazione del modello**. README, presentazione PowerPoint, orale, riunioni e domande ai docenti si fanno tutti insieme e non sono divisi (§9).

La revisione 2 ottimizzava i tempi: ognuno lavorava solo nella propria area e aspettava il collega a monte. Questa revisione ha due obiettivi diversi.

1. **Ognuno impara un po' di tutto.** A fine progetto ciascuno deve saper spiegare dati, modelli e valutazione, e rispondere all'orale anche su parti scritte da altri.
2. **Nessuno aspetta.** Ogni dipendenza fra persone è coperta da un *fake*: un'implementazione finta, piccola e con la stessa interfaccia del modulo reale. Si lavora subito contro il fake e si passa al modulo vero quando arriva.

Come si ottiene:

- Ogni persona resta **owner** di un'area (A dati, B modelli, C valutazione). L'owner risponde della correttezza dell'area e ne revisiona tutto il codice, ma non scrive per forza ogni modulo.
- Ognuno svolge almeno **un compito reale in ciascuna delle altre due aree** ("prestito"), revisionato dall'owner di quell'area.
- I fake li scrive **chi non è owner dell'area**: per scrivere un fake bisogna capire il contratto dell'altro.
- Nella riunione settimanale comune c'è un **teach-back**: chi spiega un modulo è sempre qualcuno che non l'ha scritto.

Costo: **47 ore a testa di programmazione e valutazione**, 141 in totale, con 5–7 ore di riserva ciascuno. Il lavoro comune (§9) si aggiunge a parte, stimato in circa 14 ore a testa.

## 1. Owner, autori e prestiti

| Ruolo | Significato |
|---|---|
| **Owner** | Responsabile dell'area: revisiona ogni PR che la tocca, risponde alle domande, decide sui casi dubbi. |
| **Autore** | Chi scrive il modulo. Può essere l'owner oppure un collega in prestito. |
| **Prestito** | Compito reale svolto fuori dalla propria area. Ha un owner che lo revisiona e un'ora di affiancamento se serve. Le ore includono il tempo di studio. |
| **Fake** | Sostituto minimo di un modulo altrui, con la stessa interfaccia. Serve a sbloccarsi e poi resta come fixture nei test. |

Mappa di chi tocca cosa (ore, riserva esclusa):

| Persona | Dati | Modelli | Valutazione |
|---|---|---|---|
| **A** | **owner**: release, audit, filtro dei 31 tile, split, dataset, collate, aggregati, ambiente (31) | prestito: MLP E1/E2/E2F (4) | fake F-EVAL.2 (1) · prestito: bootstrap e analisi per tile (4) |
| **B** | fake F-DATA: batch sintetici e mini-NPZ (3) | **owner**: testa, loop, GRU, pooling, attenzione (34) | prestito: analisi dell'attenzione, per anticipo e grafici finali (5) |
| **C** | prestito: scaler (4) | fake F-MODEL (2) · prestito: E4a/E4b (3) | **owner**: wrapper delle metriche ufficiali, formato del test nascosto, baseline, report, ensemble, CQR (32) |

Quattro scelte rispetto alla rev. 2:

- **Le MLP passano ad A.** A costruisce i 136 aggregati e li usa direttamente: così B si alleggerisce e A impara testa, loss e training loop.
- **Lo scaler passa a C.** La trasformazione inversa è il cuore delle metriche in scala originale, e C impara la parte più delicata del preprocessing (leakage, statistiche solo sul fit).
- **Il pooling 1/3/7 torna a B**, come nella Roadmap. Un solo owner, nessuna doppia assegnazione. A lo revisiona.
- **I grafici finali passano a B.** B ha la settimana 4 più leggera e impara la parte di analisi dei risultati.

## 2. Il contratto comune (giorno 1)

Tutti i fake e i moduli reali rispettano lo stesso contratto, in [`src/contracts.py`](../src/contracts.py), con i test in [`tests/test_contracts.py`](../tests/test_contracts.py). **Bozza scritta da C il 06/12/2026, da approvare nella riunione iniziale**: chi cambia il contratto aggiorna insieme il file, i test e questa sezione. Sintesi:

```python
class Batch(TypedDict):
    veg: torch.Tensor           # B×18   float32
    last: torch.Tensor          # B×3    float32, scala dei target standardizzati
    wx: torch.Tensor            # B×L×23 float32 (8 meteo, 6 Fourier, 8 missing, 1 is_future)
    wx_valid: torch.Tensor      # B×L    bool, False sul padding (solo in coda)
    history_len: torch.Tensor   # B      long, solo indexing e controlli, mai feature
    future_len: torch.Tensor    # B      long, solo indexing e controlli, mai feature
    query_idx: torch.Tensor     # B×R    long, giorni futuri reali, strettamente crescenti
    horizon_days: torch.Tensor  # B×R    long, giorni interi > 0
    y: torch.Tensor             # B×R×3  solo supervisione; NaN solo dove y_valid è False
    y_valid: torch.Tensor       # B×R×3  bool
    y_raw: torch.Tensor         # B×R×3  solo valutazione, scala originale
    last_raw: torch.Tensor      # B×3    solo valutazione, scala originale
    sample_id: list[str]        # "split/area/riga", mai su GPU; area = tile ("29SND") o cella di latitudine ("45.25")

class QuantileModel(Protocol):  # obbligatorio solo forward; encode/predict_at facoltativi
    def forward(self, veg, last, wx, wx_valid, query_idx, horizon_days) -> torch.Tensor:
        """B×R×3×3: [batch, query, indice NDVI/GNDVI/EVI, quantile .1/.5/.9]."""

class TargetScaler(Protocol):
    def transform_targets(self, y_raw) -> torch.Tensor: ...
    def inverse_targets(self, y) -> torch.Tensor: ...         # indice sull'ultimo asse (...×3)
    def inverse_predictions(self, pred) -> torch.Tensor: ...  # indice sul penultimo (...×3×Q)

def check_batch(batch) -> None: ...              # chiavi esatte (future_noise rifiutato), shape, dtype,
                                                 # finitezza, padding in coda, query su giorni futuri reali
def check_model_output(pred, batch) -> None: ... # B×R×3×3, finito, quantili ordinati
def check_predictions(table) -> None: ...        # colonne, chiavi uniche, index, quantili ordinati, date ISO
def gather_days(states, query_idx, valid=None) -> torch.Tensor: ...
    # B×L×H → B×R×H; errore su indici fuori sequenza o su giorni di padding
```

Ogni violazione solleva `ContractError` con il nome della chiave o colonna. `gather_days` sta nel contratto perché serve a tutti i modelli ricorrenti: così chi costruisce una rete ricorrente in prestito (C con E4a/E4b) non dipende dal modulo GRU di B.

Tabella delle predizioni (formato unico per baseline, reti, ensemble e CQR), una riga per `(run_id, sample_id, query, index)`: `run_id, sample_id, query, index, target_date, horizon_days, q10, q50, q90, y_raw, y_valid, last_raw`. `query` è un intero 0…R−1, `index` una stringa fra `NDVI`, `GNDVI`, `EVI`, `target_date` una data ISO `YYYY-MM-DD`, quantili e target in scala originale.

**Metriche ufficiali.** Lo script dei docenti è `src/metrics.py`, spostato senza modifiche dalla radice (un test ne controlla l'hash), e fa parte del contratto. Il wrapper di C, `src/metrics_wrapper.py`, ricostruisce dalla tabella delle predizioni gli array `pred (N, 3, 3, 3)` e `target (N, 3, 3)`, con `NaN` dove `y_valid` è falso. La persistenza si ottiene da `last_observation()` sugli array grezzi del `.npz`. La metrica di selezione dei checkpoint è la media sui tre indici di `pinball_loss`.

**Regola:** gli stessi test di contratto girano sia sul fake sia sul modulo reale (test parametrizzati). Il modulo reale può sostituire il fake solo quando passa gli stessi test.

## 3. Catalogo dei fake

| Fake | Dove | Lo scrive | Sblocca | Rimpiazzato da | Fino a |
|---|---|---|---|---|---|
| **F-DATA.1** generatore di batch sintetici | `src/fakes/synthetic.py` | B | B (loop, modelli), C (metriche su batch) | dataset + collate di A | fine sett. 2 |
| **F-DATA.2** mini-tile NPZ/JSON nel formato reale, generati da script | `tests/fixtures/mini_tile/` | B | A (test del loader senza 1 GB di dati), test automatici | — resta come fixture | sempre |
| **F-DATA.3** 136 aggregati finti con lo stesso segnale | `src/fakes/synthetic.py` | B | C (E0b), A (prove della MLP) | aggregati di A | sett. 2 |
| **F-DATA.4** `IdentityScaler` | `src/fakes/scaler.py` | A | A (dataset prima dello scaler vero) | scaler di C | sett. 2 |
| **F-MODEL.1** `DummyPersistence`: q50 = last, offset fissi ±0,05 | `src/fakes/models.py` | C | C (valutatore, export), B (loop provato su un modello banale) | E0a e reti vere | resta nei test |
| **F-MODEL.2** cartella di una run finta (`run_manifest.json`, log, predizioni) | `tests/fixtures/fake_run/` | C | C (report), A (hash e repliche) | run vere | sett. 3 |
| ~~F-EVAL.1~~ pinball di riferimento | — | — | **Eliminato nella rev. 4:** B usa direttamente `selection_metric()` di `src/metrics_wrapper.py`, che chiama `metrics()` di `src/metrics.py`, per selezionare il checkpoint, e lo script ufficiale fa da oracolo nei test | — | — |
| **F-EVAL.2** predizioni finte di 5 seed + calibrazione | `tests/fixtures/fake_predictions/` | A | C (ensemble, CQR), A (bootstrap), B (grafici) | predizioni vere | sett. 3–4 |
| **Snapshot reale v0**: circa 1.000 finestre reali dei soli tile di fit, prodotte dal caricatore minimo con `IdentityScaler` | `runs/snapshots/real_v0/` (fuori da git, archivio condiviso) | A | B (overfit e smoke su dati reali), C (E0a su dati reali) | dataset completo con scaler di C | fine sett. 2 |

Lo snapshot reale non è un fake: contiene dati veri. Serve solo per debug, overfit e smoke, e nessun suo numero entra nelle tabelle. Prende finestre solo dai 13 tile di fit dell'opzione (a), così non tocca validazione, calibrazione o test.

### 3.1 Il generatore sintetico ha un segnale noto

F-DATA.1 non produce rumore puro. Il target dipende dal meteo con una formula nota, così i fake servono anche a imparare e a fare debug.

- Storia vegetativa: 3 osservazioni reali con trend, età casuali, lunghezze `Th` e `Tf` variabili, padding in coda.
- Meteo: 8 canali casuali, circa 5% mancanti con maschera, Fourier coerente con le date.
- Target: `y = last + 0.05 · media_7gg(pioggia fino al giorno della query) − 0.02 · media_3gg(temperatura) + rumore`.
- **Il meteo dopo il giorno della query non influenza `y`.** Il test di causalità è quindi verificabile per costruzione.
- Sono noti a priori la pinball della persistenza e quella dell'oracolo (formula vera più quantili del rumore). Una rete che funziona deve scendere fra le due.

Uso didattico: sul sintetico, E5 (scale 1/3/7) dovrebbe avvicinarsi all'oracolo più velocemente di E4b. È un controllo di sanità del codice, **non** un'evidenza scientifica, e non entra in nessuna tabella.

### 3.2 Regole di sicurezza sui fake

- I fake stanno solo in `src/fakes/` e `tests/fixtures/`. Si attivano solo da config esplicita (`data.source: synthetic`, `model.name: dummy_persistence`).
- Ogni run scrive `synthetic: true/false` nel `run_manifest.json`. Il report rifiuta di mescolare run sintetiche e reali.
- `evaluate.py` si ferma con un errore se riceve un fake o una run sintetica.
- I mini-tile sono generati da script, non copiati dai dati reali.

## 4. Meccanismi di apprendimento

1. **Fake incrociati (settimana 1).** Ognuno scrive il fake di un'area non sua. L'owner di quell'area lo revisiona entro 1 giorno lavorativo.
2. **Prestiti (settimane 2–4).** Due compiti reali per persona fuori dalla propria area. L'owner revisiona e, se serve, affianca per 1 h. Le ore del prestito includono la lettura della sezione di documentazione e del paper collegati (tabella §4.1).
3. **Review incrociata.** Ogni PR ha un revisore di un'altra area. Il revisore deve saper spiegare la PR: se non ci riesce, chiede chiarimenti nei commenti prima di approvare.
4. **Teach-back** nella riunione settimanale comune (§9): 10 minuti a testa su un modulo **non scritto da chi presenta**.

| Settimana | A spiega | B spiega | C spiega |
|---|---|---|---|
| 1 | contratto, insieme a tutti | contratto, insieme a tutti | contratto, insieme a tutti |
| 2 | testa a quantili e pinball loss (B) | metriche e persistenza E0a (C) | dataset, maschere e padding (A) |
| 3 | LightGBM E0b e crossing dei quantili (C) | scaler e aggregati causali (C, A) | training loop e checkpoint (B) |
| 4 | GRU, pooling 1/3/7 e attenzione (B) | ensemble e CQR (C) | filtro, split interno e assenza di leakage (A) |

La settimana 4 funziona anche da prova per le domande dell'orale.

### 4.1 Letture collegate ai prestiti

| Persona | Prestito | Leggere prima |
|---|---|---|
| A | MLP E1/E2/E2F | Esperimenti §4 (E1–E2F), Architettura §3.4 e §4; Contextformer (`docs/Papers/Contextformer.pdf`) per il residuo |
| A | Bootstrap e analisi per tile | Esperimenti §2.4 e §7 |
| B | F-DATA | `DATA/README.md`, Architettura §1.2 e §2, Roadmap §3.4 |
| B | Analisi dell'attenzione e grafici | Esperimenti §7; Show, Attend and Tell (`docs/Papers/Show_Attend_and_Tell.pdf`) |
| C | Scaler | Architettura §2.2, Roadmap §3.3 |
| C | F-MODEL ed E4a/E4b | Architettura §3.1–3.2, Esperimenti §4 (E4a, E4b); GRU (`docs/Papers/GRU.pdf`), SlowFast (`docs/Papers/SlowFast Networks.pdf`) |

### 4.2 Passaporto delle competenze

Prima dell'orale ognuno deve poter spiegare tutti i punti. Ogni punto si spunta con una prova: "l'ho scritto", "l'ho revisionato" oppure "l'ho spiegato al teach-back". L'owner dell'area fa una domanda di verifica.

| Area | Concetto | Owner che verifica |
|---|---|---|
| Dati | Perché `future_noise`, le nubi future e gli scaler dei test sono leakage | A |
| Dati | Maschere `True` = mancante, zero-fill dopo la normalizzazione, padding in coda | A |
| Dati | Filtro sui 31 tile con crop ≥ 60%, perché abbiamo scelto l'opzione di split (a) e non (b) o (c); cutoff `strict_nonoverlap` al 01/06/2019 | A |
| Dati | Scaler stimato solo sul fit; differenza fra scaler meteo, indici e target | A |
| Dati | `query_idx`, `horizon_days` e perché `future_start` non va usato | A |
| Modelli | Pinball loss e quantili ordinati con softplus | B |
| Modelli | Previsione residua: perché E2 parte dalla persistenza | B |
| Modelli | GRU unidirezionale, gather sul giorno richiesto e test di causalità | B |
| Modelli | Piramide 1/3/7 e attenzione sulle scale: cosa misurano E5 ed E6 | B |
| Modelli | La catena E1→E6: quale ipotesi isola ogni passo | B |
| Valutazione | Script ufficiale: MASE per indice contro la persistenza, pinball media sui quantili, CRPS = 2 · trapezio su .1/.5/.9 (non esatto), soglia sui target, `target_mask` | C |
| Valutazione | Coverage, ampiezza e CQR con i suoi limiti (exchangeability, finestre dipendenti) | C |
| Valutazione | LightGBM a quantili e crossing | C |
| Valutazione | Seed appaiati, bootstrap per tile, perché non si sceglie sui test | C |

## 5. Ore per persona (solo programmazione e valutazione)

### Persona A — owner Dati · 47 h

| Pacchetto | Tipo | Ore | Sett. |
|---|---|---:|---|
| Release, audit, manifest, filtro dei 31 tile e split (opzione a) | proprio | 10 | 1–2 |
| Dataset, maschere, query e collate (incluso `IdentityScaler` e snapshot reale v0) | proprio | 9 | 1–2 |
| Aggregati causali (136 colonne) e indici sparsi per E3 | proprio | 5 | 2 |
| Ambiente, `requirements.txt`, `.gitignore`, archivio condiviso, repliche e artefatti del refit | proprio | 7 | 1, 3 |
| F-EVAL.2: predizioni finte di 5 seed | fake | 1 | 1 |
| MLP E1/E2/E2F | prestito modelli | 4 | 3 |
| Bootstrap per tile, analisi per tile e stagione | prestito valutazione | 4 | 3–4 |
| Riserva | riserva | 7 | 3–4 |
| **Totale** | | **47** | |

### Persona B — owner Modelli · 47 h

| Pacchetto | Tipo | Ore | Sett. |
|---|---|---:|---|
| Testa a quantili e pinball loss | proprio | 4 | 1 |
| Loop, CLI, config, checkpoint, refit, inferenza senza etichette | proprio | 12 | 1, 2, 4 |
| GRU E3/E5/E6, pooling 1/3/7, attenzione, test di causalità | proprio | 11 | 2–3 |
| Overfit su 64 finestre, smoke, seed 42 di ogni config | proprio | 7 | 2–3 |
| F-DATA: batch sintetici, mini-NPZ, aggregati finti | fake | 3 | 1 |
| Analisi dell'attenzione e per anticipo effettivo | prestito valutazione | 3 | 4 |
| Grafici finali dei risultati | prestito valutazione | 2 | 4 |
| Riserva | riserva | 5 | 3–4 |
| **Totale** | | **47** | |

B impara la parte dati scrivendo F-DATA (formato NPZ grezzo, maschere, padding) e revisionando collate e aggregati di A. Il pooling 1/3/7 è a metà fra dati e modelli: lo revisiona A.

### Persona C — owner Valutazione · 47 h

| Pacchetto | Tipo | Ore | Sett. |
|---|---|---:|---|
| Wrapper dello script ufficiale `metrics.py`, fixture e test di equivalenza | proprio | 6 | 1–2 |
| Formato del test nascosto: valutatore e inferenza su aree a celle di latitudine e `target_mask` | proprio | 2 | 1 |
| Persistenza E0a e LightGBM E0b | proprio | 9 | 1–2 |
| Export, report delle run e freeze | proprio | 6 | 3–4 |
| Ensemble, CQR e valutazione finale | proprio | 9 | 3–4 |
| F-MODEL: `DummyPersistence` e run finta | fake | 2 | 1 |
| Scaler: fit, transform, inverse, test round-trip | prestito dati | 4 | 2 |
| E4a/E4b dual pathway | prestito modelli | 3 | 3 |
| Riserva | riserva | 6 | 3–4 |
| **Totale** | | **47** | |

**E5c (controllo di capacità)** si fa solo se E5 batte E4b. In quel caso lo svolge C, che ha già costruito E4a/E4b, con 3 h prese dalla propria riserva.

## 6. Piano settimanale (solo programmazione e valutazione)

| Settimana | A | B | C | Totale |
|---|---:|---:|---:|---:|
| 1 · Contratto e fake | 18 | 10 | 11 | 39 |
| 2 · I fake diventano reali | 11 | 12 | 12 | 35 |
| 3 · Modelli e confronti | 11 | 15 | 13 | 39 |
| 4 · Freeze e valutazione finale | 7 | 10 | 11 | 28 |
| **Totale** | **47** | **47** | **47** | **141** |

La settimana 4 è volutamente più leggera: lascia spazio al lavoro comune su README, PowerPoint e orale (§9).

### Settimana 1 — contratto e fake

| Ore | A | Ore | B | Ore | C |
|---:|---|---:|---|---:|---|
| 4 | Ambiente, `requirements.txt` provvisorio, `.gitignore`, rimozione di `DATA/` e `.DS_Store` dall'indice git, archivio condiviso per `runs/` | 3 | **F-DATA**: generatore sintetico con segnale noto, mini-NPZ, aggregati finti | 2 | **F-MODEL**: `DummyPersistence`, run finta |
| 9 | Inventario NPZ/JSON (2), manifest, filtro dei 31 tile e split dell'opzione (a) (4), controlli su schema, date e ID disgiunti (3) | 4 | Testa a quantili e pinball loss, provate su F-DATA | 4 | `metrics.py` spostato invariato in `src/metrics.py` e wrapper `src/metrics_wrapper.py` sulla tabella delle predizioni (2), fixture di Esperimenti §3.1 confrontate con lo script e test MASE = 1 per E0a (2) |
| 1 | **F-EVAL.2**: predizioni finte di 5 seed | 3 | Scheletro del training loop su F-DATA, con la metrica di selezione presa dallo script ufficiale | 3 | Persistenza E0a su F-DATA: quantili dei residui, mediana = last |
| | | | | 2 | **Formato del test nascosto**: mini-tile con nome a cella di latitudine e `target_mask` parziale; il valutatore li legge senza errori. Si controllano solo formato e shape |
| 4 | **Caricatore minimo e snapshot reale v0**: un tile di fit, maschere, date, padding, verifica delle query di `32TPS`; export di circa 1.000 finestre dei tile di fit | | | | |

A è più carico in settimana 1 di proposito: lo snapshot reale toglie a B e C l'attesa del dataset completo.

**Ordine di pubblicazione di B:** testa a quantili e pinball loss entro metà settimana, scheletro del loop entro fine settimana. Sono i due moduli da cui dipende il prestito di A.

**Prima di iniziare la settimana:** fatto. Il gruppo ha scelto l'opzione di split (a) il 06/12/2026 ([PIANO_AZIONE.md](PIANO_AZIONE.md), protocollo punto 2), registrata in `docs/protocol_decisions.md`.

**A fine settimana:** contratto testato su tutti i fake. Snapshot reale v0 nell'archivio condiviso. B mostra un training che scende verso l'oracolo sul sintetico. C mostra che il wrapper coincide con lo script ufficiale e il report sulla run finta. A consegna manifest e split congelati.

### Settimana 2 — i fake diventano reali

| Ore | A | Ore | B | Ore | C |
|---:|---|---:|---|---:|---|
| 1 | Chiusura dello split e registrazione delle questioni aperte | 7 | Loop: ottimizzazione, validazione, log (4), salvataggio e ripristino (2), metrica di selezione con l'API di C (1) | 2 | Metriche sul batch reale, dopo la trasformazione inversa |
| 5 | Dataset e collate completi su tutti i tile, con lo scaler di C appena pronto (`IdentityScaler` fino ad allora) | 3 | Overfit su 64 finestre dello snapshot reale v0, poi smoke | 4 | **Prestito: scaler**. Fit sul solo fit, inversione, round-trip. Sostituisce `IdentityScaler` |
| 5 | Aggregati causali a 136 colonne e indici sparsi E3, confrontati con casi a risultato noto | 2 | Primo modulo GRU per E3 | 6 | E0a sullo snapshot reale v0, poi E0a ed E0b sulle due validazioni (E0b prima su F-DATA.3, poi sugli aggregati reali) |

**A fine settimana:** batch reale verificato, con lo scaler di C. Checkpoint ricaricabile. Primi E0a/E0b sulle validazioni reali.

### Settimana 3 — modelli e confronti

| Ore | A | Ore | B | Ore | C |
|---:|---|---:|---|---:|---|
| 4 | **Prestito: MLP E1/E2/E2F** con testa, loss e loop di B, già pubblicati | 9 | E3, pooling 1/3/7 confrontato con un loop di riferimento, E5, E6, test di causalità | 3 | **Prestito: E4a/E4b** con `nn.GRU` standard, `gather_days` del contratto e la slow MLP; B li integra in `gru.py` durante la review |
| 3 | Repliche seed 43/44 delle config verificate; controllo di hash e config | 4 | Smoke e seed 42 di ogni configurazione; passaggio ad A di comandi e config | 5 | Export e report interno delle run (provati prima su F-MODEL.2) |
| 2 | **Prestito: bootstrap per tile**, sviluppato su F-EVAL.2 | 2 | Riserva | 4 | Ensemble e CQR sviluppati su F-EVAL.2, poi sulla validazione interna |
| 2 | Riserva | | | 1 | Riserva |

**A fine settimana:** tabella di ablation E0a–E6 con il seed 42 e le prime repliche. Valutatore, ensemble, CQR e bootstrap già collaudati sui fake.

### Settimana 4 — freeze e valutazione finale

| Ore | A | Ore | B | Ore | C |
|---:|---|---:|---|---:|---|
| 2 | **Prestito: analisi per tile e stagione** | 2 | Refit con epoche fissate, inferenza senza etichette | 1 | Freeze con A e B |
| 5 | Riserva | 3 | **Prestito: analisi dell'attenzione** (pesi, entropia) e per bin di anticipo | 5 | Refit delle baseline, ensemble, CQR, valutatore autorizzato su ID/OOD-S/OOD-T |
| | | 2 | **Prestito: grafici finali** (tabelle per split e indice, curve, esempi con regola fissata prima) | 5 | Riserva |
| | | 3 | Riserva | | |

**Ordine di chiusura:** freeze → refit → ensemble e CQR → manifest finale → test autorizzati. Se il tempo macchina del refit non basta, il piano di riserva è l'opzione A della Roadmap §8: riusare i checkpoint del fit per tutti i modelli, dichiarandolo.

## 7. Cosa resta una dipendenza vera

I fake eliminano le attese per **scrivere e provare il codice**. Non eliminano le attese per i **risultati**: questi richiedono dati reali e run complete.

| Dipendenza | Prima (rev. 2) | Ora |
|---|---|---|
| B aspetta il batch reale di A | settimana 1→2 | nessuna attesa: F-DATA.1 |
| B aspetta la metrica di C per il checkpoint | settimana 2 | nessuna attesa: script ufficiale dei docenti (rev. 4) |
| B aspetta il pooling di A | settimana 3, in serie | eliminata: owner unico (B) |
| C aspetta gli aggregati per E0b | settimana 2 | nessuna attesa: F-DATA.3 |
| C aspetta le predizioni per ensemble, CQR e report | settimana 3–4 | nessuna attesa: F-EVAL.2, F-MODEL.2 |
| A aspetta lo scaler per il dataset | — | nessuna attesa: `IdentityScaler` |
| B e C aspettano dati reali per overfit, smoke ed E0a | fine sett. 2 | inizio sett. 2: snapshot reale v0 di A |
| A (MLP) aspetta testa, loss e loop di B | — | nessuna attesa: B li pubblica in sett. 1, il prestito è in sett. 3 |
| C (E4a/E4b) aspetta la GRU di B | — | nessuna attesa: `nn.GRU` standard e `gather_days` del contratto |
| **Numeri della tabella di ablation** | run reali | **resta**: servono il dataset completo e run reali |
| **Freeze, refit, test finali** | fine progetto | **resta**: servono tutti i risultati |

## 8. Se il tempo non basta

L'apprendimento ha la precedenza, ma non a ogni costo.

**Regola sui prestiti.** Se un prestito supera le ore di oltre il 50%, o blocca qualcuno per più di 2 giorni lavorativi, l'owner affianca per 1 h. Se non basta, l'owner riprende il compito e chi era in prestito passa alla review. L'apprendimento continua tramite la review.

**Ordine dei tagli** se le stime si rivelano ottimistiche:

1. Varianti G5 ed E5c: già condizionali.
2. Bootstrap per tile: si riportano solo le differenze appaiate sui seed (−2 h ad A).
3. Analisi dell'attenzione ridotta alla media per bin di anticipo (−1 h a B).
4. Teach-back ridotto a 5 minuti a testa.

**Non si tagliano mai:** test di causalità, assenza di leakage, riproducibilità, freeze prima dei test.

**Instradamento dei bug** (invariato dalla rev. 2). Date, maschere e scala vanno ad A, con `sample_id` e indici attesi. NaN, gradiente, memoria e causalità vanno a B, con config, seed, device e batch. Metriche, unione dei seed e quantili vanno a C, con predizioni e fixture. Chi trova il guasto conserva il caso minimo come test.

## 9. Lavoro comune (non diviso)

Queste attività si fanno tutti insieme. Le ore sono una stima indicativa per persona, non un'assegnazione.

| Attività | Quando | Stima a testa |
|---|---|---:|
| Riunione iniziale sul contratto (`src/contracts.py`) | sett. 1 | 1 h |
| Riunione settimanale: 30 minuti di stato (ore spese, residue, blocchi) e 30 di teach-back | sett. 2–4 | 3 h |
| Domande ai docenti e `docs/protocol_decisions.md` | quando servono | 1 h |
| README e prova del progetto da un clone pulito | sett. 4 | 3 h |
| PowerPoint e prove dell'orale | sett. 4 | 6 h |
| **Totale indicativo** | | **circa 14 h** |

Per l'orale vale una sola regola: ognuno deve saper rispondere su qualunque parte del progetto, e il passaporto (§4.2) serve a questo. Divisione dei minuti e struttura delle slide si decidono insieme.

## 10. Cosa cambia rispetto alla revisione 2

| Tema | Rev. 2 | Rev. 3 |
|---|---|---|
| Obiettivo | Minimo tempo totale | Apprendimento distribuito, senza attese |
| Cosa si divide | Tutto, consegna compresa | Solo programmazione e valutazione |
| Ore divise | 48 a testa, riserva 4 | 47 a testa, riserva 5–7; lavoro comune a parte |
| Dipendenze | Sequenziali fra persone | Coperte da fake con contratto comune |
| MLP E1/E2/E2F | B | A (prestito) |
| Scaler | A | C (prestito) |
| Pooling 1/3/7 | A | B (owner unico, come nella Roadmap) |
| E4a/E4b | B | C (prestito) |
| Analisi dell'attenzione e grafici finali | C, in parte non assegnati | B (prestito) |
| Bootstrap per tile | Non assegnato | A (prestito) |
| E5c | Non a budget | C, dalla riserva, solo se E5 vince |
| README, PPTX, orale, riunioni | Divisi fra A, B e C | In comune (§9) |
| `.gitignore`, dati fuori da git, archivio condiviso per `runs/` | Non a budget | A, settimana 1 |
| Calendario | Diverso da Roadmap §11 | Questo documento; Roadmap §11 e `PIANO_AZIONE.md` da allineare dopo l'approvazione |

**Da decidere nel gruppo prima di iniziare:**

1. Dove girano le run (GPU locale, Colab, altro) e quale archivio condiviso usare per `runs/`.
2. Se riscrivere lo storico git per togliere i ~1 GB di `DATA/`. È irreversibile e richiede un nuovo clone per tutti. In alternativa basta toglierli dall'indice e accettare lo storico pesante.
3. Chi è A, chi è B e chi è C.
4. ~~Quale opzione di split interno usare: (a), (b) o (c).~~ **Deciso il 06/12/2026: opzione (a)**, con 13 tile di fit, 9 di validazione spaziale e 9 di calibrazione ([PIANO_AZIONE.md](PIANO_AZIONE.md), protocollo punto 2).

### 10.1 Cosa cambia nella revisione 4

| Tema | Rev. 3 | Rev. 4 |
|---|---|---|
| Dati di train | 84 tile, split 58/13/13 | 31 tile con crop ≥ 60%, split secondo l'opzione (a), (b) o (c) |
| Split di A | 9 h | 10 h: filtro e opzione scelta (+1 h) |
| F-EVAL di A | F-EVAL.1 + F-EVAL.2, 2 h | Solo F-EVAL.2, 1 h: F-EVAL.1 eliminato |
| Metriche di C | Scritte da zero, 8 h | Wrapper dello script ufficiale e test di equivalenza, 6 h |
| Formato del test nascosto | Non previsto | C, 2 h in settimana 1 |
| Selezione del checkpoint di B | Tramite F-EVAL.1, poi API di C | Script ufficiale fin dall'inizio |
| Passaporto | Split 58/13/13, CRPS trapezoidale | Filtro e opzione di split, metriche dello script ufficiale |
| Ore a testa | 47 | 47, invariate |
