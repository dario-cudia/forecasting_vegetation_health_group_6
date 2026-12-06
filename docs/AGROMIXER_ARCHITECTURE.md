# AgroMixer — Specifica architetturale e contratto dei dati

**Versione:** 2.0 · 28 novembre 2026 · Specifica di implementazione, non risultati sperimentali  
**Modello:** Causal Dual-Pathway Multiscale Quantile Forecasting  
**Documenti complementari:** [Roadmap implementativa](AGROMIXER_ROADMAP.md) · [Protocollo esperimenti](AGROMIXER_EXPERIMENTS.md)

## 0. Come leggere questa specifica

Questa specifica consolida le decisioni del gruppo contenute in `AgroMixer piano di realizzazione del progetto.md`, `AgroMixer_chiarimenti_finali.md` e `PIANO_AZIONE.md`, confrontate con le slide ufficiali, gli appunti `progetto.pdf` e il README di `DATA`. In caso di divergenza tra i precedenti piani interni, questa versione propone un contratto unico. Le regole dei docenti prevalgono sempre. Le dimensioni, i default implementativi e le soglie sperimentali sono scelte progettuali iniziali, non prescrizioni del corso né prestazioni dimostrate.

- **CORE:** componente da implementare per il candidato AgroMixer E6; la sua permanenza nel modello finale dipende dalla validation.
- **BASELINE:** componente necessario al confronto sperimentale.
- **OPZIONALE:** modulo da implementare solo dopo il core, senza cambiare il contratto di output.
- **DA CONFERMARE:** questione di protocollo ufficiale, non un motivo per bloccare il codice preliminare.

Non è una nuova versione ufficiale di TimeMixer, né una replica di SlowFast, Contextformer o AgriMatNet. È una combinazione di principi adattati al forecasting di indici aggregati. Non si utilizzano immagini, CNN visive, testi, dati esterni o pesi preaddestrati nel core. L'effettiva novità scientifica non è dimostrata.

## 1. Task, input consentiti e output

Per ogni finestra il modello riceve tre acquisizioni storiche clear-sky di NDVI, GNDVI, EVI, dati meteorologici giornalieri storici, previsioni meteorologiche giornaliere già perturbate e calendario. Deve produrre i quantili 0.1, 0.5, 0.9 per ciascun indice alle tre acquisizioni future clear-sky fornite. Q50 è la mediana, non la media; q10–q90 è un intervallo predittivo centrale nominale dell'80%, non un intervallo di confidenza sulla media.

Output ufficiale: `pred[B, 3, 3, 3]`, assi nell'ordine **batch, acquisizione, indice (NDVI/GNDVI/EVI), quantile (0.1/0.5/0.9)**. Ogni finestra ha 27 predizioni. Il modello supporta anche `pred[B, R, 3, 3]` per un numero arbitrario R di giorni richiesti. Non ricostruire le finestre, non sostituire le tre date con orizzonti fissi, non deduplicare righe degli split ufficiali e non troncare i campioni lunghi ai 14 giorni indicativi delle slide.

**Research question:** Can horizon-aware multiscale meteorological representations improve probabilistic vegetation forecasting and generalization under spatial and temporal distribution shifts?

Ipotesi: la vegetazione ha uno storico molto sparso, mentre il meteo presenta dinamiche giornaliere e cumulative; rappresentazioni meteorologiche su più scale, fuse in modo dipendente dall'orizzonte e dallo stato vegetativo, possono migliorare le predizioni rispetto a persistenza, LightGBM e reti a scala unica. Il risultato può essere negativo.

### 1.1 Split e fonti di verità

| Split logico | Cartella | Conteggio locale riportato | Ruolo |
|---|---|---:|---|
| train | `train_multi_output_clear_sky` | 104699 (55.298 dopo il filtro sui 31 tile crop ≥ 60%) | fit, validation interne, calibrazione, solo sui tile filtrati |
| id | `val_chopped_multi_output_clear_sky` | 3336 | test finale |
| ood-s | `ood-s_chopped_multi_output_clear_sky` | 25576 | test spaziale finale |
| ood-t | `ood-t_chopped_multi_output_clear_sky` | 6511 | test temporale finale |

Il professore ha corretto il periodo train a **2017–2020** (comunicazione del gruppo). Le slide originali indicano 55338 campioni train, 25619 OOD-S e 6512 OOD-T. L'email dei docenti chiarisce che il train va filtrato sui tile con almeno il 60% di terreno coltivabile (`train_tiles_crop60.txt`), da cui le 55.298 finestre; i test non si filtrano. `val_chopped` è lo split ID. Gli split secondo `PIANO_AZIONE.md` non condividono i CSV sorgente, mentre ID e OOD-T condividono tile con train ma non minicubi. Non è una verifica indipendente della non sovrapposizione geografica. Non usare test per selezione, normalizzazione, stima di residui o calibrazione. I dettagli del nuovo split interno sono in Roadmap §3.

### 1.2 Mappa delle feature raw (zero-based)

Verificata anche sul JSON del tile train `32TPS`; il loader deve validare i nomi su ogni archivio invece di fidarsi soltanto delle posizioni.

| Colonne | Nomi | Core |
|---|---|---|
| 0–7 | `wind`, `humidity`, `solar_irradiance`, `rainfall`, `pressure`, `avg_temperature`, `min_temperature`, `max_temperature` | storia e futuro perturbato |
| 8–10 | `thick_clouds`, `thin_clouds`, `clouds_shadows` | escluse nel core; storico opzionale; futuro escluso salvo autorizzazione esplicita e protocollo appropriato |
| 11 | `day_of_year` | non usato direttamente; conservato nei dati raw |
| 12–17 | `day_of_year_fourier_sin_1`, `day_of_year_fourier_cos_1`, analoghi `_2`, `_3` | calendario storico e futuro |
| 18–20 | `target_history_avg_NDVI_clear_sky`, `target_history_avg_GNDVI_clear_sky`, `target_history_avg_EVI_clear_sky` | solo tre righe reali storiche |

Target JSON: `avg_NDVI_clear_sky`, `avg_GNDVI_clear_sky`, `avg_EVI_clear_sky`. Gli `.npz` sono raw, con array object per sequenze variabili. `allow_pickle=True` solo per il dataset locale fidato; mai per file arbitrari. Chiavi rilevanti: `history`, `history_mask`, `history_timestamps`, `future`, `future_mask`, `future_timestamps`, `target`, `target_mask`, `target_timestamps`, `future_target_positions`. Non leggere `future_noise` nella pipeline: permetterebbe di ricostruire il meteo reale. `climate`, ID area, CSV e date assolute di identificazione sono metadati, non feature neurali. Fourier è l'unica rappresentazione calendariale di stagione nel core. Non usare indici futuri nemmeno se presenti nelle colonne.

**Condizione accademica:** le slide consentono selezione e feature derivate, mentre nella spiegazione orale il docente raccomanda di mantenere le feature. Le esclusioni e le pendenze/medie mobili qui proposte devono essere confermate; conservare le 21 colonne nel livello raw e rendere configurabile la selezione. Non aggiungere nubi future per risolvere l'ambiguità: possono rivelare acquisizioni serene. Il chiarimento del 27/11 riportato nel piano consente solo riempimenti causali: nessun valore successivo per riempirne uno precedente.

## 2. Preprocessing e invarianti

### 2.1 Tempo: non confondere giorni con acquisizioni

Sia `Th=len(history)` e `Tf=len(future)`. Definire `origin` come ultimo timestamp storico; `last_obs_date` è l'ultima data con tutti e tre gli indici reali. Usare date effettive (`datetime64[D]`) e verificare frequenza giornaliera, unicità, ordine, assenza di interruzioni e contiguità tra history e future. Non usare `metadata.future_start` per inferire il primo giorno della matrice future: in un record ispezionato `future_start` è 23/06/2018, ma `future_timestamps[0]` è 19/06/2018. Se le sequenze non sono contigue, interrompere con un messaggio e decidere esplicitamente una reindicizzazione causale; non correggere silenziosamente.

- `obs_idx` = righe di history in cui tutti e tre gli indici sono finiti e non mascherati. Verificare 3 righe e coerenza tra le maschere dei 3 indici. Se il vincolo fallisce, segnalare la finestra; non alterare il dataset senza decisione documentata.
- `ages[i] = (origin - history_timestamps[obs_idx[i]]) / giorno`.
- `pos = future_target_positions`, zero-based in future; verifica `future_timestamps[pos] == target_timestamps`, ordine crescente, `0 <= pos < Tf`.
- `query_idx = Th + pos` nella sequenza concatenata senza padding intermedio.
- `horizon_days = (future_timestamps[pos] - last_obs_date) / giorno`, positivo. Equivale ad `ages[-1]+pos+1` soltanto se future inizia il giorno successivo a origin e i timestamp sono contigui.
- Le posizioni dei target e il loro numero ordinale **non sono feature**. Il predictor deve funzionare per qualunque giorno richiesto, anche senza ground truth. L'adapter di training/eval usa le date reali esclusivamente per selezionare i giorni da confrontare.

### 2.2 Scaler

Durante tuning, statistiche calcolate solo sul fit (non validation, calibrazione o test), esclusivamente su valori finiti e non mascherati, prima di riempimenti/aggregazioni. Media e varianza popolazione (`ddof=0`), accumulo float64, epsilon `1e-5`. Default esplicitato per questa specifica: un solo scaler meteo per passato e futuro, stimato sui valori storici del fit (meteo osservato); questo evita due riferimenti differenti attraverso il confine. Le feature vegetative sono scalate sulle osservazioni storiche reali del fit, separatamente dai target. I target usano il proprio scaler, stimato sui soli target validi del fit. Salvare nome, ordine, trasformazione, numero di valori, media, varianza, epsilon e hash dello split. Se una colonna non ha valori validi, fallire con diagnostica; varianza zero è gestita dall'epsilon.

| Categoria | Trasformazione |
|---|---|
| 8 meteo | `asinh((x-mu)/sqrt(var+eps))` |
| 3 indici storici | `(x-mu_hist)/sqrt(var_hist+eps)` |
| target e ancora residua | `(y-mu_target)/sqrt(var_target+eps)` |
| Fourier, maschere, flag | invariati |
| età / orizzonte | giorni divisi per 30 (nessun clipping) |

Gli scaler dei test sono vietati. Lo scaler del train distribuito è un'alternativa prevista dalle slide, ma non usarlo in tuning perché include i subset riservati; non confondere l'opzione ufficiale `standardization_arcsinh` con la scelta lineare degli output qui adottata. Al refit finale stimare nuovamente solo sui dati utilizzati per aggiornare i pesi; congelare poi scaler e checkpoint insieme. Non ricalcolare in inferenza.

### 2.3 Missingness, padding e default V1

Nei file `True=missing`. Internamente `wx_missing=1` per valore meteo mancante, `wx_valid=1` per giorno reale (0 per padding), `y_valid=1` per target osservato. Validità numerica = `~raw_mask & isfinite(raw)`. Segnalare disaccordi tra mask e NaN in audit; nessuna sostituzione dei valori reali pari a zero. Il vento a zero resta zero finché i docenti non confermano una codifica differente. Nessun `NaN` arriva a GRU, MLP o aritmetica della loss. Nelle feature meteorologiche normalizzate la V1 usa zero-fill, con maschera originaria conservata. Non interpolare gli indici: il ramo slow legge le tre righe reali. Il forward fill è una variante causale ammessa, applicata separatamente a history/future senza attraversare finestre, e mai sui target; mantenere i flag originali. Per la variante E7 usare gli indici storici forward-filled e non quelli futuri. Non utilizzare interpolazione lineare o spline bidirezionale in base al chiarimento del 27/11.

Padding esclusivamente in coda dopo avere concatenato history e future per campione. Il collate non deve paddare history e future separatamente prima di concatenare. Padding di valori = 0, mask meteo = 1, `wx_valid=0`. Mai utilizzare l'ultimo stato della sequenza padded; solo gather su giorni reali. Nella media mobile validità = giorno reale AND valore disponibile. In loss/metriche selezionare target validi **prima** di operazioni aritmetiche (`NaN*0` resta NaN). Un batch senza target validi viene saltato con log, non interpretato come loss zero.

### 2.4 Contratto Dataset / modello

B batch, L massimo `Th+Tf` nel batch, R numero giorni interrogati (3 per task). Dtype float32 per feature/target, bool per mask, long per indici e giorni interi. Tutto l'input numerico al modello finito. Il contratto eseguibile è `src/contracts.py` (`Batch`, `check_batch`): le chiavi sono esattamente quelle della tabella, e una chiave in più (per esempio `future_noise`) è un errore.

| Chiave | Shape batch | Semantica |
|---|---|---|
| `veg` | B×18 | 9 valori standardizzati, 3 età scalate, 6 pendenze |
| `last` | B×3 | ultimi indici standardizzati con scaler dei target |
| `wx` | B×L×23 | 8 meteo, 6 Fourier, 8 missing flag, 1 is_future |
| `wx_valid` | B×L | giorno reale; padding solo in coda |
| `history_len`, `future_len` | B | lunghezze reali, solo indexing/collate e controlli, non feature |
| `query_idx` | B×R | indici di lettura in L, su giorni futuri reali, strettamente crescenti; non embedding |
| `horizon_days` | B×R | giorni interi > 0 dall'ultima osservazione reale |
| `y` | B×R×3 | target standardizzati, solo supervisione; NaN ammesso solo dove `y_valid` è falso |
| `y_valid` | B×R×3 | validità target |
| `y_raw`, `last_raw` | B×R×3, B×3 | evaluation/persistence in scala originale, non forward |
| `sample_id` | lista B | `split/area/riga`, non forward |

I metadati (CSV, timestamp, clima) non viaggiano nel batch: si recuperano dal `sample_id` quando servono per analisi o export.

`wx[...,0:8]` = meteo; `8:14` = Fourier; `14:22` = mask missing; `22` = flag futuro (0 history, 1 future). Il core non usa lunghezza totale o metadati per produrre rappresentazioni. `query_idx` e `horizon_days` devono riferirsi alla stessa data. In modalità traiettoria giornaliera usare R variabile e query mask o un campione per volta; non aggiungere ordinali del target. Per i baseline congiunti E3 mantenere anche `veg_daily_sparse`, B×L×6 (3 valori standardizzati solo dove reali, 3 mask); futuro sempre non osservato, nessun target. Eventuali estensioni modificano soltanto i canali configurati, non l'ordine di output.

## 3. Architettura CORE E6, end-to-end

```mermaid
flowchart TD
    V[3 acquisizioni reali: 18 feature] --> S[Slow encoder: MLP 64]
    V --> R[Ultimo indice: scaler target]
    W[Meteo passato e futuro: 23 canali] --> P[Piramide causale 1/3/7 giorni]
    P --> G1[GRU 1 giorno]
    P --> G3[GRU 3 giorni]
    P --> G7[GRU 7 giorni]
    G1 --> Q[Gather dei giorni richiesti]
    G3 --> Q
    G7 --> Q
    S --> A[Attention sulle scale]
    Q --> A
    H[Orizzonte in giorni] --> A
    A --> M[MLP condivisa 128]
    S --> M
    H --> M
    M --> T[3 head lineari per indice]
    T --> O[Residual + softplus offsets]
    R --> O
    O --> Y[Output B x R x 3 x 3]
```

La piramide opera su finestre mobili della stessa griglia giornaliera, non su sequenze downsampled di lunghezze diverse. La GRU è ricorrente nell'elaborazione del meteo ma **non autoregressiva sui target vegetativi**: nessun quantile predetto viene reinserito per calcolare il successivo, niente teacher forcing. Le date richieste sono interrogazioni di una funzione di previsione, non informazioni sulle condizioni di osservazione.

### 3.1 Slow encoder (ispirazione SlowFast)

Input ordinato: `flatten(y_hist_std[3,3])` in ordine acquisizione→indice, `ages/30` (3), `flatten(slopes[2,3])` in ordine intervallo→indice. `slopes = (v[i+1]-v[i]) / delta_days` nello spazio standardizzato delle feature storiche, moltiplicato per 30 per esprimere variazione per 30 giorni. Non dividere per zero; date strettamente crescenti. Totale 9+3+6=18. Non usare dati sintetici per incrementare il numero di osservazioni.

`Linear(18,64) → GELU → Dropout(0.1) → Linear(64,64) → GELU` → `z_v[B,64]`. GELU è un default implementativo. MLP scelta perché la sequenza reale ha soltanto tre punti; confrontare con GRU slow soltanto se resta tempo. Il vettore riassume livello assoluto, cambiamenti e distanza temporale. L'ancora `last` bypassa la MLP e usa le statistiche dei target, non quelle di `veg`. Il core non condiziona direttamente le GRU tramite z_v; la fusione avviene a valle.

### 3.2 Fast encoder e piramide (ispirazione TimeMixer)

Input `wx[B,L,23]` con passato e futuro concatenati. Un unico percorso temporale per scala condivide i pesi tra giorni passati e futuri; il flag distingue dati osservati da previsioni perturbate. Non esiste un secondo decoder GRU separato nel core. Per `k ∈ {1,3,7}`, definire per feature meteo `j`:

```text
valid[t,j] = wx_valid[t] AND NOT wx_missing[t,j]
count_k[t,j] = sum(valid[u,j], u=max(0,t-k+1)..t)
mean_k[t,j] = sum(wx[u,j] * valid[u,j]) / max(count_k[t,j],1)
missing_k[t,j] = (count_k[t,j] == 0)
```

Media mobile nello spazio normalizzato per E5/E6, causale, senza finestre centrate. Se non ci sono valori validi, media=0 e `missing_k=1`; all'inizio utilizzare i soli giorni esistenti. Per mantenere 23 canali, i flag missing del ramo k indicano validità della media aggregata (scala 1 coincide con mask originale); non aggregare Fourier o flag futuro. La mask daily originale rimane disponibile nel batch e nel ramo 1. La frazione valida per finestra e aggregazioni fisiche sono estensioni E5b, non parte del core. Azzerare i giorni di padding e marcarli mancanti. Non confondere media di valori standardizzati e arcsinh con media in unità fisiche.

Implementazione suggerita: `conv1d` raggruppata per canale con padding sinistro k−1 oppure cumsum con differenze; kernel/dtype/device derivati da x; test equivalenza con loop di riferimento. Non calcolare media su padding né sui giorni successivi. Costruire le finestre anche a cavallo del confine history/future, usando esclusivamente il passato disponibile e il meteo futuro perturbato fino al giorno interrogato.

Per ciascuna scala, `nn.GRU(input_size=23, hidden_size=64, num_layers=1, batch_first=True, bidirectional=False)`; parametri distinti e hidden iniziale zero. Dropout interno GRU a singolo layer = 0; eventuale dropout esplicito sulla fusione, non fingere che il parametro dropout della GRU a uno strato agisca. Uscita `H_k[B,L,64]`. Le tre sequenze mantengono lo stesso indice giornaliero. La GRU è causale rispetto ai giorni meteorologici. Il padding in coda non altera stati precedenti; se si usa packing, ripristinare `total_length=L`. Per l'efficienza si può evitare il calcolo dei giorni successivi all'ultimo giorno richiesto, senza fornire tale lunghezza alla head.

### 3.3 Gather e Horizon-Aware Scale Attention (ispirazione Show, Attend and Tell)

Gather per campione lungo l'asse L, verificando che tutti gli indici validi puntino a giorni reali. Si ottiene `S[B,R,3,64]`, asse scale in ordine (1,3,7). La head non vede il resto della sequenza né la lunghezza totale. Orizzonte: `e = Linear(1,16)(horizon_days/30)` → B×R×16. Non usare embedding del passo 1/2/3 o future_end, né attenzione tra giorni richiesti.

Proiezioni: `Q = Linear(80,64)(concat(z_v broadcast, e))` → B×R×64; `K=Linear(64,64)(S)`, `V=Linear(64,64)(S)`, condivise fra scale, B×R×3×64. Un'unica testa, dot product scalato:

```text
scores[b,r,k] = dot(Q[b,r], K[b,r,k]) / sqrt(64)
alpha = softmax(scores, dim=scale)
context[b,r] = sum_k alpha[b,r,k] * V[b,r,k]
```

`alpha[B,R,3]`, somma unitaria su scale, `context[B,R,64]`. Non applicare softmax sull'asse R o indice. E5 utilizza **la stessa proiezione V** e `alpha=1/3` fisso, senza Q/K; E6 modifica solo la fusione. I pesi possono essere estratti in modalità eval per analisi descrittiva, non sono evidenza causale né garantiscono che scale lunghe siano più importanti a orizzonti lunghi. Anche un ramo giornaliero GRU può rappresentare fenomeni di lungo periodo: le scale sono viste filtrate, non bande di frequenza disgiunte.

### 3.4 Shared head + tre head per indice

Concatenare `context[B,R,64]`, `z_v` broadcast B×R×64 e `e[B,R,16]`: 144 feature per giorno. `Linear(144,128) → GELU → Dropout(0.1) → Linear(128,128) → GELU`. Tre `Linear(128,3)` indipendenti producono `raw[B,R,3,3]` in ordine `(delta,a,b)` per indice. Il backbone e le head sono condivisi fra tutti i giorni. Tre layer lineari separati sono matematicamente equivalenti a un'unica lineare 128→9 con gruppi di righe; non attribuire a questa scelta un vantaggio scientifico autonomo o una derivazione specifica da Mask R-CNN.

Residual prediction (Contextformer-inspired):

```text
q50 = last[:,None,:] + raw[...,0]
q10 = q50 - softplus(raw[...,1])
q90 = q50 + softplus(raw[...,2])
pred = stack([q10,q50,q90], dim=-1)
```

Quantili ordinati per costruzione, nessun sigmoid/tanh/clipping nel core. Lo spazio di output è lineare standardizzato: `pred_raw = pred * sigma_target + mu_target` con broadcasting B,R,indice,quantile, monotona per sigma positivo. La variazione reale vale `sigma_target * delta`. Per inizializzazione residuale, pesi e bias della riga delta a zero (persistenza mediana iniziale); offset bias impostati a `softplus_inverse(0.5)` e pesi iniziali piccoli o zero per partire da intervalli non degeneri (default di implementazione). Applicare uguale inizializzazione alle head dei controlli dove compatibile. Non promettere intervalli fisicamente plausibili automaticamente; eventuale clipping va trattato come scelta esplicita validata, non postprocessing nascosto.

### 3.5 Forward di riferimento (pseudocodice)

```python
# Non è codice eseguibile completo. I moduli sono istanziati una volta in __init__.
def forward(veg, last, wx, wx_valid, query_idx, horizon_days):
    z = slow_mlp(veg)                         # B,64
    e = horizon_linear(horizon_days[..., None] / 30.0)  # B,R,16
    h = []
    for k, gru in zip(scales, grus):
        xk = causal_pyramid(wx, wx_valid, k)  # B,L,23
        states, _ = gru(xk)                   # B,L,64
        h.append(gather_days(states, query_idx))
    S = stack(h, dim=2)                       # B,R,S,64
    zv = z[:, None, :].expand(-1, query_idx.size(1), -1)
    context, alpha = scale_fusion(S, zv, e)   # B,R,64 / B,R,S
    u = shared_mlp(cat([context, zv, e], dim=-1))
    raw = stack([head(u) for head in heads], dim=2)
    q50 = last[:, None, :] + raw[..., 0]
    return stack([q50-softplus(raw[...,1]), q50,
                  q50+softplus(raw[...,2])], dim=-1)
```

Interfaccia esterna raccomandata: `encode(veg, wx, wx_valid)` restituisce z e stati; `predict_at(encoded, last, query_idx, horizon_days)` interroga giorni; `forward` compone le due. `y`, `target_mask`, `target_timestamps`, numero di acquisizione, metadati non entrano nei blocchi di apprendimento. In training adapter può usare `future_target_positions` per costruire query_idx; se il docente richiede gather **dopo** il forward, chiamare `predict_at` su tutti i giorni futuri e selezionare esternamente. Le due modalità sono equivalenti in eval a tolleranza numerica se non ci sono operazioni tra query, normalizzazione fra query o dropout attivo; test obbligatorio.

### 3.6 Dimensioni e costo

| Modulo | Shape output |
|---|---|
| slow | B×64 |
| piramide | B×L×23 per scala |
| GRU | B×L×64 per scala |
| gather | B×R×3×64 |
| orizzonte | B×R×16 |
| attention | B×R×64, pesi B×R×3 |
| shared MLP | B×R×128 |
| heads e quantili | B×R×3×3 |

GRU standard PyTorch a uno strato: `3H(C+H)+6H` parametri per scala, con C=23, H=64 → 17.088 per scala, 51.264 per tre. Numero totale da misurare nel codice (`sum(p.numel() for p in model.parameters() if p.requires_grad)`); le formule non includono MLP, attention o estensioni. Costo ricorrente cresce con L e numero scale, attenzione cresce con R×3, non L². Per il controllo di capacità, la GRU singola da H circa 120–123 ha un numero di parametri ricorrenti simile alle tre H=64, ma va confrontato il totale effettivo dopo adattamento della proiezione a 64 (Experiments §5).

## 4. Loss, training e postprocessing

Pinball per target normalizzato `e=y-q`, `max(tau*e,(tau-1)*e)`; media su tutte le combinazioni valide target/quantile. Quantili `[.1,.5,.9]` sul device/dtype di pred. Implementare selezione booleana `pred[y_valid]`, `y[y_valid]` prima dell'aritmetica; shape Nvalid×3. Non normalizzare separatamente ogni batch in fase di valutazione: accumulare numeratori e denominatori o predizioni globali. La loss lineare standardizzata pesa gli errori raw per `1/sigma_target` per indice; la selezione usa la macro pinball raw con uguale peso per indice, passo e quantile (vedi Experiments). No MSE ausiliaria, pesi per orizzonte o gradient loss nel core.

Default: AdamW lr 1e-3, weight decay 1e-4; batch 256 (ridurre solo per memoria, registrare); fino a 60 epoche, patience 8, grad norm clip 1.0; dropout 0.1 nelle MLP; no scheduler iniziale, float32; 3 seed appaiati. Il best checkpoint minimizza pinball spaziale raw, non la loss train. Validazione temporale come guardrail. Early stopping e tuning solo su subset interni, calibrazione separata.

**Ensemble (E10a):** addestrare 5 seed della configurazione selezionata, stesso protocollo; fare media aritmetica dei quantili in unità originali (Vincentization). Preserva l'ordinamento se ogni membro è ordinato; non equivale ai quantili della miscela delle distribuzioni e non garantisce coverage. Non scegliere a posteriori i seed migliori.

**CQR (E10b):** su aree riservate e modello/ensemble definitivo, score `max(q10-y, y-q90)` per indice e passo, in scala originale. Per n score finiti, alpha=.2, `k=ceil((n+1)*.8)` (ordine statistico 1-based); correzione s= k-esimo score ordinato, senza interpolazione. Se n=0 o k>n, dichiarare correzione non disponibile (teoricamente +∞ nel secondo caso); non inventare campioni. Intervallo `[q10-s,q90+s]`, q50 invariato; s può essere negativo. Se crossing rispetto a q50, estendere estremi a q50 (`lower=min(lower,q50)`, `upper=max(upper,q50)`), registrare frequenza di modifica. Conservare 9 coefficienti per i tre passi ufficiali e indici; per traiettorie giornaliere generiche non applicare arbitrariamente coefficienti per passo. Garanzia marginale classica richiede exchangeability; qui finestre sovrapposte e OOD la mettono in discussione. Coverage, ampiezza e pinball/CRPS prima e dopo; non calibrare su test. CQR calibra l'intervallo, non garantisce calibrazione separata delle code.

## 5. Varianti fuori dal core

| ID | Variante | Implementazione precisa | Rischio/limite |
|---|---|---|---|
| E5b | aggregazioni fisiche | statistiche causali sul raw: rainfall somma, min_temperature minimo, max_temperature massimo, altre medie; riscalare per scala sul fit, aggiungere quota valida per canale se il budget consente come sotto-variante distinta | dati mancanti e somme parziali; unità da verificare; non una novità assoluta |
| E6b | lateral conditioning | `h0_k=Linear(64,64)(z_v).unsqueeze(0)` per scala; alternativa concatenazione z a ogni giorno solo dopo | condizionamento riferito all'origine del forecast, non ricostruzione causale dello stato storico |
| E7 | rappresentazione densa causale | 3 indici ffill storici + 3 mask originarie + 3 giorni dall'ultima osservazione (scalati); futuro: valori 0, mask missing=1, età calcolabile dall'ultimo storico; concatenati al ramo meteo, piramide solo sui canali meteo | nessuna nuova misura reale; niente fill da valori futuri |
| E8 | masked reconstruction | task ausiliario su storia: nascondere la seconda acquisizione reale, ricostruire i tre indici da prima/ultima e contesto meteo storico; mask/recompute pendenze e scaler già congelato; pass separato con token/flag di mask, conservare il pass forecast pulito | tre osservazioni soltanto; costo aggiuntivo; rischio di rivelare punto nascosto tramite slope o feature |
| E9 | gradient loss | differenze mediane raw per giorno tra target consecutivi e, se valido, ultimo storico→primo target; MAE delle pendenze, coppie entrambe valide, dt>0; riscalare la differenza per 30/sigma_target, aggiungere lambda*gradient_loss | non imporre smoothness; peso da selezionare solo su validation |
| E11a | nubi storiche | 3 valori + 3 flag, zero-fill, scaler fit, futuro sempre 0/missing | da confermare uso feature |
| E11b | ffill meteo | ffill separato history/future con maschere intatte; residui senza precedente=0; ramo 1 bypassa la media e riceve il valore ffill con flag originale; rami 3/7 escludono i mancanti originali | non imputare target |

E8: per mantenere compatibilità con `veg[B,18]`, prevedere un flag ausiliario di ricostruzione (input MLP 19 per variante) a 0 nel pass pulito, 1 nel pass masked; azzerare il valore centrale e le due pendenze che lo usano, mantenere età note; nessun target futuro o meteo futuro nella reconstruction head. Il decoder di ricostruzione può usare z_v masked e stati meteorologici storici alla data origin; loss MAE sui soli 3 valori centrali reali standardizzati. Non usare score sui missing naturali. E7 ed E8 non sono automaticamente combinabili: qualsiasi ffill e pendenza deve essere ricalcolato dopo artificial masking. RevIN, CLIP, SAM, Mask-Adapter, PDM/FMM originali e decoder autoregressivo non sono previsti nella roadmap minima. Ulteriori esperimenti solo con budget e motivazione.

## 6. Provenienza delle idee: cosa prendiamo e cosa no

| Riferimento | Idea originale | Adattamento effettivo | Stato |
|---|---|---|---|
| [Wang et al., TimeMixer, ICLR 2024](https://arxiv.org/abs/2405.14616) | viste multiscala via downsampling, mixing trend/stagionalità e predittori multiscala | medie mobili 1/3/7 sulla stessa griglia meteo, GRU distinte e fusione scale; niente PDM/FMM originali, niente decomposizione su tre punti | core E5–E6 |
| [Feichtenhofer et al., SlowFast, ICCV 2019](https://arxiv.org/abs/1812.03982) | pathway video a frequenze diverse e collegamenti laterali | due encoder per modalità/frequenze naturalmente differenti: tre indici satellitari vs meteo quotidiano; lateral conditioning solo opzionale | core E4a, E6b optional |
| [Xu et al., Show, Attend and Tell, ICML 2015](https://proceedings.mlr.press/v37/xuc15.html) | attenzione a regioni visive condizionata dallo stato del decoder | attenzione alle 3 scale con query vegetazione+giorni; usiamo dot-product, non il meccanismo originale di image captioning | core E6 |
| [Benson et al., Multi-modal Learning for Geospatial Vegetation Forecasting, CVPR 2024](https://arxiv.org/abs/2303.16198) | Contextformer e delta prediction di vegetazione | ancora dell'ultima osservazione, mediana residuale e quantili, su indici aggregati anziché immagini | core E2 |
| [Cho et al., GRU, EMNLP 2014](https://aclanthology.org/D14-1179/) | gated recurrent unit | encoder meteo unidirezionale PyTorch | core E3–E6 |
| [Iele et al., Probabilistic NDVI Forecasting from Sparse Satellite Time Series and Weather Covariates](https://arxiv.org/abs/2602.17683) | forecasting probabilistico NDVI con covariate passate/future e transformer | riferimento di dominio, baseline comparabile solo se stessa release/protocollo; metriche pubbliche come guida provvisoria; non copiare pesi | riferimento |
| [Ke et al., LightGBM, NeurIPS 2017](https://papers.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html) | gradient boosting decision trees | baseline a quantili su feature aggregate causali | baseline E0b |
| [Romano et al., Conformalized Quantile Regression, NeurIPS 2019](https://arxiv.org/abs/1905.03222) | calibrazione di intervalli di regressione quantile | CQR separata per indice/passo | E10b |
| [Barber et al., Conformal prediction beyond exchangeability](https://arxiv.org/abs/2202.13415) | robustezza conformal fuori exchangeability | riferimento sui limiti delle garanzie, non implementazione del metodo pesato | riferimento |
| [He et al., Masked Autoencoders, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/He_Masked_Autoencoders_Are_Scalable_Vision_Learners_CVPR_2022_paper.html) | ricostruzione di patch nascoste | compito ausiliario di ricostruzione temporale su un punto reale | optional E8 |
| [Chen et al., Video Depth Anything, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Chen_Video_Depth_Anything_Consistent_Depth_Estimation_for_Super-Long_Videos_CVPR_2025_paper.html) | consistenza temporale delle stime di profondità | matching di pendenze vegetative corrette per dt | optional E9 |

Pinball regression, positive offsets, shared MLP e head lineari sono scelte standard; non rivendicare novità per questi elementi. L'uso di più scale del meteo è già presente in letteratura come feature engineering; il nostro contributo da verificare è l'interazione appresa tra scale, condizionata dall'orizzonte e dalla vegetazione. Non attribuire al paper originale i dettagli della nostra implementazione. Riferimenti codice: [TimeMixer](https://github.com/kwuking/TimeMixer), [AgriMatNet pubblico](https://github.com/arco-group/ndvi-forecasting). Prima di riutilizzare codice verificare licenza, citazione e regole del corso; nessun checkpoint esterno nel core.

## 7. Criteri architetturali di accettazione

1. Output finito di shape e ordine corretti per B=1, B>1, R=1, R=3 e R>3.
2. Quantili ordinati prima/dopo inverse scaling e dopo CQR; delta zero implica mediana uguale all'ultima misura.
3. Causalità: alterare meteo, mask e calendario dei giorni successivi a una query non cambia la predizione di quella query in eval. Aggiungere padding o una query ulteriore non la cambia.
4. Gather diretto equivale a previsione densa e gather esterno; giorni richiesti validi e in ordine.
5. Cambiare target/y_valid/target_timestamps nei metadati non altera il forward a parità di input e query; nessun accesso a `future_noise`, test scaler, clima o indici futuri.
6. Medie mobili equivalenti a un loop di riferimento; test mancanti, padding, prima finestra incompleta, nessuna osservazione valida e CPU/GPU disponibili.
7. Scaler invertibile con epsilon corretto; indice di output sempre in ordine; tutti i modelli valutati sulla stessa scala.
8. Esperimenti configurabili senza fork del codice; si possono disabilitare scale e attention per E4/E5; nessun modulo opzionale attivo per errore.

**Limiti:** le statistiche complete, i risultati LightGBM e le conte dei vari split sono riportati nei piani del gruppo, non rieseguiti integralmente per questa specifica. Le condizioni sull'uso delle feature e date, la release, il vento e le metriche ufficiali sono ancora aperte. Il core è un candidato, non una promessa di battere le baseline.
