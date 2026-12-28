# AgroMixer — Protocollo sperimentale e ablation study

**Versione:** 2.1 · 6 dicembre 2026 · preregistrazione proposta (2.1: split interno opzione a)  
**Documenti complementari:** [Architettura](AGROMIXER_ARCHITECTURE.md) · [Roadmap](AGROMIXER_ROADMAP.md)

Questo documento contiene esclusivamente il protocollo sperimentale: ipotesi, confronti, configurazioni, metriche, criteri decisionali, analisi e schema dei risultati. Nessun risultato è stato prodotto per scriverlo. I default aggiunti (seed, soglie, feature aggregate, bin, budget e refit) sono proposte da congelare prima di osservare le metriche; le regole ufficiali dei docenti prevalgono.

## 1. Domande di ricerca e ipotesi

**RQ principale:** Can horizon-aware multiscale meteorological representations improve probabilistic vegetation forecasting and generalization under spatial and temporal distribution shifts?

| ID | Ipotesi testabile | Confronto principale | Cosa confuterebbe l'ipotesi |
|---|---|---|---|
| H1 | residual forecasting sfrutta la persistenza e migliora l'apprendimento | E2 vs E1 | nessun vantaggio stabile sulla pinball spaziale o peggioramento temporale rilevante |
| H2 | l'ordine giornaliero del meteo è utile rispetto a feature aggregate | E3 vs E2 | GRU non migliora il riferimento aggregato |
| H3 | separare vegetazione e meteo aiuta rispetto a un encoder congiunto | E4a vs E3 | nessun miglioramento con due rami |
| H4 | il meteo futuro perturbato aggiunge informazione utile | E4b vs E4a | nessun guadagno rispetto a futuro con solo calendario e meteo mascherato |
| H5 | le viste 1/3/7 giorni migliorano rispetto alla scala giornaliera | E5 vs E4b, controllo capacità E5c | guadagno assente o spiegabile soltanto dalla capacità |
| H6 | attention condizionata da vegetazione e lead time migliora la fusione | E6 vs E5 | media uniforme uguale o migliore |
| H7 | ensemble e CQR migliorano stabilità e calibrazione | E10a, E10b | coverage non migliora o intervalli diventano troppo larghi / pinball peggiora |

La priorità scientifica è H5/H6; H1–H4 giustificano la progressione del backbone. H7 riguarda qualità probabilistica, non originalità architetturale. Un risultato negativo è valido. Non affermare causalità fisica sulla base dei pesi di attention, né superiorità generale da un solo dataset.

## 2. Regole comuni e congelamento del protocollo

### 2.1 Dati e split

Release locale confermata dall'email dei docenti. Il train si filtra sui 31 tile di `train_tiles_crop60.txt` (crop ≥ 60%): da 104699 a 55.298 finestre, contro 55.338 nelle slide. I test restano come forniti: 3336 ID, 25576 OOD-S, 6511 OOD-T. Train 2017–2020, il 2020 è ammesso. Nessun altro filtro oltre a quello sui tile. Non ricostruire finestre, non deduplicare test, non escludere orizzonti lunghi.

Protocollo interno: opzione (a) di [PIANO_AZIONE.md](PIANO_AZIONE.md), protocollo punto 2, scelta dal gruppo il 06/12/2026 prima di qualsiasi run: per tile, fit 13, validazione spaziale 9, calibrazione 9 tile. Nei tile di fit, fit con ultimo giorno future prima del 01/06/2019 e temporal validation con history_start effettivo dal 01/06/2019 (policy rigorosa nonoverlap); scartare dal tuning le finestre a cavallo del cutoff. Validazione e calibrazione usano tutti gli anni delle loro aree. Scaler fittato solo sul fit e condiviso fra tutte le configurazioni con stesso preprocessing. La calibrazione non partecipa a selection. ID/OOD-S/OOD-T e hidden test esclusivamente finali. Non utilizzare statistiche dei test per tuning. Dettagli in Roadmap §3.

### 2.2 Feature e preprocessing fissi

Core: 8 meteo, 6 Fourier, 8 mask, flag future, tre osservazioni vegetative + età + slopes. Standardization+arcsinh per meteo, standardizzazione lineare per indici/target, stessa ancora in scala target. Maschere raw True=missing; zero fill normalizzato, nessuna interpolazione nel core. Zero del vento resta valido se mask valida. Niente future_noise, nubi future, indici futuri, area/clima come feature, future_end o ordinali di acquisizione. Le posizioni target servono al gather causale. Per esperimenti past-only, il calendario futuro è comunque noto: mascherare tutti gli 8 valori meteo futuri e mettere a 0 con flag missing=1, conservare Fourier e is_future. Questa scelta mantiene uguali griglia, dt, calendario, percorso ricorrente e readout quando si attiva il meteo futuro in E4b. Non equivale a usare meteo futuro. Baseline future-enabled per confronto finale equo; past-only per ablation H4. Confermare uso feature derivate/esclusioni con docente.

### 2.3 Seed, budget e iperparametri

Default proposti da congelare: split seed fisso 42; seed modello 42, 43, 44 per tutti i confronti principali; ensemble finale 42–46. I seed non sono ripetizioni indipendenti del dataset: misurano sensibilità all'ottimizzazione. Mantenere stessi split e sample_id, batch order per seed dove possibile, stessi optimizer e budget tra controlli neurali. Run pilota (1 seed, 2 epoche/1000 campioni) solo per debugging e stima di costo; non entra in tabella scientifica. Persistence deterministica, nessun artificiale std su seed identici. LightGBM può essere deterministico: registrare configurazione e seed, non inventare variabilità.

| Parametro neurale | Default |
|---|---|
| optimizer | AdamW |
| lr / weight decay | 1e-3 / 1e-4 |
| batch | 256 (adattare per memoria, poi congelare per confronti) |
| max epochs / patience | 60 / 8 |
| gradient clip | 1.0 |
| dropout MLP | 0.1 |
| hidden slow / GRU / shared | 64 / 64 / 128 |
| horizon embedding | Linear(1,16) su giorni/30 |
| loss | pinball normalizzata, quantili ordinati da E1 |
| checkpoint | min macro pinball raw sulla validazione interna (media sui 3 indici di official `pinball_loss`) |

Tuning eventuale limitato, uguale budget per famiglie: prima default; se evidenza di under/overfit, griglia H={32,64}, lr={1e-3,3e-4}, massimo 4 combinazioni per famiglia e 1 seed di screening; poi 3 seed per finalisti. Non usare questa griglia per modificare ogni ablation indipendentemente: gli ablation principali mantengono configurazione comune. Registrare tutti i tentativi e criterio; non usare calibration/test. Eventuali batch diversi per vincoli hardware vanno dichiarati. Misurare tempo e memoria effettivi, numero parametri e best epoch, non stimare tempi a priori. Il budget minimo è E0a/E0b/E1/E2/E2F/E3/E4a/E4b/E5/E6; E5c e varianti in coda. Se tempo insufficiente privilegiare core e ablation, non rifiniture.

### 2.4 Criteri di selezione (da congelare prima dei risultati)

Metrica primaria: macro pinball in unità originali sulla validazione spaziale (9 tile). Secondaria: macro pinball temporal val. Default proposto di soglia pratica: una variante è candidata a mantenimento se riduce la media primaria di almeno 1% relativo e non peggiora la media temporale oltre 1% relativo; per il confronto di seed usare `d_s=metric_ref_s-metric_candidate_s` con seed appaiati, riportare media, std campionaria e segno delle 3 differenze. Richiedere miglioramento su almeno 2 dei 3 seed per un contributo stabile; se beneficio incerto, preferire modello semplice o aggiungere seed con regola dichiarata prima. Se denominatore della variazione relativa è zero, confrontare differenze assolute e dichiarare. Soglie euristiche, non test di significatività. Riferimenti deboli o non validi non giustificano conclusioni; confrontare E6 anche con LightGBM future-enabled e MLP future-enabled.

Per H5/H6 e modello finale, se fattibile usare bootstrap appaiato per tile: riscampionare con replacement i 9 tile della validazione spaziale (2000 repliche, seed 2026), mantenere finestre del tile insieme, ricalcolare macro metrica per ref e variante, riportare percentile 2.5–97.5 della differenza. Applicare su seed predefinito o media delle metriche per seed, dichiarare la scelta; non trattare finestre sovrapposte come indipendenti. Con 9 cluster, intervalli ampi e interpretazione prudente. Temporal val: analisi per tile e periodo, non assumere indipendenza per giorno.

Se E6 non batte E5/E4b, il miglior modello semplice rimane il candidato finale. Se nessuna rete batte LightGBM, riportare e analizzare, non manipolare test o metriche. Per calibrazione, riportare sempre non calibrato, ensemble e CQR; non applicare la soglia di selection alla coverage sullo stesso calibration set usato per calcolare s. Nessuna scelta di modello dopo aver visto i test ufficiali.

## 3. Metriche e aggregazioni

Tutte le metriche di reporting su scala originale dopo inverse transform. Le **metriche ufficiali** si calcolano solo con `metrics()` dello script dei docenti (`metrics.py`, spostato invariato in `src/metrics.py`; il nostro wrapper è `src/metrics_wrapper.py`): per split e per indice, su tutti gli item (finestra, passo) validi dello split. Un item è escluso se il target è NaN (`target_mask`) o se `abs(target) > 1`. Input: `pred[N,3,3,Q]` con quantili crescenti .1/.5/.9, `target[N,3,3]` con NaN dove mancante, `naive[N,3]` da `last_observation()` sugli array grezzi `history`/`history_mask`. Ordine indici NDVI/GNDVI/EVI. Pred non finita su target valido fa fallire lo script e invalida la run. Lo script restituisce anche `*_std`, deviazione standard di popolazione sugli item.

| Metrica | Formula sugli item validi di uno split e un indice | Interpretazione |
|---|---|---|
| MSE / RMSE | mean((y-q50)^2), sua radice | minore è meglio, più sensibile errori grandi |
| MAE | mean(abs(y-q50)) | minore è meglio |
| WMAPE | sum(abs(y-q50))/sum(abs(y)) | minore è meglio; frazione, ×100 se riportata percentuale |
| MASE | MAE(q50)/MAE(last) sugli stessi item; last = ultimo valore valido nella storia, uguale per i 3 passi | <1 batte la persistenza; E0a = 1 per costruzione |
| Pinball(tau) | mean(max(tau*(y-q),(tau-1)*(y-q))) | minore è meglio |
| Pinball loss | media sugli item della **media** sui 3 quantili | minore è meglio |
| CRPS | media sugli item di 2·trapz(pinball, [.1,.5,.9]) = 0.4 L10 + 0.8 L50 + 0.4 L90 | approssimazione limitata a .1–.9, non CRPS esatto |
| Coverage | mean(q10<=y<=q90) | vicino a .8, non massimizzare |
| Interval width | mean(q90-q10) | interpretare con coverage/pinball |
| Crossing rate | mean(any(q_i > q_{i+1})) | 0 per costruzione nelle reti; LightGBM: dichiarare sort o no |

Il CRPS teorico è 2 volte l'integrale della pinball sui quantili da 0 a 1: tre quantili non determinano la distribuzione e il trapezio non integra le code. Il Winkler Score non è nello script e non si riporta. Denominatori nulli: lo script restituisce NaN, da riportare insieme a n.

**Diagnostiche nostre (non ufficiali).** Macro pinball di selezione = media sui 3 indici del `pinball_loss` ufficiale. Con target completi coincide con la media delle 9 celle passo×indice. Per analisi: stesse formule per passo, per bin di anticipo, per tile e stagione, frequenza `y<=q_tau` per coda. Calcolare su tutte le righe, non medie di batch; float64. Etichettarle sempre come diagnostiche, distinte dalla tabella ufficiale.

### 3.1 Fixture numeriche (test automatici)

Caso semplice: y=0.6, last=0.5, q=[0.4,0.55,0.7]. MAE=0.05, RMSE=0.05, WMAPE=0.05/0.6, MASE=0.5, coverage=1, width=0.3. Pinball q10=0.02, q50=0.025, q90=0.01; mean=0.018333..., CRPS=0.032. Gli stessi numeri devono uscire sia dal wrapper sia da `src.metrics.metrics()`. Inoltre: E0a con q50=last dà MASE=1; un target con `abs(y)>1` viene escluso. Testare inoltre target identico alla previsione, quantili asimmetrici, target esattamente su bound, mask con NaN, zero denominatore, shape B=1, scaling lineare e CQR score negativo. Tolleranza float appropriata (es. 1e-6).

## 4. Esperimenti obbligatori: definizioni e controlli

| ID | Modello | Input futuro meteo | Modifica rispetto al riferimento | Riferimento |
|---|---|---|---|---|
| E0a | Persistence probabilistica | no | baseline naive | — |
| E0b | LightGBM quantile | sì | baseline tabellare competitiva | E0a |
| E1 | MLP quantile direct | no | baseline neurale aggregata, quantili ordinati | E0a (diagnostico) |
| E2 | MLP quantile residual | no | cambia solo ancora q50 | E1 |
| E2F | stessa MLP residual | sì | baseline neurale con stesso meteo futuro del core | E2, E0b, E6 |
| E3 | GRU congiunta single-scale | no | elaborazione giornaliera ordinata, indici sparsi | E2 |
| E4a | dual pathway single-scale | no | slow MLP + weather GRU separate | E3 |
| E4b | dual pathway single-scale | sì | attiva 8 meteo futuri, resto invariato | E4a |
| E5 | dual pathway 1/3/7 | sì | 3 GRU, fusione uniforme | E4b |
| E6 | AgroMixer candidato | sì | attention al posto della media | E5 |
| E10a | ensemble del migliore modello | secondo modello scelto | media dei quantili di 5 seed | modello singolo |
| E10b | ensemble + CQR | idem | calibrazione intervalli | E10a |

E2F aggiunto per evitare confronto iniquo tra MLP past-only e core future-enabled. Non è una nuova famiglia, è un toggle di input. I confronti H2/H3 cambiano architettura e rappresentazione delle stesse informazioni; non sono un test puramente parametrico. Nei controlli past-only il futuro calendariale noto rimane, mentre meteo futuro=0, missing=1. Tutte le reti usano la stessa scala output e positive offsets. `last` anchor usata da E2 in poi; per confronto E1/E2 inizializzare head con stessa politica (row delta/direct zero, offset bias uguale). La diversa mediana iniziale è una conseguenza del residual; segnalarla, e non attribuire automaticamente tutto il guadagno alla sola dinamica residua.

### E0a — Persistence probabilistica

Per ogni passo h e indice k, sui soli fit calcolare residui raw `r=y-last`; stimare quantili empirici .1 e .9 (default NumPy linear quantile, salvare metodo e n). q50=last per tutte le finestre; q10=last+min(Q10(r),0), q90=last+max(Q90(r),0). Il clipping alla mediana preserva persistenza centrale e ordering; dichiarare frequenza. Se un indice non è mai osservato nella storia, `last` non esiste: usare i quantili .1/.5/.9 dei target di fit della stessa cella (h,k) e dichiarare il numero di finestre. Nessun fit su validation. Non stimare residual quantiles a partire dagli errori dei test. Una sola run deterministica. Output esattamente come altri modelli.

### E0b — LightGBM a quantili

9 regressori: uno per indice e quantile; una riga per sample_id×giorno richiesto, nessun embedding ordinale. Input aggregati causali condivisi con MLP (sotto), in versione meteo futuro attivo. Fit target in scala lineare standardizzata o raw? **Default raw** per LightGBM, perché target affini mantengono la posizione del quantile; riportare scelta e non confrontare loss train raw con train norm. `LGBMRegressor(objective='quantile', alpha=tau, n_estimators=500, learning_rate=.05, num_leaves=31, min_child_samples=50, subsample=1., colsample_bytree=1., random_state=seed)` come default da verificare; usare validation spaziale per early stopping 30 rounds via callback (metrica quantile), temporale per reporting. Refit finale per ogni regressore con numero alberi best prefissato (mediana seed se più run), senza usare calibration. Input identico per q10/50/90; indipendenti, se crossing, ordinare i 3 quantili predetti per cella e loggare crossing pre-sort. Confrontare anche E0b past-only facoltativo se serve H2; non ottimizzare su test. I risultati riportati dalla collega (RMSE spaziale .109 persistence, .082 LightGBM su altro split) sono solo indicativi, non obiettivi numerici né risultati riprodotti.

#### Feature aggregate comuni a E0b, E1, E2, E2F

Vettore per query: `veg[18]` definito in Architecture; `last[3]` nella scala target (disponibile anche senza residual, per equità); `horizon_days/30` (1); Fourier della query (6) e media Fourier storia/futuro prefix (12). Per 8 meteo, separatamente storia e giorni futuri da origin+1 fino alla query inclusa, calcolare media, deviazione standard popolazione, minimo, massimo, ultimo valore valido, frazione valida (6×8×2=96). Feature totali default 136 (18+3+1+6+12+96). Meteo in scala normalizzata come core; statistiche sui soli valori validi, zero se nessuno, frazione valida=0. Per le varianti past-only, i 48 aggregati meteo futuri sono zero (mask informativa attraverso frazione valida 0), Fourier rimane disponibile. Il valore ultimo per feature ignora missing, non legge giorni successivi; padding escluso. Non calcolare aggregati dell'intero futuro per query precedenti. Implementare `aggregate_at_queries` e testarne causalità; non usare target, future_end o climate. Questi aggregati sono una scelta implementativa proposta, non le feature originali di LightGBM né la riproduzione del modello ArCo.

### E1 — Quantile MLP direct

Input per query 136 feature aggregate; `Linear(136,128)→GELU→Dropout(.1)→Linear(128,128)→GELU`, tre head lineari da 3. q50=raw[...,0], q10/q90=offset softplus. Meteo futuro mascherato; target normalizzati, training pinball. Nessun residual. Confronto con E0a; confronto con LightGBM principale solo dopo E2F per parità di input.

### E2 — Residual Quantile MLP

E1 identica salvo `q50=last+delta`; ancora espressa in scala target, q10/q90 positivi come prima. Stessi seed, features, optimizer e numero parametri. Test iniziale delta zero restituisce persistenza. H1: la variazione è più facile da apprendere rispetto al livello assoluto? Osservare anche RMSE, per horizon e condizioni di trend. Non aggiungere gradient loss o multiscale.

### E2F — Residual MLP con meteo futuro

E2 identica, attivare aggregati meteo futuri perturbati fino al giorno query. Nessun meteo successivo alla query. Benchmark neurale aggregato con stessi dati informativi del core. Confronto E2F vs E2 misura utilità del meteo futuro per aggregati; E6 vs E2F misura guadagno complessivo dell'architettura a parità di disponibilità delle covariate, non contributo isolato di un singolo modulo.

### E3 — Single-scale joint GRU

Meteo e indici sparsi su griglia giornaliera: `wx[23] + veg_daily_sparse[6]` = 29 canali, futuro indici zero/missing. Meteo futuro mascherato, calendario e future flag conservati, GRU unidirezionale H64, gather allo stesso giorno richiesto. Per non privare E3 delle feature statiche di E4a, passare anche veg[18] alla head (proiezione lineare 18→64 con GELU, senza secondo encoder temporale); le pendenze/età rappresentano informazione già contenuta nelle tre osservazioni, non osservazioni nuove. Horizon e output residual come core, `context=GRU state` con V projection, shared head 144→128→128. H2: rispetto a E2 il modello usa ordine giornaliero anziché aggregati. Differisce il feature extraction, numero parametri, non è un confronto isolato sulla ricorrenza matematica; riportarlo. L'uso di una proiezione delle feature statiche non lo rende una riproduzione SlowFast; il ramo temporale principale resta congiunto.

### E4a — Dual pathway, single-scale, meteo solo storico

Rimuovere indici sparsi dal ramo temporale, GRU su 23 canali; slow MLP 18→64→64 sostituisce la proiezione statica E3. Il futuro ha solo Fourier, flag future, meteo missing e zeri, processato dalla stessa GRU e gather agli stessi giorni. Residual e head identici a E3, niente multiscale né attenzione, niente lateral h0. Usa le stesse osservazioni e date di E3; test H3 sull'organizzazione a due rami, con differenze di capacità dichiarate. Non leggere stato finale padded né feature di future_end.

### E4b — Attiva meteo futuro

E4a identico, sostituire solo 8 valori meteorologici futuri zero e maschere sintetiche con i valori perturbati e le maschere reali forniti. Nessuna modifica al numero di parametri o alla head. I giorni successivi alla query sono esclusi dalla rappresentazione causale. H4: differenza attribuibile alla disponibilità del meteo futuro (inclusa la sua missingness), non alla presenza del calendario o al numero di step GRU. Questo controllo definisce single-scale future-enabled per H5.

### E5 — Multiscale con fusione uniforme

E4b + causal pyramid 1/3/7 giorni, tre GRU H64 indipendenti, output stati alla query. V projection condivisa e media uniforme 1/3; head uguale a E4b. Non usare PDM/FMM, né physical pooling, né attention. Confrontare con E4b. Il parametro `scales` deve bastare per riusare il modello core con una o più scale, senza duplicare codice. Il confronto include aumento di capacità: se E5 migliora, fare E5c prima di attribuire guadagno alle scale. La variante con tre GRU tutte a k=1 (E5d) è un ulteriore controllo opzionale più diretto di capacità/rami.

### E6 — AgroMixer completo (candidato)

E5 + attention a una testa con query z_v e giorni, keys/values dalle tre scale, softmax su scale, value projection condivisa e shared head invariata. Confronto E6 vs E5: fusione dinamica vs uniforme. Non introdurre contemporaneamente collegamenti laterali o training ausiliario. Misurare distribuzione alpha per lead time/stagione, variazione tra campioni, entropia `-sum(alpha*log(alpha))`, ma non assumere che pesi alti identifichino cause fisiche. Eventuale controllo E6a (query solo z senza dt) se resta tempo, per isolare effetto horizon; mantenere dt nella head condivisa per tutti. E6 è il candidato completo, non per forza il vincitore.

## 5. Varianti opzionali: predefinire riferimento, una modifica per volta

Implementare solo dopo i principali. Riferimenti di default E5 per varianti della piramide, E6 per le estensioni di AgroMixer; se E6 è chiaramente peggiore, si può usare il miglior backbone congelato per testare varianti, annotando il riferimento prima della run. Non accumulare estensioni in sequenza senza confronto isolato.

| ID | Variante | Riferimento | Configurazione / confronto | Priorità |
|---|---|---|---|---|
| E5c | GRU singola a capacità simile | E5/E4b | H scelto per avvicinare totale parametri E5, proiezione a 64; scegliere H prima dei risultati | alta se E5 vince |
| E5d | tre GRU giornaliere | E5 | scale effettive [1,1,1], tre pesi distinti, identico numero di parametri | utile se budget |
| E5b | aggregazioni fisiche | E5 | raw rainfall sum, temperature min/max pertinenti, altre medie; scaler per scala fit; prima senza coverage extra | media |
| E5b2 | quota validità | E5b | aggiungere 8 coverage flags/frazioni per scala, dichiarare parametri | bassa |
| E6a | attention non condizionata dal lead time | E6 | query z solo (o z+embedding dt zero), dt resta in shared head | media |
| E6b | lateral conditioning | E6 | inizializzazione h0_k da Linear(z_v), no concat giornaliera | media |
| E7 | indici storici dense causali | E6 | forward fill + mask + days since obs nel ramo meteo; nessuna interpolazione bilaterale | media |
| E8 | masked reconstruction | E6 | pass ausiliario con osservazione centrale rimossa, MAE reconstruction, lambda .1 | facoltativa |
| E9 | gradient loss | E6 | lambda .1 dopo conversione delle pendenze in unità standardizzate per 30 giorni; formula sotto | facoltativa |
| E11a | nubi passate | E6 | 3 valori, 3 flag; futuro sempre assente; autorizzazione docente | facoltativa |
| E11b | ffill meteo | E6 | ffill causale separato storia/futuro; flag originari; ramo 1 riceve ffill, 3/7 ignorano mancanti originari | facoltativa |

Per E5c cercare H intero minimizzando differenza di parametri *totali* con E5, ad es. grid 96–144; selezionare in base a conteggio, non metriche. Se non si può fare confronto di capacità, limitare la conclusione a "configurazione multiscala più grande migliora". Per E5d la sola modifica è filtro meteo, stessa capacità. Per E5b verificare unità rainfall: somma sui giorni disponibili, non imputare precipitazione mancante come zero reale; quota valida successivamente in E5b2. Non chiamare nuovo il concetto di somme pioggia; già usato in letteratura del dominio.

E7: riempimento solo con ultimo valore reale precedente all'interno della storia; giorni prima prima osservazione restano zero e masked, giorni futuri senza indice reale; time gap calcolato da timestamp. E8: loss totale `pinball_clean + .1 * MAE_rec_std`, usare la stessa osservazione centrale mascherata in ogni finestra eleggibile, non rimuovere l'ultima ancora, mascherare anche pendenze derivate e qualsiasi feature densa che possa rivelare il punto. La ricostruzione usa solo dati storici; non fare reconstruction loss su NaN naturali. Se E8 viene unito a E7 ricalcolare ffill dopo masking e testare l'assenza di leakage. E9: per ogni coppia (last→target1, target1→target2, target2→target3), calcolare `g_raw=(y_j-y_i)/(date_j-date_i)` e la stessa quantità dalle mediane (last è osservato anche lato pred per la prima coppia); MAE delle differenze moltiplicata per `30/sigma_target` per renderla adimensionale nello spazio target standardizzato. Loss `pinball_std+.1*mean(abs(g_hat_raw-g_raw)*30/sigma_target)`. Mascherare se uno dei due endpoint non valido o dt<=0. Nessuna penalizzazione diretta delle variazioni reali brusche. I lambda .1 sono default proposti, non ottimizzati; se tuning, scegliere su fit/validation e registrare budget. Nessun RevIN, CLIP, SAM o Mask-Adapter nel piano minimo.

## 6. Esperimenti finali di incertezza e refit

### 6.1 Freeze e refit equo

Prima dei test ufficiali, congelare modello scelto, config, scaler policy, metriche, seed, split, budget di epoche/alberi e postprocessing. Default Roadmap: refit su tutte le finestre filtrate non di calibrazione (22 tile/49.872 finestre), tutti gli anni ammessi (incluso 2020); scaler ricalcolato sul refit; epoche fissate dalla mediana delle best epoch di tuning; nessun early stopping sulla calibration o test. Persistence residual quantiles e LightGBM rifittati sullo stesso subset. In alternativa riusare checkpoint fit, ma stessa scelta per tutti e documentarla. I punteggi validation del tuning non sono i punteggi del refit; non ricalcolare una validation ormai vista come se fosse indipendente. Report delle ablation rimane su split originali.

### E10a — Ensemble di seed

5 modelli del backbone scelto (seed 42,43,44,45,46), stesso split/refit e iperparametri. Per ogni sample_id×query×indice×tau, media aritmetica dei quantili raw (Vincentization). Conservare membro singolo seed 42 come confronto predefinito e metriche per tutti i membri; non selezionare miglior seed sui test. Quantili ordinati restano ordinati; non reinterpretare come quantile esatto di una mixture. Valutare pinball/RMSE/coverage/width, tempo e costo inference rispetto a singolo modello. Se vince un modello deterministico senza variabilità, dichiarare ensemble non applicabile o beneficio nullo; non introdurre randomness artificiale.

### E10b — Conformalized Quantile Regression

Fit dei soli 9 coefficienti s per step/indice sui 9 tile di calibrazione dell'opzione (a). Usare predizioni raw ensemble e target validi, score `max(q10-y,y-q90)`, `k=ceil((n+1)*0.8)` e k-esimo ordinato, non `np.quantile` con interpolazione. Correggere estremi simmetricamente `[q10-s,q90+s]`, mediana immutata; se s negativo può restringere, proiettare estremi a q50 solo se necessario (vedi Architecture §4), loggare. Nessun tuning del livello per inseguire 80%. Esempio n=9: k=8, scegliere ottavo score; se n=3 k=4 non disponibile finitamente. Salvare count, k, score, s, ordine, hash modello/calibration e percentuale di crossing. Misurare coverage/width/pinball/CRPS prima e dopo su test ufficiale solo alla fine, entrambi risultati riportati. La coverage sulla calibration usata per stimare s non è una validazione indipendente. Dipendenza fra finestre e shift limitano la garanzia classica; riportare per tile e orizzonte effettivo, non affermare 80% garantito su OOD. CQR non calibra q50 né singole code necessariamente.

## 7. Analisi finali da produrre (senza nuovi tuning)

1. Tabella ufficiale per ID, OOD-S, OOD-T, indice, prodotta solo con lo script dei docenti: RMSE/MAE/WMAPE/MASE/CRPS/pinball/coverage/width, con `*_std`. Stesso insieme sample_id, stessi giorni e scale per tutti. Benchmark dei docenti solo se stessa release/protocollo e target; paper AgriMatNet NDVI-only non è confronto diretto con nostro multi-index.
2. Ablation table sulla validazione spaziale e temporale: media±std campionaria seed, differenze appaiate, parametri e tempo. Etichettare optional/not run, no cells inventate.
3. Lead time effettivo (giorni dall'ultimo indice): bin prefissati 1–7, 8–14, 15–21, 22–30, 31–60, >60; n per bin, pinball/RMSE/coverage/width; se n molto piccolo, riportare n e non trarre conclusioni forti. Anche passo 1/2/3 separato. Non confondere orizzonte nominale 14 con date reali.
4. Per stagione: mese o trimestre della query da timestamp, conteggi; per tile: macro metrica per tile e distribuzione; clima solo analisi se disponibile (OOD-S unknown secondo piano). Mai usare questi gruppi per scegliere il modello dopo test.
5. Plot quantili su esempi predefiniti (seed 2026, 2 finestre casuali per bin non vuoto su split selezionato), history reale, predizioni alle tre date effettive, q10–q90 e target. Eventuale traiettoria giornaliera non supervisionata direttamente etichettata come tale; evitare di applicare CQR per passo a giorni non associati a un passo ufficiale.
6. Reliability: coverage e tail frequencies per indice/lead, width insieme alla pinball; confronto ensemble/CQR senza cherry-picking. Pesi attention: media/dispersione per bin di horizon, campioni con diversi trend, entropia. Non chiamare attention spiegazione causale.
7. Error analysis: peggiori/best casi selezionati con regola esplicita (es. decili errore, stessa numerosità) e discussione raccolto/cambi bruschi come ipotesi, non identificazione reale di eventi non etichettati.

## 8. Registrazione delle run e template risultati

Ogni run scrive `run_manifest.json`, YAML risolto, log epoch CSV, checkpoint, predizioni validation, metriche JSON/CSV. Campi minimi: `experiment_id, reference_id, run_id, seed, status, phase, commit, data_hash, split_hash, fit_ids_hash, scaler_hash, config_hash, metric_version, model_params, best_epoch, wall_time_s, device, peak_memory_if_available, val_spatial_pinball, val_temporal_pinball, val_spatial_rmse_by_index, val_temporal_rmse_by_index, coverage, width, notes`. `phase` vale `tuning` o `refit`: il refit ha già visto i tile di validazione e resta fuori dall'ablation. `fit_ids_hash` è `hash_ids()` di `src/files.py` sulle finestre di fit: distingue tuning e refit, che hanno lo stesso `split_hash`. Valori non misurati = NA, non 0. Riportare errori e run interrotte con motivazione; non scartare seed perché performance bassa. Tabella aggregata generata automaticamente da file run, non ricopiata a mano.

| E-ID | Riferimento | Seed completati | Pinball S mean±sd | Pinball T mean±sd | Δ S relativo | Params | Tempo | Decisione |
|---|---|---|---|---|---|---|---|---|
| E0a | — | — | — | — | — | — | — | non eseguito |
| E0b | E0a | — | — | — | — | — | — | non eseguito |
| E1 | E0a | — | — | — | — | — | — | non eseguito |
| E2 | E1 | — | — | — | — | — | — | non eseguito |
| E2F | E2 | — | — | — | — | — | — | non eseguito |
| E3 | E2 | — | — | — | — | — | — | non eseguito |
| E4a | E3 | — | — | — | — | — | — | non eseguito |
| E4b | E4a | — | — | — | — | — | — | non eseguito |
| E5 | E4b | — | — | — | — | — | — | non eseguito |
| E6 | E5 | — | — | — | — | — | — | non eseguito |

Aggiungere varianti solo con run reali; E10a/b separati dalla tabella ablation (post-refit, senza usare val già vista). Formato decisione: `keep/drop/inconclusive/not_run`, motivazione numerica e caveat. Δ relativo definito come `(ref-candidate)/ref`, positivo = miglioramento.

Tabella finale (generare una riga per modello/split/indice):

| Model | Split | Index | N | RMSE | MAE | WMAPE | MASE | CRPS* | Pinball | Coverage | Width |
|---|---|---|---:|---|---|---|---|---|---|---|---|
| — | — | — | — | — | — | — | — | — | — | — | — |

`*` CRPS dello script ufficiale (trapezio su .1/.5/.9). Non riempire con valori preliminari della collega ottenuti su altro split o su train non filtrato.

## 9. Ordine esecuzione e criteri di stop

- Prerequisito: audit, split, scaler, metriche, masking, test anti-leakage e smoke passati.
- E0a/E0b; E1/E2/E2F; E3/E4a/E4b; E5/E6. 3 seed per confronto principale. Se un modulo non migliora, conservare risultato e completare il confronto centrale se budget permette; non richiedere monotonicità delle performance a ogni passo.
- Se E5 vince, E5c o E5d per capacità; altrimenti E6 e analisi possono comunque essere informativi. Varianti solo dopo core. Se varianti mantenute, testare combinazione su validation (non presumere guadagni additivi).
- Congelare vincitore e fare refit/ensemble/CQR; valutazione finale una volta con configurazioni già definite. Se cambia protocollo ufficiale o si trova bug, documentare motivo e rieseguire con correzione coerente per tutti; non selezionare in base a test.
- Chiudere quando esistono risultati riproducibili e spiegazione H1–H7 con limiti. La qualità del progetto non dipende dalla vittoria di AgroMixer: una GRU o LightGBM migliori sono risultati scientificamente validi.

**Questioni non ancora risolte:** scaler di riferimento e 40 finestre di differenza, uso feature derivate/nubi, tipo di split dei docenti, zeri vento, benchmark esatto. Risolte dall'email dei docenti: release (filtro sui 31 tile), 2020, split ID, script delle metriche, formato del test nascosto. Le analisi pregresse del gruppo non sono state replicate integralmente; questo documento è il piano da eseguire, non un report di risultati.
