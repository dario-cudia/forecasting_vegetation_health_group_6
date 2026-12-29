# src/fakes/ — sostituti per sviluppo e test

Implementazioni minime con la stessa interfaccia dei moduli reali. Servono a lavorare senza aspettare i colleghi e poi restano come fixture o oracoli nei test. **Mai nei risultati.**

| File previsto | Fake | Lo scrive |
|---|---|---|
| `synthetic.py` | F-DATA.1 batch sintetici con segnale noto, F-DATA.3 aggregati finti | B |
| `scaler.py` | F-DATA.4 `IdentityScaler` (fatto) | A |
| `fake_predictions.py` | F-EVAL.2 generatore di `tests/fixtures/fake_predictions/` (fatto) | A |
| `models.py` | F-MODEL.1 `DummyPersistence` (fatto) | C |
| `fake_run.py` | F-MODEL.2 generatore della run finta in `tests/fixtures/fake_run/` (fatto) | C |

Si attivano solo da config esplicita (`data.source: synthetic`, `model.name: dummy_persistence`). Ogni run registra `synthetic: true/false`; `evaluate.py` rifiuta fake e run sintetiche. Catalogo completo: [Divisione del lavoro §3](../../docs/DIVISIONE_LAVORO_APPRENDIMENTO.md).
