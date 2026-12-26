# configs/

Configurazioni YAML degli esperimenti. `base.yaml` contiene i default ([Roadmap §2.2](../docs/AGROMIXER_ROADMAP.md)); ogni esperimento lo sovrascrive con un merge esplicito e la run salva il YAML risolto.

File previsti: `base.yaml`, `e0a_persistence.yaml`, `e0b_lightgbm.yaml`, `e1_mlp.yaml`, `e2_residual_mlp.yaml`, `e2f_residual_mlp_future.yaml`, `e3_gru.yaml`, `e4a_dual.yaml`, `e4b_dual_future.yaml`, `e5_multiscale.yaml`, `e6_agromixer.yaml`. Le varianti facoltative (E5b–E11b) vanno in `variants/`.

Già presenti: `base.yaml`, `e4a_dual.yaml`, `e4b_dual_future.yaml`. E4b estende E4a e cambia solo il meteo futuro.

Chiavi sconosciute = errore. Nessuna config può attivare input vietati (`future_noise`, nubi future, indici futuri).
