# runs/

Checkpoint, cache, predizioni, log e scaler di ogni run. **Escluso da git** (solo questo README è versionato): il contenuto va nell'archivio condiviso del gruppo. Lì vive anche lo snapshot reale v0 (`runs/snapshots/real_v0/`).

Ogni run scrive `run_manifest.json`, il YAML risolto, il log per epoca, il checkpoint, le predizioni di validazione e le metriche. Campi minimi: [Esperimenti §8](../docs/AGROMIXER_EXPERIMENTS.md).
