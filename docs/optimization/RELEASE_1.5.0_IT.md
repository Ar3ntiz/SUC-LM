# SUC Studio 1.5.0 · build 50

La 1.5.0 raccoglie in un’unica release le build 48 e 49 della 1.4.9.05 e le correzioni qualificate integrate il 6 novembre 2026. Rispetto alla build 47 pubblicata cambia il motore C++ (supporto Qwen4-35B-A3B e streaming degli esperti, vedi sotto); memory policy, payload dei modelli già pubblicati e Android restano invariati. Installer Universal con app e helper arm64+x86_64, motore integrato arm64; firma ad-hoc, installer non firmato e non notarizzato; nessuna installazione automatica.

## Motore C++

Il motore integrato supporta Qwen4-35B-A3B (`qwen4_moe`): file side8 (31,4 GB, KL 0,062) e file misto tcq22_e8 con scale addestrate (22,2 GB, KL 0,212), con chat template e server. Kernel affine anche per gli esperti MoE.

Streaming degli esperti da SSD: letture raggruppate per esperto nel prefill; decode ottimistico con scelta automatica per chiamata (attivo di default solo per qwen4, `SUC_STREAM_OPTIMISTIC=0` torna al percorso classico); chunk di prefill di server e app scelto per file in base alla qualifica (tcq22_e8 → 1024, tutti gli altri 64; `--chunk` esplicito prevale). Output in streaming identico al residente allo stesso chunk. Non regressione a freddo su Qwen3-30B-A3B e DeepSeek-V4-Flash: token identici, velocità nel rumore. Dettagli in `QWEN4_CHUNK_QUALIFICATION.md`, `QWEN4_OPTIMISTIC_DECODE.md`, `QWEN4_AIR_M3.md`, `TRIAL_MERGE_QWEN4.md`.

## Dalla 1.4.9.05 · build 48 e 49

Il modello riceve un’anteprima JSON limitata a 8 KiB dell’output dei comandi e dei risultati MCP, con omissioni dichiarate; registro e storico conservano il testo originale entro i limiti esistenti. Le osservazioni dei job MCP e shell falliti non risultano più completate. Una connessione MCP che restituisce `cleanup_incomplete` con `retryable: false` viene sospesa fino alla riconnessione esplicita dai Settings, senza retry automatici.

I risultati MCP validi fino a 4 MiB non vengono più scartati dopo l’espansione JSON. Le copie equivalenti fra content e structuredContent sono incluse una sola volta. I frammenti esatti del risultato conservato si leggono con `mcp_status` e `result_offset`/`result_limit`, senza rieseguire il provider. Dettagli nelle sezioni build 48 e 49 di `RELEASE_1.4.9.05_IT.md`.

## Correzioni qualificate

Gli hook a comando vengono eseguiti soltanto tramite l’helper dei comandi incluso nel bundle; in sua assenza falliscono invece di ricorrere a zsh. Un EPIPE in scrittura sullo stdin dell’hook viene registrato e limita l’esito a un eventuale diniego, senza concedere permessi. Il gruppo di processi dell’hook, inclusi i discendenti, viene sempre terminato; cleanup e policy hanno regressioni dedicate.

Il framing dei messaggi fra store, motore e server MCP stdio è stato rafforzato: righe di keepalive vuote tollerate, nessun JSON arbitrario non valido accettato, timer e terminazioni legati all’esecuzione corretta. I risultati degli strumenti restano di proprietà della sessione che li ha prodotti anche quando compattazione, contesto insufficiente o modello non pronto interrompono la continuazione; i subtask ricevono un esito esplicito.

Il clic automatico sul consenso cookie avviene solo durante `web_search`, nella pagina di ricerca o nel redirect di consenso Google, in un mondo JavaScript isolato e senza seguire link. Le invocazioni MCP manuali rispettano la sessione occupata. `scripts/investigation_app_gates.py` esegue la qualifica dell’app conservando identità dei sorgenti e log non modificati.

Limiti: test automatici e fixture locali per l’app; nessun collaudo GUI con modello reale. Le misure GPU/KL del motore sono quelle dei documenti Qwen4 citati.
