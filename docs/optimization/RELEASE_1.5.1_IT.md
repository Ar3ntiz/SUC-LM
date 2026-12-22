# SUC Studio 1.5.1 · build 52

La build 52 aggiunge alla build 51 la ricerca automatica del tokenizer nella cartella del modello: `tokenizer.json`, poi `<nome modello>-tokenizer.json`, poi l’unico `*tokenizer*.json` presente (esclusi i file di configurazione). Con più candidati l’app chiede di scegliere. L’hash viene verificato quando il SUC1 lo contiene. Il resto è identico alla build 51, descritta sotto.

La 1.5.1 aggiorna il motore C++ integrato. Interfaccia (salvo la ricerca del tokenizer), memory policy, formato SUC1, file dei modelli già pubblicati e Android restano invariati rispetto alla 1.5.0 build 50. Installer Universal con app e helper arm64+x86_64, motore integrato arm64; firma ad-hoc, installer non firmato e non notarizzato; nessuna installazione automatica.

## Motore C++

- **Correzione f32:** su M1 Ultra `--dtype f32` produceva risultati errati, perché il kernel di attenzione superava il limite di threadgroup. NLL misurata su Qwen4: 3,838 → 3,296; su Qwen3.8-27B: 4,061 → 3,261. L’esecuzione bf16, usata di default, non era interessata.
- **Chunk di prefill per file:** server e app riconoscono il file dal digest nel footer e usano il chunk qualificato. 1024 per Qwen3-8B, Qwen3-30B-A3B, Qwen3.8-27B side8, DeepSeek-V4-Flash tcq, GLM-5.3-Flash tcq e Qwen4 tcq22_e8; 64 per Qwen4 side8 e Qwen3.8-Flash-Next. Un `--chunk` esplicito prevale. Metodo e risultati in `CHUNK_QUALIFICATION_ALL_MODELS.md`.
- **Decode ottimistico in streaming:** disponibile per tutti i modelli MoE, con scelta automatica fra percorso classico e ottimistico. Attivo di default per Qwen3-30B-A3B e per la famiglia Qwen4; per DeepSeek e GLM resta su richiesta, perché non porta vantaggi. Su Qwen3-30B-A3B con 8 GB di budget: 31,4 → 50,7 tok/s; con 4 GB invariato (−0,1 %). `SUC_STREAM_OPTIMISTIC=0` torna al percorso classico.
- **File con scale addestrate:** riconosciuti DeepSeek-V4-Flash (KL 0,234 → 0,212) e GLM-5.3-Flash (KL 0,305 → 0,285), stessa dimensione dei file tcq. Al momento della release non sono pubblicati.

Limiti: test automatici e fixture locali per l’app; nessun collaudo GUI con modello reale. Le misure del motore sono quelle dei documenti citati, su Mac Studio M1 Ultra.
