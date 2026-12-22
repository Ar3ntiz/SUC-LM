# SUC Studio 1.4.9.05 — build 48

- [x] Analizzare la sessione attiva senza modificarne i dati o eseguire gli strumenti richiesti dal modello.
- [x] Limitare il JSON dell’output dei comandi inviato al modello a 8 KiB, mantenendo metadati, codice di uscita e indicazione esplicita dell’omissione. Il registro conserva l’output acquisito entro i limiti esistenti; non conserva integralmente output arbitrariamente grandi.
- [x] Applicare la proiezione anche ai risultati storici e alle stime del contesto, preservando il testo originale nell’archivio.
- [x] Propagare lo stato del job nelle osservazioni MCP e shell: un risultato fallito non viene indicato come completato.
- [x] Sospendere le chiamate della singola connessione MCP dopo `cleanup_incomplete` esplicitamente non recuperabile; fermare e mettere in pausa il turno che tenta di riusarla. Nuova connessione esplicita necessaria dopo la risoluzione nel provider. Nessun retry automatico, nessuna chiusura forzata di Hopper.
- [x] Eseguire regressioni su output Unicode/escape, archivio, contesto, MCP stdio/HTTP, blocco e riconnessione, parsing e steering.
- [x] Compilare Universal 1.4.9.05 build 48 e verificare il pacchetto.
- [x] Sincronizzare i sorgenti e consegnare il pacchetto, senza installazione automatica.

Il fix dell’harness non corregge gli script prodotti dal modello né risolve autonomamente le risorse trattenute da REA/Hopper. Motore C++, policy della memoria e Android invariati.

Le regressioni MCP complete passano su Intel e M1 Ultra per entrambi i trasporti. Contesto, recupero dei formati e loop guard verificati sul M1; proiezione dell’output e localizzazione su entrambe le architetture. L’ulteriore osservazione di un comando shell realmente fallito è verificata su Intel. Evidenze e limiti: `RELEASE_1.4.9.05_QA.json` e `RELEASE_1.4.9.05_B48_TESTS.txt`.

Comandi riproducibili: `SUCStudio/scripts/test-command-jobs.sh`, `test-mcp-jobs.sh`, `test-tool-recovery.sh`, `test-context.sh`, `test-localization.sh` (gli ultimi quattro nella stessa directory scripts). Usare l’SDK macOS 26.5; le fixture HTTP richiedono porte loopback locali. Nessun test richiede il caricamento di modelli o gli strumenti della sessione reale.

Sincronizzati tramite Git il commit applicativo `a52cc04` e il pacchetto verificato nella cartella sorgenti e sul Mac Studio, branch main. Bundle dist aggiornati dalla stessa estrazione dell’installer; le copie precedenti sono preservate in .build. Nessuna installazione o interruzione dell’app attiva. SHA-256 installer: `1da56a7eda9f61f661b8b2f058f681f263072967ef5a51e6580baa45bc6a1328`.
