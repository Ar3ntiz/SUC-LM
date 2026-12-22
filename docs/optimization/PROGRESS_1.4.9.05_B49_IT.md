# SUC Studio 1.4.9.05 — build 49

- [x] Identificare il caso reale in sola lettura: risultato MCP valido da 4.123.314 byte, JSON del job da 4.981.428 byte e limite interno da 4.259.840 byte; risultato presente nel registro ma assente dai messaggi.
- [x] Eliminare la sola duplicazione semanticamente identica fra content testuale JSON e structuredContent, conservando contributi differenti.
- [x] Adeguare il limite interno all’espansione JSON dei risultati validi, lasciando invariati i 4 MiB del risultato MCP e il limite dell’input utente.
- [x] Estendere le anteprime esplicite anche a risultati/errori dei job MCP, mantenendo il testo originale nell’archivio e nel registro.
- [x] Rendere consultabile il risultato conservato nel job tramite mcp_status con result_offset e result_limit, senza nuova esecuzione o approvazione; offset in scalari Unicode, con next_result_offset. Job isolati per sessione e non persistenti al riavvio.
- [x] Distinguere in chat l’operazione sospesa dalla chiamata fallita; protezione contro i cicli invariata.
- [x] Cache delle anteprime limitata a 128 elementi/64 MiB, con confronto del testo per evitare versioni obsolete durante lo streaming.
- [x] Verificare risultati reali delle fixture stdio/HTTP da 4 MiB con espansione JSON fino a circa 24 MiB, deduplicazione, archivio, frammenti, contesto, parsing e lingua.
- [x] Compilare e verificare il pacchetto Universal build 49.
- [x] Sincronizzare e consegnare i sorgenti e il pacchetto verificato.

Nessuna esecuzione degli strumenti REA/Hopper della sessione reale; motore e Android invariati. Le risposte vuote e i warning interni di Rizin restano dati del provider: questo intervento corregge la consegna dei risultati nell’harness.

Le suite MCP, paginazione e cache passano su Intel e M1 Ultra. Sul M1 passano anche compattazione, comandi, recupero dei formati, controllo dei cicli e localizzazione; contesto e payload sono stati riverificati dopo l’aggiunta della cache. Evidenze nel rapporto QA e nel file `RELEASE_1.4.9.05_B49_TESTS.txt`.

Commit applicativo `7b1615d` sincronizzato nella cartella sorgenti e sul Mac Studio, branch main; bundle dist estratti dallo stesso installer verificato, senza installazione. Modifiche preesistenti ai README della cartella sorgenti preservate byte per byte. SHA-256 del pacchetto: `33ac0c387ae2dea4d3dfbc38896741bdbe193b54eaa25225433a734668eee694`.
