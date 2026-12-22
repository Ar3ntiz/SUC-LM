# SUC Studio 1.4.9.05 · build 46

I messaggi inviati mentre il modello lavora vengono recepiti al prossimo passaggio sicuro, in ordine FIFO. Il decode in corso termina normalmente. Se la risposta propone un’azione non ancora eseguita, il modello riceve prima l’aggiornamento dell’utente e riconsidera la proposta; la proposta originale rimane nello storico contrassegnata come non eseguita. Una correzione arrivata durante l’approvazione ritira la vecchia proposta senza approvarla; una nuova azione richiede la propria conferma.

Se uno strumento è già partito, il risultato reale viene conservato e inviato insieme al prossimo aggiornamento come messaggio utente separato, prima che il modello scelga l’operazione successiva. Le operazioni non vengono duplicate o annullate implicitamente. I job shell/MCP restano controllabili con i relativi strumenti di stato, attesa e annullamento. Una normale risposta senza azioni può essere seguita immediatamente dall’aggiornamento, senza attendere la conclusione di un intero ciclo dell’agente.

Bozze non inviate e allegati restano separati; pausa, Stop e ripristino mantengono la coda sospesa. Le correzioni nello stesso ciclo non azzerano il limite delle azioni, dei tentativi di recupero o dei subtask. Gli hook UserPromptSubmit ricevono il nuovo testo; le skill esplicite già caricate restano disponibili. Il conteggio del contesto include l’aggiornamento; se serve compattare, i messaggi in attesa non vengono rimossi prima della consegna. Errori e Stop non riavviano automaticamente operazioni già eseguite.

Non è un inserimento di token nel decode già avviato: il server vede il nuovo messaggio nella richiesta successiva. Tempi di risposta del modello, operazioni lunghe e richieste di approvazione possono ancora richiedere attesa. Motore, memoria e Android invariati; nessuna installazione automatica.

## Build 47 — formati di chiamata e ripetizioni

I marcatori `<tool_call>` attaccati alla prosa, anche prima di `run_command(...)` o `suc_action(...)`, vengono riconosciuti come tentativi non canonici: nascosti dalla vista durante lo streaming e inviati al recupero già limitato a due tentativi condivisi per turno. Non vengono interpretati argomenti posizionali né eseguito il JSON dentro un wrapper di funzione. Il modello deve riscrivere un’unica azione nel formato canonico. Codice recintato, codice inline, esempi tra virgolette e blockquote restano testo; lo storico originale non viene riscritto. Le richieste interrotte per lunghezza non vengono ricostruite o ritentate automaticamente.

Un controllo runtime blocca la quarta operazione consecutiva identica se le tre precedenti hanno prodotto lo stesso esito terminale. Per i job esclude identificativi, tempi e cursori, confrontando stato, uscita e output effettivo; osservazioni, attese e annullamenti non contano. Risultati diversi, operazioni diverse interposte e job ancora in corso non attivano il controllo. Il ciclo termina con un avviso e la coda viene sospesa; gli effetti e i risultati precedenti restano archiviati. Un nuovo turno utente può richiedere un’ulteriore prova; per ripetizioni intenzionali lunghe è preferibile un singolo comando esplicito che esegua il ciclo e riporti i risultati. L’euristica non riconosce tutte le forme di mancato progresso e non garantisce che risultati identici significhino assenza di effetti.


## Build 48 — output e recupero dei provider

Il modello riceve un’anteprima JSON dell’output dei comandi entro 8 KiB, con inizio e fine, stato, codice di uscita e metadati espliciti delle omissioni. Il registro mantiene il risultato acquisito con i limiti preesistenti (coda di 256 KiB, letture di 64 KiB); non si promette la conservazione integrale di output arbitrariamente grandi. Lo storico originale resta intatto: la stessa proiezione si applica al reinvio e alla compattazione, con stime coerenti.

Le osservazioni dei job MCP e shell riportano gli esiti falliti senza mostrarli come successo. Quando un server MCP restituisce un errore strutturato `cleanup_incomplete` con `retryable: false`, la connessione non esegue altri strumenti; un tentativo di riuso ferma il turno e mette in pausa la coda. Risolvere il problema nell’app esterna e riconnettere il server dai Settings. Il blocco non si applica agli ordinari errori di input e non termina applicazioni o processi esterni.

Il fix non corregge gli script generati dal modello e non garantisce che REA/Hopper abbia liberato le risorse. Motore, memory policy e Android invariati.


## Build 49 — consegna dei risultati MCP grandi

Un risultato sotto i 4 MiB poteva diventare un messaggio JSON più grande del limite interno e venire scartato prima dell’invio al modello, pur risultando completato nel registro. Il limite interno considera ora l’espansione JSON; il limite originale del risultato MCP resta 4 MiB, quello dei messaggi utente resta invariato. Le copie semanticamente identiche restituite contemporaneamente in content e structuredContent vengono incluse una sola volta; contributi differenti sono preservati.

Il risultato originale è conservato nei messaggi e nel registro. Al modello arriva un’anteprima dichiarata, entro 8 KiB di JSON, che indica le omissioni. È possibile leggere frammenti esatti del job conservato con mcp_status e gli argomenti result_offset e result_limit (1–1000, default 1000). L’offset conta scalari Unicode e next_result_offset indica il seguito. I frammenti sono testo, non necessariamente JSON autonomamente valido. Nessuna nuova esecuzione del provider, approvazione o condivisione tra sessioni; i job restano disponibili soltanto durante il processo e secondo i limiti di ritenzione esistenti, mentre registro e storico restano persistenti. Lo storico precedente beneficia della stessa anteprima senza essere riscritto.

Le sospensioni della protezione contro i cicli hanno un titolo distinto dagli errori dello strumento; la protezione non viene disabilitata. Il fix non modifica Rizin né corregge i comandi prodotti dal modello.

Le anteprime dei risultati grandi sono riutilizzate quando il testo è invariato, con una cache limitata per numero di elementi e memoria. La modifica del testo invalida l’anteprima: lo stesso messaggio non può riutilizzare una versione precedente. Questo evita di decodificare ripetutamente JSON grandi durante gli aggiornamenti dell’interfaccia.
