# FPNet: com'è fatto, come si addestra, cosa si può migliorare

Stato al 23 novembre 2026, sera (parti 7 e 8 dopo le misure sul decoder, parte 9 con le prove sulle varianti, parte 10
con il piano dal 24 novembre). Riguarda il modello che sta girando ora sul cluster (`cluster/c3_fpoof.sh`, ricetta `dec`
di `src/casmi26/fpnet2.py`, codice del modello in `casmi/fpnet.py` di Ahmed Berat Özer più il nostro override
`src/casmi26/assets/casmi_fpnet_override.py`).

Come leggere questo documento: la parte 1 e la parte 2 descrivono il codice, riga per riga, e sono fatti. La parte 3
elenca i limiti, con accanto la misura che li dimostra quando c'è. Le parti 4, 5 e 6 sono proposte: i guadagni e i
tempi indicati sono mie stime, non misure, e lo dico ogni volta.

---

## 0. La cosa più importante prima di tutto

FPNet ha due ruoli molto diversi, e un miglioramento vale in modo diverso nei due.

| Ruolo | Chi usa l'uscita | Un FPNet migliore aiuta subito? |
|---|---|---|
| Classe 1 e 2 (candidati in un database) | i ranker di Engine 1, il canale PubChem, le soglie di promozione | **No.** Ranker e soglie sono tarati sulla scala dei punteggi del modello vecchio. |
| Classe 3 (decoder BART) | il decoder, che riceve le 10.226 probabilità | **Sì.** Niente a valle è tarato sul modello vecchio: il decoder viene riaddestrato comunque. |

La prima riga non è un'opinione. Gli autori del notebook 0,500 hanno riaddestrato un FPNet che offline aveva una
Tanimoto migliore del 26,5% e lo hanno sostituito 7 volte: ha perso tutte e 7 (da 0,456 a 0,418-0,443). Noi avevamo
già costruito e spedito cinque varianti (`aux`, `dec`, `meta`, `rare`, `wt`).

La seconda riga è dove sta il guadagno. Il decoder ricostruisce la struttura dal fingerprint esatto nel 90% dei casi
(42% in classe 3) e dal fingerprint predetto nel 9%. **Tutta la distanza tra 90% e 9% è errore di FPNet.** Quindi sì,
ha senso migliorarlo, ma come encoder per la classe 3, e senza toccare lo stack 0,500 finché non c'è una prova offline
sull'intera catena.

---

## 1. Struttura attuale, punto per punto

### 1.1 Ingresso: uno spettro diventa una lista di token

1. **Pulizia dei picchi** (`prep_peaks`). Si tengono i picchi con m/z fino al precursore + 2 Da, si normalizza
   all'intensità massima, si scartano quelli sotto 0,001, si tengono i 160 più intensi, si ordina per m/z e si prende
   la radice quadrata dell'intensità.
2. **Un token per picco.** Ogni picco è descritto da tre blocchi concatenati e poi proiettati a larghezza `d`:
   - m/z con codifica di Fourier a più scale (lunghezze d'onda da 0,01 Da a circa 2000 Da);
   - perdita neutra, cioè precursore meno m/z, con la stessa codifica;
   - intensità e intensità al quadrato, con uno strato lineare.
3. **Un token globale** in testa alla sequenza, che riassume la misura: m/z del precursore (Fourier), energia di
   collisione (Fourier, più un flag "energia nota"), numero di spettri fusi, polarità, logaritmo del precursore, e un
   embedding dell'addotto.
4. **Nessuna codifica di posizione.** Lo spettro è trattato come un insieme: l'ordine dei picchi non conta, conta solo
   il loro m/z. È la scelta giusta per questo tipo di dato.

### 1.2 Corpo: un transformer encoder

- Blocchi pre-norm standard: LayerNorm, self-attention a più teste, MLP con espansione 4 e GELU, dropout 0,1.
- Larghezza, profondità e teste vengono lette dal checkpoint di riferimento (`fpnet_full1.pt`). I valori di default del
  codice sono 512, 8 blocchi, 8 teste, che darebbero circa 50 milioni di parametri, di cui 21 milioni nel solo ultimo
  strato lineare (2048 per 10.226). **Questo numero va confermato**: non ho il checkpoint sotto mano. Comando in fondo.
- Sequenza massima: 161 token. È un modello piccolo e corto.

### 1.3 Uscita

- Si concatenano lo stato del token globale e la media degli stati dei picchi (vettore di 2·d).
- **Testa del fingerprint**: MLP (2·d, 2048, 10.226). Un logit per bit.
- **Testa degli elementi**: MLP piccola che predice il logaritmo del numero di atomi di C, H, N, O, P, S, F, Cl, Br, I.
  Serve solo come compito ausiliario in training.

### 1.4 Il bersaglio: 10.226 bit di sette tipi

I bit sono una selezione fatta da questi sette fingerprint RDKit, calcolati per ogni struttura:

| Tipo | Dimensione di partenza | Cosa vede |
|---|---|---|
| ECFP4 | 4096 | intorni circolari di raggio 2 |
| ECFP6 | 4096 | intorni di raggio 3 |
| FCFP4 | 2048 | intorni di raggio 2 per classi funzionali |
| RDKit (cammini fino a 6) | 2048 | cammini lineari e ramificati |
| Atom pair | 2048 | coppie di atomi con la loro distanza |
| Topological torsion | 2048 | sequenze di 4 atomi |
| MACCS | 167 | chiavi strutturali fisse |

Da 16.551 bit ne sono stati scelti 10.226 (`fp_bits.npy`). Un punto che conta più avanti: questi bit sono molto
correlati tra loro. Un intorno ECFP4 è quasi sempre contenuto in un intorno ECFP6, e lo stesso frammento accende bit in
più famiglie.

### 1.5 Come si usa: il punteggio di un candidato

Il punteggio di un candidato con fingerprint `f` è il prodotto scalare `f · z` con i logit predetti. È la
log-verosimiglianza di un modello a bit indipendenti (Bayes ingenuo), a meno di una costante. Per una molecola con più
spettri: fino a 6 spettri, fusi per polarità, logit mediati.

---

## 2. Training attuale, punto per punto

### 2.1 Dati

- 1.701.390 spettri di training, 266.434 gruppi (struttura, polarità), pool di 710.701 candidati.
- Escluse sempre: le molecole K3 (query e loro margine), 13.458 strutture. Nei modelli a parti (`--crc-fold k/4`) è
  escluso anche un quarto delle strutture: in tutto 79.017 strutture non viste.
- **Campionamento del batch**: metà degli esempi è presa uniformemente tra gli spettri, metà uniformemente tra le
  strutture. Senza la seconda metà le molecole con centinaia di spettri dominerebbero.

### 2.2 Augmentation (ricetta `dec`)

- Con probabilità 0,3 lo spettro viene fuso con altri 1-3 spettri della stessa struttura e polarità.
- Eliminazione casuale di picchi (fino al 30%, lasciandone almeno 3).
- Rumore sulle intensità (log-normale, sigma 0,3) e sugli m/z (4 ppm).
- Nel 10% dei casi l'energia di collisione viene nascosta.

Non ci sono, in questa ricetta: picchi di rumore aggiunti, contaminazione da un altro spettro, rimozione del picco del
precursore. Esistono nel codice (variante `aug`) ma sono spenti.

### 2.3 Loss: tre termini sommati

`loss = ranking + 20 · BCE + 0,1 · MSE elementi`

1. **Ranking contrastivo sui candidati.** Per ogni esempio: la struttura vera più 127 candidati del pool presi a caso
   nella stessa finestra di massa (±10 ppm), più fino a 12 strutture di PubChem della stessa finestra. Ognuno riceve il
   punteggio `f · z` e si applica una cross-entropy che vuole la vera al primo posto. I candidati con la stessa chiave
   della vera sono mascherati. È esattamente il compito del canale PubChem, ed è il motivo per cui si chiama `dec`.
2. **BCE sui 10.226 bit**, peso 20. Tutti i bit pesano uguale.
3. **MSE sul conteggio degli elementi**, peso 0,1.

### 2.4 Ottimizzazione

- AdamW, lr 4e-4, weight decay 0,01, beta (0,9, 0,98), gradiente tagliato a norma 1.
- Batch 256, precisione mista bf16.
- **Il learning rate segue il tempo, non i passi**: 1500 passi di riscaldamento, poi coseno fino al 5% del valore
  iniziale alla fine dei 360 minuti. Per questo non esiste uno stop anticipato: fermarsi prima lascia il modello a metà
  discesa.
- Validazione ogni 30 minuti sulle molecole K3 del fold di validazione (33 gold, 159 silver): MRR@25 nella finestra
  PubChem. Alla fine si tiene il checkpoint con la media migliore, non l'ultimo.

### 2.5 Numeri misurati

| Cosa | Valore | Da dove |
|---|---|---|
| Velocità sulla L4 libera | 662 esempi al secondo, attesa dei dati 0% | log della parte 1 |
| Passi in 360 minuti | circa 55.900 (14,3 milioni di esempi) | calcolato |
| Validazione a 30, 60, 90 minuti | gold 0,15 / 0,21 / 0,25, silver 0,19 / 0,29 / 0,36 | log della parte 1 |
| Bit veri per molecola (mediana) | 893 | 4.245 molecole K3 |
| Bit predetti accesi (logit sopra 0) | 1.481 | idem |
| Bit veri riconosciuti | 54% | idem |
| Bit falsi accesi | 11,6% | idem |
| Tanimoto con il fingerprint vero (mediana) | 0,246 | idem |

"Attesa dei dati 0%" significa che il collo di bottiglia è la GPU, non la preparazione dei batch.

---

## 3. Limiti dell'impianto attuale

Ordinati da quello che secondo me pesa di più.

1. **Sbaglia metà dei bit veri e ne accende troppi.** 54% di richiamo con 11,6% di falsi positivi su 10.226 bit vuol
   dire circa 480 bit giusti e 1.080 sbagliati per molecola. Per ordinare candidati basta, perché conta solo la
   differenza tra candidati. Per il decoder no: riceve un fingerprint che non somiglia a nessuna molecola reale.
2. **Gli spettri della stessa molecola vengono schiacciati.** Con più spettri a energie diverse, il modello o li vede
   uno alla volta o li riceve fusi in un'unica lista di picchi, dove l'informazione "questo frammento compare solo ad
   alta energia" è persa. Il test ha in media 3 spettri per molecola.
3. **Il training non somiglia al test.** Il test è tutto timsTOF, ha 3,0 spettri per molecola contro 6,3, e il 64,5%
   delle molecole ha solo [M+H]+. Il training pesca da tutte le librerie e da tutti gli strumenti in proporzione a
   quanti spettri hanno. Le predizioni che usiamo per valutare usano fino a 6 spettri.
4. **Nessuna relazione esplicita tra picchi.** La differenza di massa tra due frammenti è l'informazione chimica più
   diretta di uno spettro (una perdita di acqua, di uno zucchero, di CO2). Il modello ha solo m/z e perdita neutra dal
   precursore: le differenze tra frammenti deve ricavarle da solo dalle codifiche di Fourier.
5. **Il punteggio assume bit indipendenti, ma non lo sono.** Sette famiglie che descrivono gli stessi frammenti: un
   frammento riconosciuto viene contato più volte, uno mancato pesa più volte. È la stessa ragione per cui il rumore
   "un bit alla volta" del pre-training BART non imitava gli errori veri di FPNet.
6. **I negativi del ranking sono scelti a caso.** 127 candidati casuali nella finestra: dopo le prime ore quasi tutti
   sono facili e il termine di ranking insegna poco. Nessuna ricerca dei negativi difficili.
7. **Tutti i bit pesano uguale nella BCE.** I bit rari, che sono quelli che distinguono, hanno pochissimi esempi
   positivi. La variante `rare` esiste ed è spenta.
8. **Si tiene un solo checkpoint**, scelto su 192 molecole. La scelta è rumorosa, e non c'è media dei pesi.
9. **Si parte da zero ogni volta.** Il checkpoint di riferimento serve solo a copiare l'architettura. Per i modelli a
   parti è obbligatorio (un modello pre-addestrato avrebbe già visto le molecole da escludere). Per il modello finale
   no.

---

## 4. Miglioramenti, con costo e guadagno atteso

Le stime di guadagno sono mie e non misurate. La colonna "Come si giudica" dice quale numero deve muoversi perché il
cambiamento valga.

### 4.1 Senza riaddestrare (ore di CPU)

| # | Cosa | Costo | Cosa mi aspetto | Come si giudica |
|---|---|---|---|---|
| A1 | **Pesi per famiglia di bit.** Punteggio = somma su 7 famiglie di `w · (f · z)`, con 7 pesi stimati sulle predizioni oneste K3. Corregge in parte il limite 5. | 1 ora di CPU | piccolo ma quasi gratis | MRR@25 nella finestra PubChem su K3, con validazione incrociata |
| A2 | **Calibrazione per bit** (variante `cal`, già scritta): `z' = a·z + b` per bit. | 1 ora | piccolo per il ranking, utile per il decoder perché le probabilità diventano oneste | Tanimoto e richiamo dei bit su K3 |
| A3 | **Predizioni con 3 spettri invece di 6** per le coppie del decoder. Avvicina l'ingresso del decoder a quello del test. | mezz'ora di GPU, i modelli sono salvati | toglie una differenza tra training e test | hit@25 del decoder |
| A4 | **Media di più checkpoint** dello stesso training invece del migliore singolo. Richiede di salvarli: una riga. | nessuno | piccolo, riduce il rumore della scelta | validazione |

### 4.2 Stesso modello, training diverso (un training da 6 ore per prova)

| # | Cosa | Costo | Cosa mi aspetto | Come si giudica |
|---|---|---|---|---|
| B1 | **Batch che somigliano al test**: più peso a timsTOF e a enveda-180, 1-3 spettri fusi con la distribuzione del test, mix di addotti del test. La variante `wt` fa la prima parte. | zero tempo in più | medio. È il limite 3. | validazione gold (sono molecole timsTOF) |
| B2 | **Negativi difficili**: ogni tanto si calcolano i candidati che il modello stesso mette in alto e si usano quelli come negativi. | +10-15% di tempo | medio per il ranking, nullo per il decoder | MRR nella finestra |
| B3 | **Peso ai bit rari** (variante `rare`, già scritta). | zero | medio per il decoder, incerto per il ranking | richiamo dei bit rari, hit@25 |
| B4 | **Augmentation timsTOF** (variante `aug`, già scritta): picchi di rumore, contaminazione, precursore assente. | zero | piccolo | validazione gold |
| B5 | **Media mobile dei pesi (EMA)** durante il training. | zero | piccolo ma affidabile, e permette budget più corti | validazione |
| B6 | **Token di strumento e libreria, energia nel centro di massa, Fourier fino a 0,0001 Da** (variante `meta`, già scritta). | zero | piccolo-medio: risolve il difetto di massa | validazione |

Quattro di queste sei esistono già come varianti e sono state provate una alla volta sul canale PubChem. Non sono mai
state giudicate **come ingresso del decoder**, che è un criterio diverso: per il decoder contano i bit giusti, per il
canale conta l'ordine dei candidati.

### 4.3 Architettura (richiedono codice nuovo)

| # | Cosa | Costo | Cosa mi aspetto | Come si giudica |
|---|---|---|---|---|
| C1 | **Tutti gli spettri della molecola in una sola sequenza.** Ogni picco porta anche l'embedding dell'energia e dell'addotto del suo spettro. Niente più fusione dei picchi né media dei logit. Risolve il limite 2. | sequenze fino a 3 volte più lunghe: stimo training 1,5-2 volte più lento a parità di passi | **il più promettente**: è l'unico che dà al modello informazione che oggi non vede | validazione, Tanimoto su K3 |
| C2 | **Differenze di massa tra picchi come bias dell'attenzione.** Per ogni coppia di picchi, la differenza di m/z passa da una piccola rete e si somma ai punteggi di attenzione. Risolve il limite 4. | +20-30% di tempo | medio | validazione |
| C3 | **Uscita compressa.** Invece di 10.226 logit indipendenti, il modello predice un vettore di qualche centinaio di dimensioni (componenti principali dei fingerprint del pool) più i bit. Risolve il limite 5 e toglie 20 milioni di parametri. | zero, il modello diventa più piccolo | incerto | MRR e Tanimoto |
| C4 | **Modello più largo o più profondo.** | proporzionale | incerto: la curva di validazione dirà se il modello attuale è già saturo | curva di validazione |

### 4.4 Cosa viene dai due PDF

Dal corso di deep learning:

- **Insiemi di punti e Deep Sets (cap. 9).** Lo spettro è un insieme di punti (m/z, intensità). L'impianto attuale è
  già un transformer su insiemi, quindi qui non c'è nulla da cambiare. C1 è l'estensione naturale: un insieme di insiemi.
- **Metric learning, SimCLR e CLIP (cap. 2 e 3).** Il termine di ranking è già una loss contrastiva tra spettro e
  struttura. Quello che manca è il contrasto **tra spettri**: due spettri della stessa molecola devono dare lo stesso
  vettore. Si aggiunge come quarto termine della loss, costa poco e rende il modello stabile al variare dell'energia.
- **Apprendimento auto-supervisionato (cap. 2).** Mascherare una parte dei picchi e chiedere al modello di predirli.
  Non richiede etichette, quindi si può fare **anche sugli spettri del test** dentro il notebook: è l'unico modo pulito
  di adattare l'encoder al timsTOF. È la versione per FPNet del test-time tuning che volevi per BART.
- **Denoising con livello di rumore in ingresso (cap. 5).** Dare al modello un indicatore di quanto è rumoroso lo
  spettro (numero di picchi, intensità del picco base, che il test fornisce). Una riga nel token globale.
- **Grafi (cap. 10).** Sostituire il fingerprint del candidato con un encoder a grafo della molecola, addestrato insieme
  all'encoder dello spettro come in CLIP. Potente ma impraticabile sui 105 milioni di PubChem nel notebook. Avrebbe
  senso solo per riordinare i primi 100 candidati, cioè proprio il punto dove tutti hanno perso sul board. Non lo
  consiglio adesso.
- **Riconoscimento open-set (cap. 4.10).** È il problema della classe 3 detto con un altro nome: capire quando la
  risposta non è tra i candidati. Una piccola testa addestrata sulle predizioni fuori fold darebbe il "cancello" che
  decide in quali molecole inserire le proposte del decoder. Utile quando il decoder funzionerà.
- **Diffusione, GAN, VAE (cap. 6 e 7).** Riguardano il generatore, non FPNet. La diffusione l'abbiamo già valutata
  (DiffMS) e chiusa.
- **Explainability (cap. 12).** Mappe di salienza sui picchi: non migliora il modello, ma dice quali bit dipendono da
  quali picchi. Strumento di diagnosi.

Dal corso di statistica computazionale:

- **Campionamento stratificato e per importanza (cap. 5).** È la base teorica di B1: pesare gli esempi di training con
  il rapporto tra la distribuzione del test e quella del training.
- **Riduzione di dimensione, POD e autoencoder (cap. 7.6-7.9).** È C3.
- **Analisi di sensitività (cap. 8).** Applicata alle sette famiglie di bit: togliendone una alla volta si vede quali
  servono davvero. Si fa in un'ora sulle predizioni K3 e dice se si può accorciare l'uscita.
- **Inferenza bayesiana e calibrazione (cap. 10).** È A1 e A2: il punteggio è una verosimiglianza, e funziona se le
  probabilità sono calibrate.
- **Copule gaussiane (cap. 2.5.3).** È quello che già usiamo per il rumore del pre-training BART. Il passo in più è
  stimare la correlazione vera tra gli errori dei bit dalle predizioni fuori fold, invece di un solo fattore comune.
- **Monte Carlo, MCMC, filtri di Kalman, quasi-Monte Carlo.** Non vedo un uso sensato qui.

---

## 5. Di quanto si può accorciare il training

Il training è limitato dalla GPU. Tre strade, dalla più sicura.

1. **Sapere se 360 minuti servono.** Il file `full-360m.json` del modello K3 contiene la curva di validazione ogni 30
   minuti. Se la curva è piatta da 240 minuti in poi, si scende a 240 senza perdere nulla, cioè un terzo in meno.
   **È un dato che abbiamo già e che non ho ancora guardato.** Comando in fondo.
2. **Alleggerire il termine di ranking.** A ogni passo si spacchettano in virgola mobile a 32 bit i fingerprint di
   256 esempi per 140 candidati per 10.226 bit: 1,4 GB, il tensore più grosso del training (è quello che ha fatto
   cadere la parte 0). Tenerlo a 16 bit dimezza quella memoria. Stimo un guadagno di velocità tra il 20 e il 40%, da
   misurare.
3. **Partire da un modello già addestrato** per il modello finale del test: bastano 60-90 minuti invece di 360. Non
   vale per i modelli a parti, che devono partire da zero per restare onesti.

Con EMA (B5) più le prime due, la mia stima è un training da 180-240 minuti con la stessa qualità di oggi. Per le
quattro parti significherebbe 7-8 ore invece di 14.

Quello che allunga il training: C1 (fino a 2 volte), C2 (+20-30%), B2 (+10-15%).

---

## 6. Varianti per migliorarlo di molto

Tre pacchetti, in ordine di ambizione. Ognuno si giudica con lo stesso numero: hit@25 del decoder sui fingerprint
predetti, sulle 36 molecole K3 di classe 3 e sulle 300 altre.

**Variante 1, "allineata al test" (nessun codice nuovo nell'architettura).** B1 + B3 + B5 + B6 + A2 + A3. Un training
da 6 ore. È la prova che costa meno e dice se il modello attuale è limitato dai dati o dall'architettura.

**Variante 2, "multi-spettro" (la mia raccomandazione).** Variante 1 più C1 e C2, più il termine contrastivo tra
spettri della stessa molecola. Circa due giorni di lavoro sul codice, training da 10-12 ore. È l'unica che aggiunge
informazione che il modello oggi non riceve.

**Variante 3, "encoder e decoder insieme" (solo per la classe 3).** Si toglie il collo di bottiglia dei bit: il
decoder BART riceve direttamente il vettore interno di FPNet (2·d numeri) oltre alle probabilità dei bit, e i due si
addestrano insieme sulle coppie spettro-struttura. È l'impianto del lavoro di Mismetti e colleghi che avevi indicato
come fonte, ed è quello su cui il loro test-time tuning ha senso. Richiede di portare la lettura degli spettri dentro
il trainer del decoder. Lo farei solo se il fine-tuning in corso supera la soglia.

---

## 7. Cosa è stato misurato dopo il 22 novembre

| Cosa | Risultato | Cosa ne segue |
|---|---|---|
| Curva di validazione del modello K3 (5.1) | 180 min 0,361, 300 min 0,380, 360 min 0,369 | 180 minuti bastano: ogni prova costa 3 ore |
| A1, pesi per famiglia di bit (fuori fold, 4.245 molecole K3) | MRR@25 da 0,339 a 0,356; silver da 0,455 a 0,507; gold fermo (0,249 e 0,251) | i pesi valgono circa 0,1 ciascuno: il punteggio `f · z` è troppo sicuro di sé. Le famiglie più specifiche sono le peggio predette (richiamo ECFP6 15%, torsioni 18%) |
| Decoder BART sulle predizioni oneste (fine-tuning, quattro tentativi) | si ferma al 23-25% delle 300 molecole e a 4-6 su 36 di classe 3, con la formula vera | il plateau non dipende da passi o learning rate |
| Decoder nelle condizioni del test (formula dalla massa) | molecole mancate dal retrieval: risposta nelle prime 23 per il 21-22%; classe 3: 2-3 su 29 | dove serve, il decoder riceve un fingerprint sbagliato |
| Formula stimata dal fingerprint predetto (formfit) | carbonio esatto nel 31% dei casi, errore tipico 1,65 atomi; formula vera tra le prime 3 nel 24% della classe 3 | dal fingerprint predetto non si ricava nemmeno la formula |

La conclusione è la stessa da tre misure indipendenti: **il limite della classe 3 e delle molecole mancate dal
retrieval è il fingerprint di FPNet, non il decoder.** Quindi la linea BART si chiude con la prova sul board del
notebook 0,500 più decoder, e il lavoro passa a FPNet.

## 8. Parte C: le prove su FPNet

**Come si confronta.** Ogni variante è addestrata come il modello K3 (tutte le molecole K3 escluse), 180 minuti a
batch 256, e poi predice le 4.245 molecole K3. `cluster/c3_fpcmp.py` mette le varianti nella stessa tabella, sulle
stesse molecole, con due misure perché il modello ha due utilizzatori:

- **retrieval** nella finestra PubChem: MRR@25, primo posto, prime 25, e il confronto molecola per molecola con la base;
- **qualità del fingerprint**: richiamo e falsi accesi a logit > 0, Tanimoto, e R-precision (tra gli n bit che il
  modello mette più in alto, con n = bit veri, quanti sono veri). L'R-precision non dipende da dove cade lo zero dei
  logit, quindi resta equa per una variante addestrata con un'altra loss.

Il gruppo che conta di più è gold + silver: sono le molecole timsTOF, lo strumento del test.

**Primo giro (un job, circa 6 ore e mezza, due prove alla volta):** un disegno due per due.

| | loss attuale | loss `rare` (peso ai bit rari, focale) |
|---|---|---|
| ingresso e campionamento attuali | `dec` (base a parità di tempo e batch) | `dec+rare` |
| ingresso `meta` (Fourier fino a 0,0001 Da, energia nel centro di massa, token di strumento e libreria) e campionamento `wt` (più timsTOF e prodotti naturali) | `dec+meta+wt` | `dec+meta+rare+wt` |

La base `dec` a 180 minuti serve perché il modello K3 in uso è stato addestrato 360 minuti a batch 64: confrontare con
quello mescolerebbe tre differenze. La prima coppia è `dec` e il pacchetto completo: dopo tre ore si sa se il
pacchetto muove qualcosa, dopo sei da dove viene.

**Come si legge.** Una variante vale se su gold + silver migliora l'MRR@25 di più di due errori standard (colonna
"vs") oppure l'R-precision, senza peggiorare l'altra misura. Soglia pratica: +0,02 di MRR@25 o +0,02 di R-precision.

**Dopo, secondo l'esito.**

1. Se il pacchetto vince: stessa variante con media mobile dei pesi (B5) e augmentation timsTOF (`aug`), poi le
   predizioni fuori fold per tutte le strutture (quattro parti da 3 ore) e un nuovo fine-tuning del decoder. È solo a
   quel punto che la catena intera dice se la classe 3 risale.
2. Se non si muove nulla: il modello è limitato dall'architettura, non dalla ricetta. Si passa a C1 (tutti gli
   spettri della molecola in una sola sequenza) e C2 (differenze di massa tra picchi nell'attenzione), cioè la
   Variante 2 della parte 6.
3. In nessuno dei due casi il modello nuovo entra nello stack 0,500 al posto di quello vecchio senza una prova
   sull'intera catena: è la sostituzione che ha già perso 7 volte (parte 0).

## 9. Le prove del 23 novembre

Tutte a 180 minuti, batch 256, K3 escluso; 4.245 molecole K3 (245 gold, 1.000 silver, 3.000 bronze). Tabella completa
in `$CASMI_RESULTS/c3/fpvar.log`, controllo dei token in `$CASMI_RESULTS/c3/fptok.log`.

| Modello | MRR@25 tutte | gold | silver | bronze | R-precision |
|---|---|---|---|---|---|
| `dec`, 180 minuti (riferimento) | 0,3454 | 0,2683 | 0,4595 | 0,3137 | 0,346 |
| modello in uso (360 minuti, batch 64) | 0,3387 | 0,2494 | 0,4551 | 0,3072 | |
| `dec+meta+rare+wt`, token standard | 0,2490 | 0,1041 | 0,4461 | 0,1951 | +0,043 |
| lo stesso modello, senza token | 0,3331 | 0,2545 | 0,4499 | 0,3006 | +0,035 |
| `dec+mz+rare` | 0,3534 | 0,2678 | 0,4404 | 0,3313 | 0,396 (+0,050) |
| `dec+mz+rare+wt` | 0,3405 | 0,2473 | 0,4558 | 0,3097 | +0,036 |

**I token di sorgente fanno danno.** Lo stesso modello `dec+meta+rare+wt` interrogato con token diversi:

| Token dati al modello | gold | bronze |
|---|---|---|
| standard: timsTOF ed enveda-180 per ogni spettro | 0,1041 | 0,1951 |
| strumento vero, libreria enveda-180 | 0,1043 | 0,2942 |
| strumento e libreria veri | 0,1415 | 0,3271 |
| nessun token | 0,2545 | 0,3006 |

Anche con i token veri gold resta a 0,14 contro 0,27 della base. I token di libreria e di strumento funzionano come
un'ipotesi sulla regione chimica: il modello impara "timsTOF vuol dire le molecole di enveda-180" e la applica anche
dove è falsa (è una mia lettura della tabella, non un conteggio). Il test è tutto timsTOF ma di chimica diversa, quindi
niente token di sorgente. Per questo esistono le varianti `mz` (la codifica m/z e l'energia nel centro di massa di
`meta`, senza token) e `inst` (il solo token di strumento, sconsigliata per lo stesso motivo).

**Cosa resta.**

- `mz` e `rare` insieme migliorano la qualità del fingerprint di 0,05 di R-precision in tutti i gruppi (gold +0,052,
  silver +0,041, bronze +0,053).
- Sul retrieval l'effetto è quasi nullo: tutte +0,008 ± 0,004, bronze +0,018 ± 0,005, silver −0,019 ± 0,010, gold fermo.
- `wt` sposta solo qualità da gold a silver (gold −0,021): scartato.
- 180 minuti a batch 256 fanno meglio del modello in uso (360 minuti, batch 64).

**Variante scelta: `dec+mz+rare`.** Non provate: `dec+rare` da solo, `dec+mz+rare+aug`.

**La catena partita la notte del 23** (mai girata prima sul cluster con un altro FPNet):

1. `c3fpoof2`: `env C3O_VARIANT=dec+mz+rare C3O_MIN=180 bash cluster/c3_fpoof.sh 0 1 2 3`, quattro modelli a parti,
   riepilogo in `$CASMI_RESULTS/c3/fpoof-dec_mz_rare.log`.
2. `c3bartft4`: `env C3H_STEPS_A=24000 C3H_STEPS_B=16000 bash cluster/c3_bart_ft4.sh`, due fine-tuning del decoder su
   quelle predizioni, log in `$CASMI_RESULTS/c3/bart_ft4_{a,b}-dec_mz_rare.log`.
3. Nello stesso job, la misura nelle condizioni del test: `$CASMI_RESULTS/c3/bart_gen-dec_mz_rare.log`.

Per leggere tutto in una volta:

```
cat /work/$USER/casmi-results/c3/fpoof-dec_mz_rare.log
grep -a "EVAL\|DONE" /work/$USER/casmi-results/c3/bart_ft4_*-dec_mz_rare.log | sed 's/ | true_c3.*| pred_c3/ | pred_c3/' | cut -c1-300
cat /work/$USER/casmi-results/c3/bart_gen-dec_mz_rare.log
```

## 10. Piano dal 24 novembre

Il rumore del board tra due rilanci uguali è circa 0,002: conta solo una differenza di almeno 0,003.

**Attese (stime mie, non misure).**

| Risultato | Riferimento | Attesa | Soglia |
|---|---|---|---|
| A: decoder alternato alla coda, dalla posizione 3 | base 0,500 | 0,503-0,508 | 0,503 |
| push-10: decoder nelle posizioni 3-12, poi la coda attuale | base 0,500 | 0,503-0,510 | 0,503 |
| push-23: decoder da solo nelle posizioni 3-25 | base 0,500 | 0,498-0,509 | misura: punteggio meno 0,500 = resa del decoder meno coda attuale (0,006-0,011) |
| catena, 300 molecole K3 con formula vera, risposta nelle prime 25 | 24-25% | 27-31% | 30% |
| catena, classe 3 con formula vera | 4-6 su 36 | 5-8 su 36 | nessuna: 36 molecole sono troppo poche |
| catena, molecole mancate dal retrieval nelle condizioni del test, coda | 0,037-0,040 | 0,040-0,050 | 0,045 |

Do alla catena circa una probabilità su tre di superare la soglia.

**Le 5 submission.** "Il decoder paga" = almeno una delle submission del 23 arriva a 0,503.

| Board | Catena | Submission |
|---|---|---|
| il decoder paga | supera la soglia | 1. il modo migliore con il nuovo FPNet e i nuovi decoder (pomeriggio: va prima caricato il dataset); 2. lo stesso modo rilanciato com'è, per il rumore; 3. una variante di K. Due di riserva |
| il decoder paga | sotto la soglia | 1. il modo migliore rilanciato com'è; 2 e 3. K diverso, 2 formule invece di 4. Due di riserva |
| il decoder non paga | supera la soglia | una sola: nuovo FPNet e nuovi decoder in push-10. Se non arriva a 0,503 il decoder sul board è chiuso |
| il decoder non paga | sotto la soglia | nessuna |
| le tre del 23 identiche alla base alla terza cifra | qualsiasi | prima verificare che la cella parta nel rerun (parte solo sotto le 8 ore): serve la durata di una submission della base |

**Test-time tuning.** Parte solo se il decoder paga sul board. Per il decoder: pochi minuti di fine-tuning nel
notebook sulle coppie del test (fingerprint predetto, struttura al primo posto dello stack, giusta nel 45,6% dei casi).
Per FPNet: mascherare picchi degli spettri del test e predirli, senza etichette. Prima offline su K3 con gold e silver
come finto test (un giorno), poi serve tempo nel notebook.

**C1 e C2.** Partono il 24 in ogni caso: le ricette sono state misurate e il guadagno è piccolo, la prossima leva è
l'architettura. C1 circa due giorni di codice (dati, modello, valutazione, parte Kaggle) e richiede il pacchetto
`casmi` che sta solo sul cluster (`/scratch_local/$USER/casmi/fpn2-k3/code/casmi/`). C2 sopra C1 se C1 guadagna. Nelle
ore libere delle GPU: `dec+mz+rare+aug`, `dec+rare`, media mobile dei pesi (B5).

**Calendario.**

| Quando | Cosa |
|---|---|
| martedì 24, mattina | board e catena, si decidono le submission |
| martedì 24, pomeriggio | se serve, pacchetto Kaggle con il nuovo FPNet; inizio del codice di C1; varianti a basso costo sulle GPU |
| mercoledì 25 | primo addestramento di C1 nella notte; test-time tuning offline se il board è positivo |
| giovedì 26 | tabella di C1 contro `dec+mz+rare`; test-time tuning sul board se offline funziona |
| venerdì 27 | C2 sopra C1 se C1 ha guadagnato, poi la catena completa con il modello migliore |

## 11. Risultati del 24 novembre e quarta voce nel canale PubChem (25 novembre)

Varianti addestrate come il modello K3 (360 minuti, stesse molecole tenute fuori), MRR nella finestra PubChem sulle molecole K3:

| Variante | Tutte | Gold (250 prodotti naturali) |
|---|---|---|
| ricetta in uso, 360 min | 0,3387 | 0,2494 |
| `dec` | 0,3454 | 0,2683 |
| `dec+mz+rare+bkt` | 0,3764 | 0,3098 |
| `dec+mz+rare+bkt+c2` | **0,3801** | **0,3169** |

Chiuse senza guadagno: `multi` (tutti gli spettri in una sequenza), `aug`, il decoder. La ricetta migliore è `dec+mz+rare+bkt+c2`
(`c2` = le differenze di massa tra picchi come bias dell'attenzione, estensione `mdiff`).

Con quella ricetta sono stati addestrati i due modelli per il notebook, su tutte le strutture (variante `all`, 140 tenute
fuori solo per scegliere il checkpoint): `engine1-fp-k3/models/var360-dec_mz_rare_bkt_c2_all.pt` e `..._all_s1.pt`.

**Quarta voce (FP4).** I due modelli entrano nel canale PubChem del notebook da 0,509 accanto ai tre modelli pubblici:

- `cluster/fpall_pack.sh` fa il dataset Kaggle `robertomanea/casmi26-fpall` (modelli, codice, bit) e prima di caricarlo
  esegue sul cluster lo script di previsione del notebook su 12 molecole.
- `scripts/cells/fp4_voice.py` (cella messa prima della cella di run) calcola le nostre previsioni in un processo a parte,
  con la ricetta misurata sul cluster (al più 6 spettri, uniti per polarità), e a pipeline finita controlla che la voce
  sia entrata nelle liste.
- `scripts/nb_fp4.py` modifica la cella PubChem della pipeline fissata (hash ricalcolato): i candidati solo-PubChem sono
  ordinati con z(pubblici) + W · z(nostri), riportato sulla scala del punteggio pubblico, più la popolarità come prima.
  Le quantità delle soglie (600 e 150 sui logit grezzi) restano dei soli modelli pubblici. I nostri primi N1 candidati
  della finestra di massa si aggiungono ai 5000 scelti dai modelli pubblici.
- `scripts/ship_0509_fp4.sh` spedisce (W = 0,5 e N1 = 1000 di default; `W=1.0` per voci alla pari).

Niente è silenzioso: dataset mancante, bit diversi, previsione fallita o canale girato senza la voce fermano il notebook.
Non misurato: il peso giusto tra le due voci (i modelli pubblici hanno visto le molecole K3, un confronto onesto non c'è).

**Varianti del 25 novembre** (240 minuti, K3 tenuto fuori, sopra `dec+mz+rare+bkt+c2`):

- `con`: contrasto tra spettri. Un quarto del batch sono coppie di due spettri della stessa struttura (energia, addotto
  o polarità qualsiasi; con un solo spettro, due viste aumentate). Un quarto termine della loss (contrastiva
  supervisionata, temperatura 0,1, peso 0,5) avvicina i vettori interni degli spettri della stessa struttura contro
  tutte le altre del batch. Modello e checkpoint non cambiano. Costo: 192 estrazioni distinte per batch invece di 256.
- `npw`: campionamento pesato solo per la somiglianza a prodotto naturale, peso `clip(1 + np_likeness, 0,5, 4)` sulle
  due metà del batch. `wt` aveva tre cambi insieme (timsTOF ×3, cioè verso la libreria sintetica enveda-180, NP ×2,
  tetto alle strutture molto misurate) e aveva tolto 0,021 a gold: questa è la prima da sola e più forte.

```
bash cluster/submit.sh --name c3fp240 --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 10 --no-stage -- env C3V_MIN=240 C3V_REF=dec+mz+rare+bkt+c2 bash cluster/c3_fpvar.sh dec+mz+rare+bkt+c2+con dec+mz+rare+bkt+c2+npw dec+mz+rare+bkt+c2 dec+mz+rare+bkt+c2+con+npw
```

Risultati (MRR nella finestra PubChem, K3 tenuto fuori; tutte / gold / silver / bronze):

| Modello | Tutte | Gold | Silver | Bronze | campioni/s |
|---|---|---|---|---|---|
| ricetta in uso, 360 min | 0,3387 | 0,2494 | 0,4551 | 0,3072 | |
| `dec+mz+rare+bkt+c2`, 360 min | 0,3801 | 0,3169 | | | |
| `…+con`, 240 min | 0,3385 | 0,2779 | 0,3981 | 0,3236 | 894 |
| `…+npw`, 240 min | 0,3753 | 0,3163 | 0,4662 | 0,3498 | 1397 |

`con` perde: i bit sono buoni come prima (R-prec 0,419) ma l'ordine dei candidati peggiora e il training è più lento del 36 %
(batch a 76 token invece di 59). Chiusa in questa forma. `npw` in 240 minuti vale quanto `bkt+c2` in 360: nessun guadagno
dimostrato (errore su gold 0,019). La validazione è piatta da metà training in poi in tutte e due: addestrare più a lungo non
serve. Il job del confronto a pari budget (`bkt+c2` a 240 minuti e `con+npw`) è stato fermato a metà.
Con la correzione qui sotto resta aperta una sola prova di training: il peso verso i prodotti naturali (`nps`).

**Correzione (25 novembre, sera): `npw` non ha mai agito.** Leggeva la colonna `np_likeness` del pool, che per le strutture
di training è vuota: ogni peso valeva 1 (il log lo diceva: quantili `nan`, 0,0 % di strutture sopra zero). La riga `…+npw`
della tabella è quindi la ricetta `dec+mz+rare+bkt+c2` a 240 minuti, cioè il riferimento a pari budget (0,3753 / 0,3163), e
la frase "`npw` vale quanto `bkt+c2`" non dice niente sul peso verso i prodotti naturali. Anche il fattore NP di `wt` leggeva
la stessa colonna: il −0,021 di `wt` su gold viene dagli altri due cambi.

Variante corretta, `nps`: il punteggio di somiglianza a prodotto naturale di RDKit (Ertl 2008) calcolato dagli SMILES delle
strutture di training (salvato in `shared/train_np_score.npy`), peso `clip(1 + s, 0,5, 4)`. `nps2` è la dose forte,
`clip(2^s, 0,25, 8)`. Il training si ferma se i punteggi mancano o se i pesi sono tutti uguali. `npw` ora dà errore.

```
bash cluster/submit.sh --name c3fpnps --host gpu01 --gpus 2 --cpus 32 --mem 160 --hours 6 --no-stage -- env C3V_MIN=240 C3V_REF=dec+mz+rare+bkt+c2+npw bash cluster/c3_fpvar.sh dec+mz+rare+bkt+c2+nps dec+mz+rare+bkt+c2+nps2
```

## 12. La nostra voce nel tier virtuale (25 novembre)

Stato del board: base 0,509. La cella "reopen" (librerie esterne e PubChem riaperti dove E180X aveva spostato il primo) ha dato
ancora 0,509: chiusa. La quarta voce nel canale PubChem (peso 0,5, 1000 candidati in più) è in valutazione.

Il tier virtuale è lo strato del notebook pubblico che propone strutture che nessun database contiene: tutti i derivati a
un passo delle strutture del pool, nella finestra di massa, ordinati dall'impronta prevista dai tre modelli pubblici più
un prior sulla via di derivazione. È lì che i nostri modelli possono contare per la classe 3.

- `scripts/nb_fp4.py --tier 1` modifica `vt_core.py` e `vt_runner.py` dentro la cella del tier (cella del notebook, non della
  pipeline fissata: con `--channel 0` l'hash della pipeline non cambia e il canale PubChem resta quello pubblicato).
  Ogni derivato della finestra riceve anche il punteggio dei nostri modelli. Il punteggio d'impronta del tier diventa
  z(pubblici) + TW · z(nostri), con le due z calcolate sulla finestra, e la somma di nuovo standardizzata. La stessa
  trasformazione è applicata alle risposte della pipeline, perché la regola di inserimento confronta le due cose.
  Prior, i due scorer neurali e la regola di inserimento restano quelli pubblicati.
- `scripts/cells/fp4_voice.py` ha tre interruttori: `FP4_CHANNEL`, `FP4_TIER`, `FP4_TW`. In fondo alla cella del tier una
  riga chiama `_fp4_tier_audit`: se il tier è fallito o ha girato senza la nostra voce il notebook si ferma.
- `scripts/ship_0509_fp4t.sh` spedisce: `TW=0.5` di default, `CHANNEL=1` per avere anche la voce nel canale PubChem.

Controlli locali su dati finti: senza la variabile il tier scrive i record pubblicati; peso 0 o voce uguale ai modelli
pubblici non cambiano niente; peso 0,5 segue la formula; una molecola senza le nostre previsioni tiene il record pubblicato.
Non misurato offline: se la voce aiuta davvero sui derivati (serve il board).

```
bash scripts/ship_0509_fp4t.sh > kout-logs/casmi26-0509-fp4t.log 2>&1; tail -n 40 kout-logs/casmi26-0509-fp4t.log
```

## Comandi utili

Dimensioni vere del modello e curva di validazione del modello K3:

```
ssh cluster 'cd /work/$USER/casmi-results/engine1-fp-k3/models && /scratch_local/$USER/casmi/kenv/bin/python - <<EOF
import json, torch
c = torch.load("full-360m.pt", map_location="cpu", weights_only=False)
print("larghezza", c["d"], "blocchi", c["layers"], "teste", c.get("heads"), "passi", c["step"])
print("parametri", sum(v.numel() for v in c["model"].values()) / 1e6, "milioni")
r = json.load(open("full-360m.json"))
print("checkpoint scelto al passo", r.get("selected_step"))
for p in r.get("curve", []):
    print(p["minutes"], p["crit"], p["val"])
EOF'
```

Se `/scratch_local` non è visibile da login01, va lanciato da gpu01.
