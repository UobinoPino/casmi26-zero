# Lezioni dal board

Aggiornato al 29 novembre 2026. Piano collegato: "CASMI 2026: pipeline nuova da zero"

Regola del file: qui entra solo ciò che è stato misurato con una submission. I numeri offline compaiono solo
accanto al punteggio che li ha confermati o smentiti. Ogni lezione dice se vale anche per una pipeline con
un'architettura diversa:

- **vale**: dipende dal test, non da come è fatta la pipeline;
- **in parte**: il principio regge, i numeri no;
- **da rifare**: misura una pipeline o un modello preciso, con la pipeline nuova va misurato di nuovo.

## 0. Come leggere i punteggi

- La metrica è MRR@25. Il board pubblico è il 31% del test, il privato il 69%.
- Non sappiamo quante molecole ha il board pubblico: tra 125 e 400. Una molecola che passa da assente al primo
  posto vale quindi tra 0,0025 e 0,008.
- Le differenze sotto 0,01 non decidono nulla. Una squadra in testa ha stimato a 0,016 l'errore standard della
  differenza tra due submission.
- Chi sta in testa ha tra 268 e 347 submission: una parte del vantaggio è selezione sul pubblico.
- Classifica del 25 novembre (5.997 squadre): primo 0,562, podio 0,551, quinto 0,545, decimo 0,527,
  venticinquesimo 0,518, centesimo 0,510; 605 squadre ferme a 0,509.
- Fonti dei numeri: `calibration/board_ledger.csv`, `calibration/leaderboard.csv`,
  `calibration/leaderboard_dg16.csv`, `README.md`, `docs/K3_STATE.md`, `docs/KP_VS_0492.md`, e i punteggi del
  25-27 novembre letti dal sito.
- "(pubblico)" segna un punteggio dichiarato dagli autori di un notebook o di un registro pubblico, non misurato
  da noi.
- L'elenco ufficiale completo si esporta con:
  `uv run --group dev kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra -v > calibration/submissions_all.csv`

## 1. Dove sta la risposta (le quote)

Misurate con sonde che inviano un solo pezzo della lista.

| Lista | Primo posto giusto | Secondo posto giusto | Dal terzo in giù | Assente |
| --- | --- | --- | --- | --- |
| base 0,487 | 44,8% | 7,8% | vale 0,004 | circa 45% |
| base 0,487, solo stadio 1 (0,465) | 43,3% | 3,9% | | |
| base 0,509 | 46,4% | 7,0% | vale 0,010 (tra 2% e 6% delle molecole) | tra 41% e 45% |

Conseguenze, tutte aritmetiche:

- Per 0,56 servono +0,051. Se ogni risposta al secondo posto salisse al primo il guadagno sarebbe +0,035.
- Quando la risposta è nei primi due, il primo è giusto 87 volte su 100 (0,464 su 0,534).
- Un candidato nuovo messo al primo posto costa 0,5 sul 46,4% di molecole con il primo giusto; messo al secondo
  costa 0,167 sul 7,0%. Conviene il primo posto solo sopra il 32% di probabilità, il secondo tra il 7% e il 32%.

Quote del test per tipo di risposta. Sono deduzioni, non misure:

| Tipo | Quota stimata | Da cosa viene |
| --- | --- | --- |
| Con uno spettro di riferimento | circa 15% | ricerca in libreria da sola: circa 0,146 (pubblico) |
| Struttura nota senza spettro (train, COCONUT) | circa 32-36% | primo e secondo posto della lista, tolta la parte PubChem |
| Solo in PubChem | circa 10-17% | canale PubChem da solo 0,060; i suoi ranghi 26-50 valgono 0,001 |
| In nessun database che cerchiamo | circa 36-40% | per differenza |

Trasferibilità: **vale** (le quote dipendono dal test). Le quote "primo e secondo posto" valgono solo per quella
lista: sulla lista nuova vanno misurate con due sonde.

## 2. Tutte le submission, per famiglia

### 2.1 Basi (notebook pubblici girati sul nostro account)

| Data | Base | Punteggio | Nota |
| --- | --- | --- | --- |
| ottobre | E006 come pubblicato | 0,440 | |
| 22 ott | V16 | 0,464 | |
| 1 nov | notebook pubblico 0,479 | 0,479 | |
| 9 nov | notebook pubblico 0,486 | 0,477 | il suo dataset per il riordino degli isomeri non si scarica più: senza quello vale 0,477 |
| 9 nov | notebook 0,485 con le celle del riordino | nessuno | la corsa di scoring ha superato le 9 ore |
| 9 nov | notebook pubblico 0,487, copia con tempi sicuri | 0,487 | |
| metà nov | notebook pubblico 0,492 | 0,492 | |
| 22 nov | notebook pubblici 0,498 e 0,500 | (pubblico) | usati come base per le sonde; punteggio nostro da completare |
| 24 nov | notebook pubblico 0,509 (tier virtuale da 47,7 milioni) | 0,509 | base attuale; lo scoring dura circa 6 ore e mezza |

### 2.2 Scomposizione delle basi

| Base | Cosa si è inviato | Punteggio |
| --- | --- | --- |
| E006 (0,440) | solo motore 1 | 0,365 |
| | solo motore 2 | 0,363 |
| | solo canale PubChem | 0,059 |
| | lista prima della fusione finale | 0,369 |
| V16 (0,464) | solo motore 1 | 0,366 |
| | solo motore 2 | 0,376 |
| | solo canale PubChem | 0,060 |
| | lista prima della fusione finale | 0,354 |
| | canale PubChem, ranghi 26-50 | 0,001 |
| | motore 2, ranghi 26-40 | 0,000 |
| 0,479 | il 40% di molecole meno sicure cancellato | 0,323 |
| | il 20% meno sicuro cancellato | 0,414 |
| 0,509 | `pcin`: i candidati della lista che stanno anche nei primi 25 del canale PubChem, al loro posto | 0,067 |
| | `ranked`: i 25 del canale PubChem nell'ordine di GLACIER | 0,060 |
| | `best`: il migliore del canale secondo GLACIER, fuori dai primi due della lista | 0,000 |
| | `vtnew`: i candidati del tier che la lista non ha | 0,020 |
| | `vtnew1`: solo il primo di quei candidati | 0,015 |
| | `vtgl` e `vtgl1`: gli stessi nell'ordine di GLACIER, tutti e solo il primo | 0,019 e 0,015 |
| | `vtglf`: ordine di GLACIER fuso con l'impronta | 0,023 |
| | `gll`: libreria COCONUT simulata da GLACIER, cercata per massa, da sola | 0,293 |
| | `libnew`: i candidati di quella libreria che la lista non ha | 0,013 |

Le molecole meno sicure della base 0,479 valevano 0,39 di MRR (il 40% cancellato) contro 0,54 del resto: la
confidenza della pipeline separa poco il giusto dallo sbagliato.

### 2.3 Simulatori (base V16 0,464, 29-31 ottobre)

| Cambio | Punteggio | Differenza |
| --- | --- | --- |
| GLACIER spento | 0,406 | -0,058 |
| ICEBERG spento | 0,452 | -0,012 |
| peso di ICEBERG 2,0 | 0,459 | -0,005 |
| peso di GLACIER 0,5 | 0,437 | -0,027 |
| peso di GLACIER 2,0 | 0,445 | -0,019 |
| riordino dei primi 120 invece di 40 | 0,460 | -0,004 |
| GLACIER anche su [M+Na]+ | 0,442 | -0,022 |
| ICEBERG con fine-tuning su timsTOF (loss di test da 0,384 a 0,214) | 0,455 | -0,009 |
| lo stesso con peso 2,0 | 0,445 | -0,019 |
| GLACIER con fine-tuning su timsTOF (loss di test da 0,457 a 0,228) | 0,431 | -0,033 |
| GLACIER con fine-tuning contrastivo (loss da 0,457 a 0,283) | 0,424 | -0,040 |

### 2.4 Pool e candidati

| Data | Base | Cambio | Punteggio | Differenza |
| --- | --- | --- | --- | --- |
| 27 ott | V16 0,464 | +412 mila strutture nel pool (PubChemLite, ChEBI, LIPID MAPS) | 0,449 | -0,015 |
| 13 ott | E006 0,440 | regola di fusione "PubChem davanti a tutto" | 0,366 | -0,074 |
| 13 ott | E006 0,440 | tre regole di fusione più spinte verso PubChem | 0,438, 0,434, 0,419 | da -0,002 a -0,021 |
| nov | 0,492 | libreria da 67 milioni di strutture simili ai naturali | tra 0,491 e 0,493 | 0 |
| (pubblico) | | tutto PubChem nel pool | | -0,035; a un'altra squadra da 0,335 a 0,205 |
| 27 set | nostra lista 0,311 | candidati solo PubChem ai posti 3 e 6 | 0,315 | +0,004 |
| ott | | il nostro ordine della finestra PubChem, da solo | 0,044 | |
| (pubblico) | 0,409 | i 50 migliori di PubChem come candidati ordinari del motore (stesse feature, stesso ranker, stessi simulatori) | 0,420 | +0,011 |

### 2.5 Cambi del primo posto

| Data | Base | Cambio | Punteggio |
| --- | --- | --- | --- |
| nov | 0,487 | scambio dei primi due quando ICEBERG e GLACIER preferiscono il secondo, soglia 0,8 / 0,6 / 0,4 / 0,25 / 0,1 | 0,487 / 0,483 / 0,480 / 0,432 / 0,393 |
| 9 nov | 0,487 | riordino degli isomeri con il nostro modello generativo, peso 0,5 / 1 / 3 (offline, con decoy a caso: 0,92) | 0,487 / 0,473 / 0,424 |
| nov | da completare | APRIOR con il permesso di cambiare il primo posto | 0,459 |
| nov | 0,495 | librerie esterne al primo posto spente | 0,488 (-0,007) |
| (pubblico) | 0,495 | APRIOR sui ranghi 2-25 | +0,003 |
| 25 nov | 0,509 | cella di riapertura | 0,509 |
| 25 nov | 0,509 | priore di famiglia NPF e margine del tier a 1,25 | 0,509 |

### 2.6 Ranker appresi

| Data | Cosa | Punteggio | Offline |
| --- | --- | --- | --- |
| 27 set | ranker "mix" sulla nostra lista (0,311) | 0,302 | +0,005 out of fold |
| nov | fusione appresa delle liste di V16 (0,464) | 0,379 | +0,026 pesato |
| 18 nov | KP: un solo ranker sui mondi simulati, quattro versioni (con e senza popolarità, con e senza rete del test) | 0,336 / 0,336 / 0,335 / 0,337 | 0,72; sulle gold oltre 0,80 |

### 2.7 La pipeline nostra (settembre-ottobre)

| Data | Cosa | Punteggio |
| --- | --- | --- |
| 27 set | la nostra lista da sola | 0,311 |
| 27 set | il motore pubblico B da solo | 0,341 |
| 27 set | fusione delle due (pesi 0,6 e 0,4) | 0,351 |
| fine set | candidati generati per la classe 3, contro 0,358 | -0,011 |
| inizio ott | v0.16, contro 0,358: solo correzioni / più classe 2 / classe 3 stretta | 0,350 / 0,359 / 0,355 |
| ott | encoder dei fold aggiunti: la fusione; la nostra lista da sola | 0,358; 0,313, 0,315, 0,312 |
| ott | notebook pubblici combinati: consenso A+B+C / più popolarità / più la nostra lista / entrambe | 0,398 / 0,401 / 0,407 / 0,405 |

### 2.8 Generazione

| Data | Cosa | Punteggio | Offline |
| --- | --- | --- | --- |
| 3 nov | generatore stile MS2Mol m1, da solo | 0,020 | 0,236 su molecole di enveda-180 tenute fuori |
| 4 nov | m2 da solo | 0,051 | 0,181 sul proxy dei prodotti naturali |
| 4 nov | m2 senza le strutture del train | 0,032 | |
| 4 nov | m2 più riordino con ICEBERG e GLACIER | 0,076 | |
| 4 nov | lo stesso senza le strutture del train | 0,020 | |
| 5 nov | m4a da solo | 0,031 | 0,1975 sul proxy, più alto di m2 |
| 5 nov | m4a senza le strutture del train | 0,023 | |
| nov | base 0,487: solo i candidati generati che i pool non hanno | m4a 0,003; m6b 0,001 | |
| nov | base 0,492 più FRIGID pubblico | 0,492 | |
| nov | base 0,492: analoghi di libreria modificati, dal terzo posto | +0,001 e -0,001 | |
| 23-24 nov | decoder da impronta e formula come riempitivo | nessuna differenza (punteggio esatto da completare) | 4-6 molecole su 36 con la formula vera |

### 2.9 Il nostro encoder dentro la base 0,509 (25-26 novembre)

| Cosa | Punteggio |
| --- | --- |
| quarta voce del canale PubChem, peso 0,5 | 0,505 |
| voce in più nel punteggio del tier | 0,507 |

### 2.10 In attesa

| Data | Cosa | Punteggio |
| --- | --- | --- |
| 27 nov | lista reale con il cancello GLACIER (corsia PubChem, margini 0,24 e 0,12) | non ancora uscito |

Da completare con l'export ufficiale: le sedici varianti della rete tra le molecole del test sulla base 0,492
(15-17 novembre) e le submission di settembre precedenti al 27.

### 2.11 La pipeline nuova da zero (28-29 novembre)

Tutto riallenato da zero, senza codice né pesi di altri concorrenti. "Banco" è la previsione offline del board sul
ruolo oro (prodotti naturali misurati come il test), fatta prima della submission.

| Data | Lista | Punteggio | Banco |
| --- | --- | --- | --- |
| 28 nov | `main`: strutture note e PubChem, un encoder, senza giudice X né simulatore S | 0,315 | |
| 28 nov | `known`: solo le strutture note, nell'ordine del loro ranker | 0,318 | |
| 28 nov | `library`: solo i candidati con uno spettro di riferimento | 0,148 | |
| 28 nov | `main` con X e S tra le colonne dei ranker, un encoder | 0,363 | 0,351 |
| 28 nov | lo stesso con tre encoder letti come uno (copie dei fold) | 0,375 | 0,354 |
| 29 nov | lo stesso con le copie degli encoder allenate su tutto | 0,370 | 0,354 |
| 29 nov | `derived`: più i derivati delle strutture note, con una quota fissa | 0,369 | 0,369 |
| 29 nov | `chain`: `main` con il cancello che legge gli insiemi | 0,379 | 0,363 |
| 29 nov | `chain4`: `derived` con lo stesso cancello | 0,383 | 0,402 |

## 3. Le lezioni

### L1. Il punteggio di oggi viene quasi tutto dalle molecole note
Fatti: ricerca in libreria da sola circa 0,146 (pubblico); un motore con il pool 0,365; due motori più i simulatori
0,464; tutti gli strati aggiunti dopo lo 0,487 valgono insieme 0,022.
Lezione: i punti che mancano per 0,56 non stanno nel riordinare le molecole note (massimo +0,035), stanno nel
41-45% di risposte assenti.
Trasferibilità: **vale**.

### L2. Il giudice che funziona è il simulatore, con le sue costanti
Fatti: GLACIER spento -0,058, ICEBERG spento -0,012. Ogni variazione perde: peso dimezzato -0,027, raddoppiato
-0,019, primi 120 invece di 40 -0,004, un addotto in più -0,022.
Lezione: confrontare lo spettro misurato con quello simulato dei candidati della stessa formula è il segnale più
forte misurato sul board. Le costanti sono un ottimo stretto di quella pipeline.
Trasferibilità: **in parte**. Il valore di un simulatore come giudice vale; pesi, profondità e addotti vanno rifatti.

### L3. Adattare il simulatore allo strumento con la chimica sbagliata peggiora
Fatti: i tre fine-tuning su timsTOF fanno 0,455, 0,431 e 0,424 contro 0,464, mentre la loss di test si dimezzava.
Lezione: lo strumento del test si impara quasi solo da molecole sintetiche; la loss su quelle non dice nulla sui
prodotti naturali.
Trasferibilità: **in parte**. Vale per ogni modello scelto sulla loss di enveda-180. Un simulatore riallenato da
zero su tutte le librerie è un caso diverso, da misurare.

### L4. Gli spettri simulati portano segnale sul test
Fatti: `gll`, la libreria COCONUT simulata e cercata per massa, da sola fa 0,293; un motore intero fa 0,365.
Lezione: gli spettri simulati dei prodotti naturali somigliano abbastanza a quelli veri del test da reggere quasi
da soli una pipeline. È il motivo per usarli come dati di addestramento.
Trasferibilità: **vale** per quel simulatore. Per un simulatore nostro va rimisurato con la stessa sonda.

### L5. I simulatori pubblici favoriscono le strutture che conoscono
Fatti: il riordino con ICEBERG e GLACIER porta il generatore da 0,051 a 0,076, ma sulle sole strutture fuori dal
train lo porta da 0,032 a 0,020. `ranked` vale 0,060, quanto l'ordine proprio della corsia PubChem, mentre sulle
gold lo stesso riordino portava l'MRR da 0,29 a 0,52. `best` vale 0,000.
Lezione: sulle molecole che i pesi pubblici hanno visto in addestramento (le gold stanno in MassSpecGym, 199 su
202) il giudizio è molto migliore che sulle altre. Ogni misura offline di quei pesi sulle gold è un caso migliore.
Trasferibilità: **vale** per i pesi pubblici. Per modelli riallenati senza le gold la misura offline torna onesta.

### L6. Più candidati senza un giudice migliore tolgono primi posti
Fatti: +412 mila strutture nel pool -0,015; PubChem davanti a tutto -0,074; tutto PubChem nel pool -0,035
(pubblico) e da 0,335 a 0,205 per un'altra squadra; 67 milioni di strutture: nessun effetto dal terzo posto.
Lezione: ogni candidato in più è un concorrente in più per il primo posto. Una fonte nuova entra solo insieme a
un giudizio che la sappia tenere indietro quando serve.
Trasferibilità: **vale**.

### L7. PubChem rende poco, e solo come candidato ordinario
Fatti: canale da solo 0,059-0,060; i suoi ranghi 26-50 valgono 0,001; `pcin` 0,067 dice che la lista incassa già
i primi 25 del canale; i 50 migliori come candidati ordinari valgono +0,011 (pubblico); il nostro cancello di
settembre +0,004.
Lezione: le risposte che stanno solo in PubChem sono circa il 10-17% del test. Quelle che l'impronta trova sono
già ai primi due posti; oltre i primi 25 non c'è quasi nulla da prendere con quell'impronta.
Trasferibilità: **in parte**. La quota vale. Quante ne trova la lista corta dipende dall'encoder e dal giudice nuovi.

### L8. Il primo posto si tocca solo con prove forti
Fatti: lo scambio dei primi due non guadagna a nessuna soglia e arriva a -0,094; il riordino degli isomeri -0,014
e -0,063; APRIOR sul primo posto 0,459; riapertura e NPF pari.
Lezione: quando la risposta è nei primi due il leader è giusto 87 volte su 100. Nessuna nostra evidenza ha
superato quella precisione.
Trasferibilità: **in parte**. Il principio vale per ogni lista con un primo posto forte; le soglie no.

### L9. Un ranker appreso in un mondo simulato non si trasferisce
Fatti: ranker mix 0,302 contro 0,311 con +0,005 offline; fusione appresa 0,379 contro 0,464; KP 0,336 con 0,72
offline, uguale con e senza popolarità.
Lezione: offline ogni risposta era una molecola nota, documentata e sempre presente tra i candidati. Il ranker
impara a riconoscere la molecola nota. Sul test la risposta manca quattro volte su dieci.
Trasferibilità: **vale**. È il rischio principale di ogni pipeline con un combinatore appreso.

### L10. I priori piccoli e fissi aiutano poco, quelli appresi ingannano
Fatti: popolarità nel pool da 0,399 a 0,409 (pubblico, pesi 0,15 e 0,25); APRIOR sui ranghi 2-25 +0,003
(pubblico); librerie esterne al primo posto +0,007; in KP la popolarità valeva +0,15 offline e zero sul board.
Lezione: l'informazione "molecola nota" vale qualche millesimo se entra con un peso fissato a mano e basso.
Trasferibilità: **vale**.

### L11. Sulla classe 3 i guadagni offline arrivano a un terzo e i costi al doppio
Fatti: candidati generati a fine settembre: il costo previsto sulle classi 1 e 2 (-0,013) è arrivato, il guadagno
previsto sulla classe 3 (+0,051) no. Offline il generatore raggiungeva il 68% delle risposte simulate.
Lezione: cancellare una molecola nota dal database lascia i suoi parenti stretti, e il generatore la ricostruisce
da quelli. Una molecola davvero nuova non ha quei parenti. Calibrazione ricavata: guadagni per 0,34, costi per 1,95.
Trasferibilità: **vale**. Nei mondi di validazione vanno nascosti anche i parenti.

### L12. La generazione da zero non trova molecole nuove
Fatti: da sola tra 0,020 e 0,051; senza le strutture del train 0,032 e 0,023; i soli candidati generati che i
pool non hanno 0,003 e 0,001; FRIGID pubblico e il decoder da impronta: nessuna differenza. Un modello migliore
sul proxy offline (m4a) è peggiore sul board.
Lezione: i generatori restituiscono molecole che conoscono o che stanno già nei pool.
Trasferibilità: **in parte**. Vale per modelli allenati sulla chimica del train e usati da soli. La generazione
guidata da un analogo noto non è mai stata misurata con un giudice vero.

### L13. I derivati contengono risposte nuove, ma poche e non incassate
Fatti: `vtnew` 0,020; `vtnew1` 0,015; con GLACIER 0,019 e 0,023; la regola pubblica ne incassa 0,004. `libnew`
0,013. I nostri analoghi modificati, inseriti dal terzo posto, +0,001 e -0,001.
Lezione: il primo candidato nuovo del tier è la risposta per circa l'1,5% delle molecole. Per incassarlo serve un
cancello che lo porti al primo posto solo dove il leader è debole. Anche con un cancello perfetto queste corsie
valgono al massimo 0,02-0,03: per 0,56 servono più risposte generate, non solo un ordine migliore.
Trasferibilità: **da rifare**. Misura quel tier con quell'impronta, non un generatore nostro.

### L14. Un secondo motore diverso aggiunge, copie quasi uguali no
Fatti: la nostra lista 0,311 più il motore B 0,341 dà 0,351; la nostra lista come terzo motore +0,009 e +0,004;
il consenso di liste quasi identiche e la popolarità sul secondo motore non aggiungono nulla.
Lezione: la fusione rende quando le liste sbagliano in modo diverso.
Trasferibilità: **vale**. Nella pipeline nuova la diversità viene da semi e varianti dei modelli.

### L15. Il nostro encoder come voce in più non sposta nulla
Fatti: 0,505 e 0,507 contro 0,509; a ottobre gli encoder dei fold lasciano la fusione a 0,358; nel registro
pubblico delle 71 prove tutti i riaddestramenti dei FPNet perdono tra 0,007 e 0,024.
Lezione: un modello nuovo messo accanto a ranker allenati sulle uscite dei modelli vecchi non può rendere.
Trasferibilità: **da rifare**. In una pipeline dove il combinatore si allena sulle uscite del nostro encoder questa
lezione non dice nulla.

### L16. I costi previsti offline arrivano, i guadagni quasi mai
Fatti, offline contro board: generatore m1 0,236 contro 0,020; riordino degli isomeri 0,92 contro una perdita;
KP 0,72 contro 0,336; ranker mix +0,005 contro -0,009; classe 3 +0,051 contro zero; GLACIER sulla corsia PubChem
+0,22 di MRR contro zero. Sono arrivati invece: il costo del pool allargato e il costo sulle classi 1 e 2 dei
candidati generati.
Lezione: tutti i banchi erano costruiti su molecole note. Un banco va creduto solo dopo che ha messo nell'ordine
giusto alcune submission vere.
Trasferibilità: **vale**.

### L17. Lezioni operative
- Una corsa di scoring oltre le 9 ore non dà punteggio.
- Un notebook pubblico può dipendere da un dataset che sparisce: 0,486 dichiarato, 0,477 rifatto.
- Una ruota di RDKit per la versione sbagliata di Python azzera in silenzio i simulatori (pubblico).
- Un push rifiutato per il limite delle sessioni GPU crea comunque una versione del notebook.
- La base 0,509 impiega circa 6 ore e mezza a dare un punteggio: con una pipeline più corta il punteggio torna
  in giornata.
Trasferibilità: **vale**.

### L18. Il banco della pipeline nuova prevede i livelli e il cancello, non i derivati
Fatti: `main` previsto 0,354 e uscito tra 0,370 e 0,375. Il cancello che legge gli insiemi era previsto a +0,009 ed è
uscito a +0,009. I derivati erano previsti a +0,015 con la quota fissa e a +0,048 dentro il cancello, e sono usciti
a -0,001 e a +0,013. Le copie degli encoder allenate su tutto fanno 0,370, quelle dei fold 0,375.
Lezione: i livelli del banco sull'oro valgono entro 0,02, e i guadagni sulle strutture note e su PubChem arrivano
interi. I guadagni dai derivati arrivano a un quarto, come diceva la taratura di settembre (L11). Due liste a 0,005
di distanza sono la stessa lista.
Trasferibilità: **vale** per questo banco; lo sconto sui derivati vale in generale.

### L19. Il simulatore allenato da noi è la leva della pipeline nuova
Fatti: da 0,315 a 0,363 aggiungendo il giudice X e il simulatore S alle colonne dei ranker. Sul banco, togliere S
costa tra 0,021 e 0,028 e togliere X non costa nulla.
Lezione: conferma L2 con modelli nostri. Il confronto tra lo spettro misurato e quello simulato del candidato è il
segnale che paga; un giudice che guarda la coppia spettro-struttura senza simulare non aggiunge.
Trasferibilità: **vale**.

## 4. Cosa non si trasferisce a un'architettura nuova

- Le costanti della pipeline pubblica: pesi dei simulatori, soglie, slot, margini.
- "Il nostro encoder non aggiunge nulla" (L15): valeva come voce in più dentro ranker altrui.
- "GLACIER non riordina la corsia PubChem" (L5, L7): vale per quei pesi e per quella lista corta di 25.
- "I derivati valgono 0,020" (L13): vale per quel tier e quell'ordine.
- "Il generatore non serve" (L12): vale per quei modelli usati da soli.
- Le quote "primo e secondo posto" (sezione 1): sono della lista 0,509.

## 5. Cosa il board non ha mai misurato

- La quota vera delle molecole in nessun database. Il 36-40% è una deduzione.
- Che cosa contiene il tier dei derivati oltre i primi 25 per impronta.
- Un giudice allenato da noi dentro una pipeline costruita attorno a lui.
- Un encoder allenato anche su spettri simulati.
- La formula come filtro della finestra.
- Che cosa fanno le squadre sopra 0,53.
