# Dieci submission sulla 0.532 pubblica

Base: il notebook pubblico 0.532 ("Twelve-Model Rank 2-25 Fusion"), copiato così com'è ("Copy & Edit").
Ogni variante aggiunge una o più delle nostre celle; nessuna tocca il rango 1 (la G6 qui ha lo swap spento).
Ogni cella in caso di errore lascia submission.csv com'era.

## Le celle e dove vanno
| cella | dove incollarla | input da aggiungere | GPU |
|---|---|---|---|
| `1_g6_start.py` (G6 in background) | subito DOPO "2. Session setup" | casmi26-code, casmi26-wheels, casmi26-zero-e6s35, casmi26-zero-gen | T4 x2 |
| `2_g6_rrf.py` (G6 nel gruppo debole) | subito PRIMA di "21. Final checks" | (come sopra) | |
| `3_s3_fuse.py` (S3 sugli isomeri 2-25) | subito PRIMA di "19. Neural rank-1 swap" | casmi26-code, casmi26-wheels, casmi26-zero-e6s35 | |
| `4_enc_fuse.py` (nostro encoder sui ranghi 2-25) | subito PRIMA di "21. Final checks" (dopo la 2_g6_rrf se c'è) | casmi26-code, casmi26-wheels, casmi26-zero-e6s3x (o e6s35) | |

## Le dieci
| # | celle | parametri da cambiare in testa alla cella |
|---|---|---|
| 1 | 4 | `ENC_W = 0.5` |
| 2 | 4 | `ENC_W = 0.25` |
| 3 | 4 | `ENC_W = 1.0` |
| 4 | 4 | `ENC_W = 0.5`, `ENC_FIX = 2` |
| 5 | 3 | `S3_W = 0.25` |
| 6 | 3 | `S3_W = 0.15` |
| 7 | 3 + 4 | `S3_W = 0.25`, `ENC_W = 0.5` |
| 8 | 1 + 2 | `ZG_NEW = False`, `ZG_SWAP2 = False` |
| 9 | 1 + 2 + 4 | `ZG_NEW = False`, `ZG_SWAP2 = False`, `ENC_W = 0.5` |
| 10 | 1 + 2 + 3 + 4 | `ZG_NEW = False`, `ZG_SWAP2 = False`, `S3_W = 0.25`, `ENC_W = 0.5` |

Nel commit (Save Version) le celle 3 e 4 sono a secco: scrivono `s3_dryrun.csv` / `enc_dryrun.csv` e la riga
`[s3] ...` / `[enc] ...` con quante liste cambierebbero. Controllare che quella riga ci sia e che dica `status: done`.
