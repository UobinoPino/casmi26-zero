#!/usr/bin/env bash
# The new pipeline on Kaggle in one go: the wheel, the kernel (kaggle/zero/zero.py), its run on the visible test, the
# checks on its log and, with --submit, the submission.
#
#   bash scripts/ship_zero.sh [--list main|known|library|derived|chain|chain4|pub|chainpub|chain4pub|gen|chain4g|chain5] [--at K --take N] [--sure T [--sure-at K --sure-take N]] [--width W] [--rerank L] [--hold] [--conds N] [--mass W] [--docs W] [--np W] [--ext | --extcat] [--fast] [--gen-hours H] [--after STEPS] [--iso SIMS] [--iso-w W] [--net-w W] [--submit] [--no-wheel] [--resume VERSION] [--run NAME] "MESSAGE"
#
#   --list      which list the kernel writes (main when left out). main is the pipeline. known (the known structures
#               alone, by their ranker) and library (only the candidates with a reference spectrum, by its similarity)
#               are the two lists that say, on the board, how much of the test each lane holds. derived is main with
#               lane 4's derivatives as a third set (a pack made after Phase 1 ran with lane 4): next to main, it says
#               what lane 4 is worth on the board. chain is main through the gate that reads the sets, and chain4 is
#               derived through it (a pack made with ZPACK_GATE, after the gate's lab, cluster/zero_gate.sh): next to
#               main, chain says what that gate is worth on the board. pub is main with the public column after the K
#               ranker (a pack made with ZPACK_PUB=1, after cluster/zero_pub.sh and cluster/zero_pubcol.sh): next to
#               main, it says what that column is worth on the board. chainpub and chain4pub are chain and chain4 with
#               that column (a pack made with ZPACK_GATE and ZPACK_PUB=1): next to chain and chain4, they say what the
#               column is worth on top of the gate. Two lists have lane 5, the generator that writes structures
#               from the encoder's bits (casmi26.zero.lane5; its weights are the dataset casmi26-zero-gen, which
#               cluster/zero_gen_pack.sh uploads; their kernels run with a GPU): gen is the writings alone, and
#               says on the board what the lane holds; chain4g is chain4 with each molecule's first N writings
#               from place K on (--at K --take N: the rule gen worth measures on the bench; 3 and 3 when left
#               out). --sure T reads how sure the generator is: a molecule whose first writing has probability T
#               or more takes --sure-take writings from place --sure-at on instead (1 and 1 when left out), and
#               --take may then be 0, which leaves the other lists as they are. --width W is the width of the
#               generator's beam (256, the bench's, when left out; what the kernel wrote then lands in a folder
#               of its own, kout-...-wW). --rerank L orders a molecule's writings by what the encoder says of
#               each for this query plus L times the generator's log-probability (casmi26.zero.lane5 measure
#               says on the bench what each L is worth; without it, the generator's own order; folder
#               kout-...-rL). --hold holds the beam to the query's mass as it writes (casmi26.zero.massbeam: a
#               writing ends only as a structure of that mass; kernel casmi26-z-...-h, folder kout-...-h).
#               --conds N writes every molecule N times, from N readings of its query: the whole ensemble's bits and
#               those of N - 1 groups of its encoders (casmi26.zero.lane5 condition_sets), and keeps the structures of
#               all N as one list, which the whole ensemble orders. N is 1 or 3 and more (2 would read the pack twice
#               the same way), and it costs N times the time of lane 5 (kernel ...-cN, folder kout-...-cN).
#               Each list has a kernel of its own, casmi26-z-LIST
#               (casmi26-z-main, casmi26-z-known, ...), clear of the datasets' names: the first push, under the
#               pack's own name casmi26-zero, was answered 409 Conflict.
#   --after STEPS  steps of casmi26.zero.after that order the finished list again by evidence no ranker reads, like
#               --after net,uniq (the file as a network, one structure per molecule) or --after adducts,synth (the
#               adducts a molecule showed and did not show, the training file's synthetic compounds to the end), or
#               --after keep1,lib (the public notebooks' thresholds: the gate's first place back before the evidence
#               moved it; the best library match of 0.80 or more first, of 0.72 or more second, a first place
#               matched at 0.90 or more never moved) and --after swap,d2 (the first place to a candidate of its
#               formula that fp, emb, s and x all prefer; the best derivative second on the lists the library does
#               not know), or --after libx (the 0.531 notebook's own overlay: their cosine on 4 peaks or more
#               against the training file's spectra and the bank of --ext, 0.80 first, 0.72 second, even a structure
#               the list did not hold), or --after libx,fr325 (fr325 last: the public notebook's FR 3-25, their FRNet
#               ordering places 3 to 25 again, places 1 and 2 fixed; the kernel attaches their public dataset, whose
#               id ZERO_FR_DATASET=OWNER/casmi26-fr3to25-clean names), or --after libx,iso (iso after libx: the isomers
#               of the first, from the place 2 on, ordered again by the simulators of --iso). Their letters: k, n, a, u,
#               s, sw, d2, l, st (stack: the second stage of casmi26.zero.stack, whose files the pack holds), xd (xdocs: P's first goes
#               first over a first of K when more documented and documented enough; it needs --docs), pr (promo: the same promotion, learned by
#               casmi26.zero.promo, in place of xdocs; its files promo.txt and promo.json are in the pack, where ZPROMO_UPLOAD=1 bash
#               cluster/zero_promo.sh --submit puts them; it needs --docs and --np, as the bench's lists: --mass 1 --docs 0.2 --np 1), lx, o (iso, followed by its simulators' letters: g glacier, b iceberg, s S3), fr.
#   --iso SIMS  the simulators of the step iso: glacier (the default), iceberg, s, or a combination like glacier+s;
#               the kernel attaches casmi26-zero-glacier and casmi26-zero-iceberg as named, which ZSIMUP=glacier (or
#               iceberg) bash cluster/zero_simup.sh --submit uploads. --iso-w W: their weight (default 5, the bench's).
#               They need nothing the pack does not hold. The kernel has a name of its own, casmi26-z-LIST[-NAME]-XX
#               (the steps' first letters), so that two of them run side by side, and its output a folder of its own
#               (kout-...-aXX). Not with gen or chain4g. The list compared with the cluster's is the one the gate left.
#   --mass W    the weight of the mass evidence (casmi26.zero.evid), like --mass 1: every candidate's chance takes how
#               likely its mass error is on Enveda's instrument, whose centre and spread the kernel reads from the file
#   --docs W    the weight of a candidate's documentation in PubChem inside the sets K and P (casmi26.zero.docs), like
#               --docs 0.3 or --docs K:0.2,P:0.4; the kernel then attaches the dataset casmi26-zero-docs, which
#               cluster/zero_docs.sh uploads. Both are weighed in before the list is cut, so they come before the
#               steps of --after; the kernel's name takes -m, -d or -md before the steps' letters, its output a
#               folder of its own (kout-...-eXX). Not with gen or chain4g. The list compared with the cluster's is
#               the one without them.
#   --np W      the weight of a candidate's NP-likeness inside the sets (casmi26.zero.nplike: how much it looks like a
#               natural product by RDKit's scorer), like --np 0.5 (every set) or --np P:1,K:0.5; weighed in where the
#               documentation is, and the two add up. It needs no dataset. The kernel's name takes p and the weights
#               among those letters (-mdp1, -mdpp1k05), so that two weights run side by side. The kernel tries the
#               scorer at its first lines, in a fast commit too.
#   --ext       the public spectral libraries outside the training file (casmi26.zero.extlib: MassBank, MSnLib,
#               Enveda-180, MultiMS2): their structures join the known ones and a K candidate the training file never
#               measured takes its library columns from their spectra. The kernel attaches the dataset
#               casmi26-zero-extlib, which cluster/zero_extlib.sh uploads; its name takes x among the letters of --mass,
#               --docs and --np (-x, -mdx), its output a folder of its own (kout-...-eX...). The sets change, so the list
#               is not held to the cluster's. Not with gen or chain4g. Nothing of the bench or of Phase 1 reads them.
#   --extcat    --ext with the bank that also holds the structure catalogs (ChEBI, LIPID MAPS, PubChemLite:
#               casmi26.zero.catalogs) among the known structures: the dataset casmi26-zero-extcat, which
#               cluster/zero_catalogs.sh uploads, in place of casmi26-zero-extlib; the kernel's name takes xc.
#   --isdb W    the weight of ISDB-LOTUS inside the set K (casmi26.zero.isdb: a known candidate takes W x its best
#               similarity to the spectrum CFM-ID predicted for it, 0 when LOTUS does not hold it), like --isdb 2 (the
#               bench's best, cluster/zero_isdb.sh). The kernel attaches casmi26-zero-isdb, which
#               ZISDB_UPLOAD=1 bash cluster/zero_isdb.sh --submit uploads; its name takes i and the weight (-mdp1xi2).
#   --net-w W   the weight of the step net of --after (casmi26.zero.after.NET_W, 0.3, when left out), like --net-w 0.6;
#               the kernel's name takes w and the weight after the steps' letters (-nw06)
#   --submit    submit the kernel when its log passes every check; without it the command that submits is printed
#   --fast      the fast commit: outside Kaggle's scoring run the kernel only checks what it attaches and writes as its
#               submission the list the cluster rehearsed with the pack, in minutes; the scoring run makes the list
#               itself. Nothing of that run is checked here (its log cannot be read): for a pack whose kind of list
#               has already run whole on Kaggle with this wheel. Not with gen. With --ext too: the fast commit's
#               list is then the cluster's without the public libraries (only a placeholder: the scoring run makes the
#               real one with them)
#   --gen-hours H  the hours lane 5 has for itself on Kaggle (1.5 when left out), like --gen-hours 3: chain5 with 6
#               conditions takes about 23 s a molecule on a T4, so 3 hours reach about 460 molecules
#   --no-wheel  the wheel on Kaggle is already this working tree's (a second list right after the first)
#   --resume V  version V of the kernel is already running or done: wait for it, check it, submit it
#   --run NAME  the pack of ZENC_RUN=NAME (dataset casmi26-zero-NAME, kernels casmi26-z-LIST-NAME)
# Needs on Kaggle the pack and the PubChem table (casmi26-zero, casmi26-zero-db: cluster/zero_pack.sh uploads them) and
# casmi26-wheels. The account is the one of kaggle/code-dataset/dataset-metadata.json.
#
# A kernel is submitted only if its log shows: the code of the wheel built here (a fingerprint of every module), the
# pack as the cluster wrote it, the PubChem table the bench ranked, the encoder's all copy (in a pack of several
# encoders read as one, cluster/zero_ens.sh: every encoder named with its copy), the list asked for, no molecule that
# broke a step, no step that fell back, no step cut short by the kernel's own limit of time (kaggle/zero/zero.py:
# HOURS; a note says how long the run took and what a hidden file three times as large would take), and the same
# lists the cluster made of the same file with the same pack. The
# log (log.txt) and what the kernel wrote (submission.csv, zinfer.json, zinfer_candidates.parquet) land in
# kout-zero[-NAME][-LIST]/ (not committed). The lines to read are printed at the end (ZINFER).
set -euo pipefail
cd "$(dirname "$0")/.."

LIST=main SUBMIT=0 WHEEL=1 FAST=0 GENH=1.5 RESUME="" RUN="" AT=3 TAKE=3 SURE=0 SURE_AT=1 SURE_TAKE=1 WIDTH=256 RERANK="" AFTER="" MASS="" DOCS="" NP="" NETW="" EXT=0 EXTCAT=0 HOLD=0 CONDS=1 ISDB="" ISO="" ISOW=""
usage='usage: bash scripts/ship_zero.sh [--list main|known|library|derived|chain|chain4|pub|chainpub|chain4pub|gen|chain4g|chain5] [--at K --take N] [--sure T [--sure-at K --sure-take N]] [--width W] [--rerank L] [--hold] [--conds N] [--mass W] [--docs W] [--np W] [--ext | --extcat] [--fast] [--gen-hours H] [--after STEPS] [--iso SIMS] [--iso-w W] [--net-w W] [--submit] [--no-wheel] [--resume VERSION] [--run NAME] "MESSAGE"'
while [[ $# -gt 0 && "$1" == --* ]]; do
  case "$1" in
    --list) LIST="${2:-}"; shift 2 ;;
    --submit) SUBMIT=1; shift ;;
    --fast) FAST=1; shift ;;
    --gen-hours) GENH="${2:-}"; shift 2 ;;
    --no-wheel) WHEEL=0; shift ;;
    --resume) RESUME="${2:-}"; WHEEL=0; shift 2 ;;
    --run) RUN="${2:-}"; shift 2 ;;
    --at) AT="${2:-}"; shift 2 ;;
    --take) TAKE="${2:-}"; shift 2 ;;
    --sure) SURE="${2:-}"; shift 2 ;;
    --sure-at) SURE_AT="${2:-}"; shift 2 ;;
    --sure-take) SURE_TAKE="${2:-}"; shift 2 ;;
    --width) WIDTH="${2:-}"; shift 2 ;;
    --rerank) RERANK="${2:-}"; shift 2 ;;
    --after) AFTER="${2:-}"; shift 2 ;;
    --mass) MASS="${2:-}"; shift 2 ;;
    --docs) DOCS="${2:-}"; shift 2 ;;
    --np) NP="${2:-}"; shift 2 ;;
    --net-w) NETW="${2:-}"; shift 2 ;;
    --ext) EXT=1; shift ;;
    --extcat) EXT=1; EXTCAT=1; shift ;;
    --isdb) ISDB="${2:-}"; shift 2 ;;
    --iso) ISO="${2:-}"; shift 2 ;;
    --iso-w) ISOW="${2:-}"; shift 2 ;;
    --hold) HOLD=1; shift ;;
    --conds) CONDS="${2:-}"; shift 2 ;;
    *) echo "unknown option $1"; echo "$usage"; exit 2 ;;
  esac
done
[[ $# == 1 && -n "$1" ]] || { echo "$usage"; exit 2; }
MSG="$1"
case "$LIST" in main|known|library|derived|chain|chain4|pub|chainpub|chain4pub|gen|chain4g|chain5) ;; *) echo "--list is main, known, library, derived, chain, chain4, pub, chainpub, chain4pub, gen, chain4g or chain5, not '$LIST'"; exit 2 ;; esac
# a list with lane 5: BASE is the list the writings come into (none for gen, the writings alone)
# chain5 is chain4 of a pack whose set D holds the generator's writings (cluster/zero_rank.sh with ZRANK_LANE5): the
# generator writes first, and the rankers and the gate read its writings next to the derivatives
G5=0 INSIDE=0 BASE="$LIST"; case "$LIST" in gen) G5=1 BASE="" ;; chain4g) G5=1 BASE=chain4 ;; chain5) G5=1 INSIDE=1 BASE=chain4 ;; esac
GATED=0; case "$BASE" in main|derived|chain|chain4|pub|chainpub|chain4pub) GATED=1 ;; esac   # the lists that read the PubChem table
[[ "$AT" =~ ^[1-9][0-9]?$ && "$TAKE" =~ ^(0|[1-9][0-9]?)$ && "$SURE_AT" =~ ^[1-9][0-9]?$ && "$SURE_TAKE" =~ ^[1-9][0-9]?$ ]] || {
  echo "--at, --sure-at and --sure-take are whole numbers from 1 on, --take from 0 on"; exit 2; }
[[ "$SURE" =~ ^(0|1|0?\.[0-9]+|0\.0|1\.0)$ ]] || { echo "--sure is a probability, like 0.9"; exit 2; }
SURE=$(awk -v x="$SURE" 'BEGIN { printf "%g", x }')          # as the kernel's log writes it
if [[ "$SURE" == 0 && "$TAKE" == 0 ]]; then echo "--take 0 needs --sure: nothing would come into any list"; exit 2; fi
[[ "$SURE" == 0 ]] && SURE_PY=0.0 || SURE_PY="$SURE"
[[ "$GENH" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] && awk -v x="$GENH" 'BEGIN { exit !(x >= 0.25 && x <= 6) }' || { echo "--gen-hours is lane 5's hours on Kaggle, from 0.25 to 6, like 3"; exit 2; }
GENH=$(awk -v x="$GENH" 'BEGIN { printf "%g", x }')
[[ "$GENH" == 1.5 || "$LIST" == gen || "$LIST" == chain4g || "$LIST" == chain5 ]] || { echo "--gen-hours is for a list with lane 5: gen, chain4g, chain5"; exit 2; }
GENH_PY=$(awk -v x="$GENH" 'BEGIN { printf "%.6f", x }')
[[ "$WIDTH" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "--width is the beam's width, a whole number up to 9999"; exit 2; }
RERANK_PY=-1.0
if [[ -n "$RERANK" ]]; then
  [[ "$RERANK" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] || { echo "--rerank is the generator's weight next to the encoder's match: 0 or more, like 0.2"; exit 2; }
  RERANK=$(awk -v x="$RERANK" 'BEGIN { printf "%g", x }')      # as the kernel's log writes it
  RERANK_PY=$(awk -v x="$RERANK" 'BEGIN { printf "%.6f", x }')
fi
[[ -z "$RESUME" || "$RESUME" =~ ^[0-9]+$ ]] || { echo "--resume takes the kernel's version, a number"; exit 2; }
# the steps after the gate, in the order casmi26.zero.after runs them, and their first letters for the kernel's name
ATAG=""
if [[ -n "$AFTER" ]]; then
  [[ "$LIST" != gen && "$LIST" != chain4g ]] || { echo "--after is for a list casmi26.zero.infer writes whole: not gen, not chain4g"; exit 2; }
  asked=",$AFTER,"; AFTER=""
  for s in ${asked//,/ }; do
    case "$s" in keep1|net|adducts|uniq|synth|swap|d2|lib|stack|xdocs|promo|libx|iso|fr325) ;; *) echo "--after names steps among keep1, net, adducts, uniq, synth, swap, d2, lib, stack, xdocs, promo, libx, iso, fr325 (like net,uniq), not '$s'"; exit 2 ;; esac
  done
  for s in keep1 net adducts uniq synth swap d2 lib stack xdocs promo libx iso fr325; do
    case "$s" in swap) tag=sw ;; d2) tag=d2 ;; libx) tag=lx ;; fr325) tag=fr ;; iso) tag=o ;; stack) tag=st ;; xdocs) tag=xd ;; promo) tag=pr ;; *) tag="${s:0:1}" ;; esac      # (swap and synth share their first letter)
    if [[ "$asked" == *",$s,"* ]]; then
      AFTER="${AFTER:+$AFTER,}$s"; ATAG="$ATAG$tag"
      if [[ "$s" == iso ]]; then                               # the simulators, in their order, and their letters
        want="+${ISO:-glacier}+"; ISO=""
        for x in ${want//+/ }; do case "$x" in glacier|iceberg|s) ;; *) echo "--iso names glacier, iceberg, s or a combination like glacier+s, not '$x'"; exit 2 ;; esac; done
        for x in glacier iceberg s; do
          if [[ "$want" == *"+$x+"* ]]; then ISO="${ISO:+$ISO+}$x"; case "$x" in glacier) ATAG="${ATAG}g" ;; iceberg) ATAG="${ATAG}b" ;; s) ATAG="${ATAG}s" ;; esac; fi
        done
      fi
    fi
  done
  [[ -n "$AFTER" ]] || { echo "--after names steps among keep1, net, adducts, uniq, synth, swap, d2, lib, stack, xdocs, promo, libx, iso, fr325 (like net,uniq)"; exit 2; }
fi
if [[ ",$AFTER," == *,xdocs,* && -z "$DOCS" ]]; then echo "--after xdocs compares the documentation across the sets: it needs --docs (like --docs 0.2)"; exit 2; fi
if [[ ",$AFTER," == *,promo,* ]] && [[ -z "$DOCS" || -z "$NP" ]]; then echo "--after promo is fitted on the bench's lists, which weigh the mass, the documentation and the NP-likeness in: it needs --docs and --np (like --mass 1 --docs 0.2 --np 1)"; exit 2; fi
if [[ ",$AFTER," != *,iso,* ]] && [[ -n "$ISO" || -n "$ISOW" ]]; then echo "--iso and --iso-w are for the step iso: --after does not name it (like --after libx,iso --iso glacier)"; exit 2; fi
ISOW_PY=0.0
if [[ -n "$ISOW" ]]; then
  [[ "$ISOW" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] && awk -v x="$ISOW" 'BEGIN { exit !(x + 0 > 0) }' || { echo "--iso-w is the weight of the step iso, above 0, like 5"; exit 2; }
  ISOW=$(awk -v x="$ISOW" 'BEGIN { printf "%g", x }')        # as the kernel's log writes it
  ISOW_PY=$(awk -v x="$ISOW" 'BEGIN { printf "%.6f", x }')
  ATAG="${ATAG}iw${ISOW//./}"
fi
FRDS=""
if [[ ",$AFTER," == *,fr325,* ]]; then
  FRDS="${ZERO_FR_DATASET:-}"
  [[ "$FRDS" =~ ^[A-Za-z0-9_-]+/casmi26-fr3to25-clean$ ]] || { echo "--after fr325 attaches the public dataset of FR 3-25: set ZERO_FR_DATASET=OWNER/casmi26-fr3to25-clean (its id on Kaggle)"; exit 2; }
fi
NETW_PY=0.0
if [[ -n "$NETW" ]]; then
  [[ "$NETW" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] && awk -v x="$NETW" 'BEGIN { exit !(x + 0 > 0) }' || { echo "--net-w is the weight of the step net, above 0, like 0.6"; exit 2; }
  [[ ",$AFTER," == *,net,* ]] || { echo "--net-w is the weight of the step net: --after does not name it (like --after net --net-w 0.6)"; exit 2; }
  NETW=$(awk -v x="$NETW" 'BEGIN { printf "%g", x }')        # as the kernel's log writes it
  NETW_PY=$(awk -v x="$NETW" 'BEGIN { printf "%.6f", x }')
  ATAG="${ATAG}w${NETW//./}"                                 # (the weight is in the name: two of them run side by side)
fi
# the evidence weighed in before the list is cut: the mass, the documentation; their letters for the kernel's name
ETAG="" MASS_PY=0.0
if [[ -n "$MASS" ]]; then
  [[ "$MASS" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] && awk -v x="$MASS" 'BEGIN { exit !(x + 0 > 0) }' || { echo "--mass is the weight of the mass evidence, above 0, like 1 or 0.5"; exit 2; }
  MASS=$(awk -v x="$MASS" 'BEGIN { printf "%g", x }')        # as the kernel's log writes it
  MASS_PY=$(awk -v x="$MASS" 'BEGIN { printf "%.6f", x }')
  ETAG="m"
fi
if [[ -n "$DOCS" ]]; then
  [[ "$DOCS" =~ ^(([0-9]+|[0-9]*\.[0-9]+)|[KP]:([0-9]+|[0-9]*\.[0-9]+)(,[KP]:([0-9]+|[0-9]*\.[0-9]+))?)$ ]] || { echo "--docs is the weight of the documentation inside K and P: 0.3, or K:0.2,P:0.4"; exit 2; }
  ETAG="${ETAG}d"
fi
if [[ -n "$NP" ]]; then
  [[ "$NP" =~ ^(([0-9]+|[0-9]*\.[0-9]+)|[KPD]:([0-9]+|[0-9]*\.[0-9]+)(,[KPD]:([0-9]+|[0-9]*\.[0-9]+)){0,2})$ ]] || { echo "--np is the weight of the NP-likeness inside the sets: 0.5, or P:1,K:0.5"; exit 2; }
  ETAG="${ETAG}p$(tr -cd 'a-z0-9' <<<"${NP,,}")"          # (the weights are in the name: two of them run side by side)
fi
EXT_PY=False
if (( EXT )); then ETAG="${ETAG}x"; EXT_PY=True; fi
if (( EXTCAT )); then ETAG="${ETAG}c"; fi
ISDB_PY=0.0
if [[ -n "$ISDB" ]]; then
  [[ "$ISDB" =~ ^([0-9]+|[0-9]*\.[0-9]+)$ ]] && awk -v x="$ISDB" 'BEGIN { exit !(x + 0 > 0) }' || { echo "--isdb is the weight of ISDB-LOTUS inside the set K, above 0, like 2"; exit 2; }
  ISDB=$(awk -v x="$ISDB" 'BEGIN { printf "%g", x }')        # as the kernel's log writes it
  ISDB_PY=$(awk -v x="$ISDB" 'BEGIN { printf "%.6f", x }')
  ETAG="${ETAG}i$(tr -cd '0-9' <<<"$ISDB")"
fi
HOLD_PY=False HTAG=""
if (( HOLD )); then
  (( G5 )) || { echo "--hold is for the beam of lane 5: gen, chain4g, chain5"; exit 2; }
  HOLD_PY=True HTAG="h"
fi
[[ "$CONDS" =~ ^[13-9]$ ]] || { echo "--conds is how many conditions lane 5 writes from: 1, or 3 to 9 (2 would read the pack twice the same way)"; exit 2; }
if [[ "$CONDS" != 1 ]]; then
  (( G5 )) || { echo "--conds is for the conditions of lane 5: gen, chain4g, chain5"; exit 2; }
  HTAG="${HTAG}c$CONDS"
fi
if [[ -n "$ETAG" ]]; then
  [[ "$LIST" != gen && "$LIST" != chain4g ]] || { echo "--mass, --docs, --np and --isdb are for a list casmi26.zero.infer writes whole: not gen, not chain4g"; exit 2; }
  case "$BASE" in main|derived|chain|chain4|pub|chainpub|chain4pub) ;; *) echo "--mass, --docs and --np weigh the gate's chances: not for the list $LIST"; exit 2 ;; esac
fi

COMP=enveda-CASMI26-molecule-id-mass-spectra
say() { printf '\n==> %s\n' "$*"; }
# the fast commit: outside the scoring run the kernel writes the list the cluster rehearsed, so there is a list to check only on the cluster
FAST_PY=False
if (( FAST )); then
  [[ -n "$BASE" ]] || { echo "--fast is for a list the cluster rehearsed with the pack: not gen"; exit 2; }
  (( ! EXT )) || echo "note: --fast with --ext: the fast commit writes the cluster's list, made without the public libraries; the scoring run makes the list with them"
  FAST_PY=True
fi

VERSION=$(uv run python -c "import tomllib;print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
DATASET=$(uv run python -c "import json;print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'])")
OWNER="${DATASET%%/*}"
PACK="casmi26-zero${RUN:+-$RUN}"
KERNEL="casmi26-z-$LIST${RUN:+-$RUN}${ETAG:+-$ETAG}${ATAG:+-$ATAG}${HTAG:+-$HTAG}"   # clear of the datasets' names (casmi26-zero...): a kernel pushed as casmi26-zero was answered 409 Conflict
ID="$OWNER/$KERNEL"
OUTDIR="kout-${PACK#casmi26-}"; [[ "$LIST" == main ]] || OUTDIR="$OUTDIR-$LIST"
[[ "$WIDTH" == 256 ]] || OUTDIR="$OUTDIR-w$WIDTH"
[[ -z "$RERANK" ]] || OUTDIR="$OUTDIR-r$RERANK"
[[ -z "$HTAG" ]] || OUTDIR="$OUTDIR-$HTAG"
[[ -z "$ETAG" ]] || OUTDIR="$OUTDIR-e$ETAG"
[[ -z "$ATAG" ]] || OUTDIR="$OUTDIR-a$ATAG"
WHL="kaggle/code-dataset/casmi26-$VERSION-py3-none-any.whl"
[[ -f kaggle/zero/zero.py ]] || { echo "no kaggle/zero/zero.py"; exit 1; }

if (( WHEEL )); then
  say "wheel $VERSION"
  uv run python scripts/build_code_dataset.py
fi
[[ -f "$WHL" ]] || { echo "no $WHL: run without --no-wheel"; exit 1; }
# The fingerprint the kernel prints of the package it installed (kaggle/zero/zero.py computes it the same way).
CODE=$(uv run python - "$WHL" "${RESUME:+resume}" <<'EOF'
import hashlib
import sys
import zipfile
from pathlib import Path

wheel = zipfile.ZipFile(sys.argv[1])
names = sorted(n for n in wheel.namelist() if n.startswith("casmi26/") and n.endswith(".py"))
need = [f"casmi26/zero/{n}.py" for n in ("infer", "lanes", "libev", "table", "rank", "encoder", "encdata", "bench", "fp", "lane4", "derive", "ensemble",
                                         "gen", "lane5", "after", "evid", "docs", "nplike")]
need += [f"casmi26/{n}.py" for n in ("data", "spectra", "databases", "metric", "submission", "paths")]
missing = [n for n in need if n not in names]
if missing:
    sys.exit(f"missing from the wheel: {missing}")
if sys.argv[2] != "resume":  # (a run that is resumed is checked against the wheel it was pushed with)
    stale = [n for n in names if not (Path("src") / n).exists() or (Path("src") / n).read_bytes() != wheel.read(n)]
    if stale:
        sys.exit(f"the wheel in kaggle/code-dataset is not this working tree's ({len(stale)} modules differ, e.g. {stale[:3]}): "
                 "run without --no-wheel")
print(hashlib.md5("\n".join(f"{n} {hashlib.md5(wheel.read(n)).hexdigest()}" for n in names).encode()).hexdigest()[:12])
EOF
)
echo "code $CODE"

if (( WHEEL )); then
  uv run kaggle datasets version -p kaggle/code-dataset -m "casmi26 $VERSION, code $CODE ($(git rev-parse --short HEAD 2>/dev/null || echo "no commit"))"
  sleep "${SETTLE:-30}"
  for i in $(seq 1 60); do
    status=$(uv run kaggle datasets status "$DATASET" 2>&1 || true)
    if [[ "$status" == *ready* ]]; then echo "the wheel is on Kaggle"; break; fi
    if [[ $i == 60 ]]; then echo "the wheel's dataset is not ready after 30 minutes: $status"; exit 1; fi
    sleep 30
  done
fi

if [[ -z "$RESUME" ]]; then
  say "what the kernel attaches"
  need=("$PACK" casmi26-wheels)
  if (( GATED )); then need+=(casmi26-zero-db); fi
  if (( G5 )); then need+=(casmi26-zero-gen); fi
  if [[ -n "$DOCS" ]]; then need+=(casmi26-zero-docs); fi
  if (( EXT )); then if (( EXTCAT )); then need+=(casmi26-zero-extcat); else need+=(casmi26-zero-extlib); fi; fi
  if [[ -n "$ISDB" ]]; then need+=(casmi26-zero-isdb); fi
  for x in ${ISO//+/ }; do [[ "$x" == s ]] || need+=("casmi26-zero-$x"); done
  for d in "${need[@]}"; do
    status=$(uv run kaggle datasets status "$OWNER/$d" 2>&1 || true)
    if [[ "$status" != *ready* ]]; then
      echo "  $d is not ready on Kaggle: $(tail -1 <<<"$status")"
      echo "  the pack and the PubChem table are uploaded by the cluster: bash cluster/zero_pack.sh --submit"
      echo "  the generator's weights (casmi26-zero-gen) too: bash cluster/zero_gen_pack.sh, as a job"
      echo "  the documentation's table (casmi26-zero-docs): bash cluster/zero_docs.sh --submit"
      echo "  the public libraries (casmi26-zero-extlib): bash cluster/zero_extlib.sh --submit"
      echo "  the libraries with the catalogs (casmi26-zero-extcat): bash cluster/zero_catalogs.sh --submit"
      echo "  ISDB-LOTUS (casmi26-zero-isdb): ZISDB_UPLOAD=1 bash cluster/zero_isdb.sh --submit"
      echo "  the stores of the step iso (casmi26-zero-glacier, casmi26-zero-iceberg): ZSIMUP=glacier bash cluster/zero_simup.sh --submit"
      exit 1
    fi
    echo "  $d: ready"
  done

  K=$(mktemp -d)
  trap 'rm -rf "$K"' EXIT
  sed -e "s/^LIST = .*/LIST = \"$LIST\"/" -e "s/^PACK = .*/PACK = \"$PACK\"/" -e "s/^AT = [0-9]*/AT = $AT/" -e "s/^TAKE = [0-9]*/TAKE = $TAKE/" \
    -e "s/^SURE = [0-9.]*/SURE = $SURE_PY/" -e "s/^SURE_AT = [0-9]*/SURE_AT = $SURE_AT/" -e "s/^SURE_TAKE = [0-9]*/SURE_TAKE = $SURE_TAKE/" \
    -e "s/^WIDTH = [0-9]*/WIDTH = $WIDTH/" -e "s/^RERANK = [-0-9.]*/RERANK = $RERANK_PY/" -e "s/^AFTER = \"[a-z0-9,]*\"/AFTER = \"$AFTER\"/" \
    -e "s/^MASS = [0-9.]*/MASS = $MASS_PY/" -e "s/^DOCS = \"[A-Z0-9:.,]*\"/DOCS = \"$DOCS\"/" -e "s/^FAST = [A-Za-z]*/FAST = $FAST_PY/" \
    -e "s/^NP = \"[A-Z0-9:.,]*\"/NP = \"$NP\"/" -e "s/^NET_W = [0-9.]*/NET_W = $NETW_PY/" -e "s/^EXT = [A-Za-z]*/EXT = $EXT_PY/" -e "s/^ISDB = [0-9.]*/ISDB = $ISDB_PY/" \
    -e "s/^ISO = \"[a-z+]*\"/ISO = \"$ISO\"/" -e "s/^ISO_W = [0-9.]*/ISO_W = $ISOW_PY/" \
    -e "s/^HOLD = [A-Za-z]*/HOLD = $HOLD_PY/" -e "s/^CONDS = [0-9]*/CONDS = $CONDS/" \
    -e "s/^GEN_HOURS = [0-9.]*/GEN_HOURS = $GENH_PY/" kaggle/zero/zero.py > "$K/zero.py"
  if [[ $(grep -cE "^(LIST = \"$LIST\"|PACK = \"$PACK\"|AT = $AT( .*)?|TAKE = $TAKE( .*)?|SURE = $SURE_PY( .*)?|SURE_AT = $SURE_AT( .*)?|SURE_TAKE = $SURE_TAKE( .*)?|WIDTH = $WIDTH( .*)?|RERANK = $RERANK_PY( .*)?|AFTER = \"$AFTER\"( .*)?|MASS = $MASS_PY( .*)?|DOCS = \"$DOCS\"( .*)?|FAST = $FAST_PY( .*)?|NP = \"$NP\"( .*)?|NET_W = $NETW_PY( .*)?|EXT = $EXT_PY( .*)?|ISDB = $ISDB_PY( .*)?|ISO = \"${ISO//+/\\+}\"( .*)?|ISO_W = $ISOW_PY( .*)?|HOLD = $HOLD_PY( .*)?|CONDS = $CONDS( .*)?|GEN_HOURS = $GENH_PY( .*)?)$" "$K/zero.py") != 22 ]]; then
    echo "kaggle/zero/zero.py has no LIST, PACK, AT, TAKE, SURE, SURE_AT, SURE_TAKE, WIDTH, RERANK, AFTER, MASS, DOCS, FAST, NP, NET_W, EXT, ISDB, ISO, ISO_W, HOLD, CONDS and GEN_HOURS lines to set"; exit 1
  fi
  IMAGE=""
  if [[ -s kaggle/docker_image.txt ]]; then IMAGE=$(head -1 kaggle/docker_image.txt | tr -d '[:space:]'); fi
  # a list with lane 5 runs with a GPU: Kaggle's T4s (ZERO_GPU names another machine; empty leaves the choice to Kaggle)
  uv run python - "$K" "$OWNER" "$KERNEL" "$PACK" "$BASE" "$COMP" "$IMAGE" "$G5" "${ZERO_GPU-NvidiaTeslaT4}" "${DOCS:+1}" "$(( EXT + EXTCAT ))" "${ISDB:+1}" "$FRDS" "$ISO" <<'EOF'
import json
import sys

folder, owner, kernel, pack, which, comp, image, lane5, machine, docs, ext, isdb, frds, iso = sys.argv[1:15]
compile(open(folder + "/zero.py").read(), "zero.py", "exec")
data = [f"{owner}/casmi26-code", f"{owner}/casmi26-wheels", f"{owner}/{pack}"] + ([f"{owner}/casmi26-zero-db"] if which in ("main", "derived", "chain", "chain4", "pub", "chainpub", "chain4pub") else [])
if lane5 == "1":
    data.append(f"{owner}/casmi26-zero-gen")
if docs == "1":
    data.append(f"{owner}/casmi26-zero-docs")
if ext == "1":
    data.append(f"{owner}/casmi26-zero-extlib")
elif ext == "2":
    data.append(f"{owner}/casmi26-zero-extcat")
if isdb == "1":
    data.append(f"{owner}/casmi26-zero-isdb")
if frds:
    data.append(frds)
data += [f"{owner}/casmi26-zero-{x}" for x in iso.split("+") if x in ("glacier", "iceberg")]
meta = {"id": f"{owner}/{kernel}", "title": kernel, "code_file": "zero.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": lane5 == "1", "enable_tpu": False, "enable_internet": False, "dataset_sources": data,
        "competition_sources": [comp], "kernel_sources": [], "model_sources": []}
if lane5 == "1" and machine:
    meta["machine_shape"] = machine
if image:  # the image our RDKit wheel was built for (kaggle/docker_image.txt, see scripts/ship.sh --image-from)
    meta["docker_image"] = image
json.dump(meta, open(folder + "/kernel-metadata.json", "w"), indent=2)
EOF

  say "push $KERNEL (list $LIST)"
  out=$(uv run kaggle kernels push -p "$K" 2>&1 || true)
  echo "$out"
  VER=$(grep -oE 'version [0-9]+' <<<"$out" | tail -1 | awk '{print $2}' || true)
  if [[ -z "$VER" ]]; then
    echo "the kernel was not pushed (see the message above)"
    echo "  what Kaggle knows of a kernel $KERNEL: $(uv run kaggle kernels status "$ID" 2>&1 | tail -1 | sed "s#$OWNER/##g" | cut -c1-200)"
    if grep -q "409" <<<"$out"; then
      echo "  409 Conflict: the name is taken on the account (a kernel or a dataset called $KERNEL, or a kernel with this title), or this kernel is open in the browser"
    fi
    exit 1
  fi
  sleep "${SETTLE:-30}"
else
  VER="$RESUME"
fi
again="bash scripts/ship_zero.sh --list $LIST$( (( FAST )) && echo " --fast" || true)$( [[ -n "$MASS" ]] && echo " --mass $MASS" || true)$( [[ -n "$DOCS" ]] && echo " --docs $DOCS" || true)$( [[ -n "$NP" ]] && echo " --np $NP" || true)$( (( EXT )) && { (( EXTCAT )) && echo " --extcat" || echo " --ext"; } || true)$( [[ -n "$ISDB" ]] && echo " --isdb $ISDB" || true)$( [[ -n "$AFTER" ]] && echo " --after $AFTER" || true)$( [[ -n "$ISO" ]] && echo " --iso $ISO" || true)$( [[ -n "$ISOW" ]] && echo " --iso-w $ISOW" || true)$( [[ -n "$NETW" ]] && echo " --net-w $NETW" || true)$( [[ "$WIDTH" != 256 ]] && echo " --width $WIDTH" || true)$( [[ -n "$RERANK" ]] && echo " --rerank $RERANK" || true)$( (( HOLD )) && echo " --hold" || true)$( [[ "$CONDS" != 1 ]] && echo " --conds $CONDS" || true)$( [[ "$GENH" != 1.5 ]] && echo " --gen-hours $GENH" || true)$( [[ "$LIST" == chain4g ]] && echo " --at $AT --take $TAKE$( [[ "$SURE" != 0 ]] && echo " --sure $SURE --sure-at $SURE_AT --sure-take $SURE_TAKE" || true)" || true)${RUN:+ --run $RUN} --resume $VER$( (( SUBMIT )) && echo " --submit" || true) \"$MSG\""
manual="uv run kaggle competitions submit $COMP -k $ID -v $VER -f submission.csv -m \"$MSG\""

say "waiting for $KERNEL v$VER (a look every ${POLL:-30} s)"
state=""
for t in $(seq 1 "${WAIT:-360}"); do
  status=$(uv run kaggle kernels status "$ID" 2>&1 || true)
  word=$(grep -oiE 'status "[^"]+"' <<<"$status" | tail -1 | tr '[:upper:]' '[:lower:]' || true)
  case "$word" in
    *complete*) state=complete; break ;;
    *error*|*cancel*) state=failed; break ;;
  esac
  sleep "${POLL:-30}"
done
if [[ -z "$state" ]]; then
  echo "the run has not finished. When it has: $again"
  exit 1
fi

rm -rf "$OUTDIR"
mkdir -p "$OUTDIR"
uv run kaggle kernels output "$ID" -p "$OUTDIR" >/dev/null 2>&1 || echo "  the download of the kernel's output failed"
LOG=$(ls "$OUTDIR"/*.log 2>/dev/null | head -1 || true)
TXT="$OUTDIR/log.txt"
if [[ -z "$LOG" ]]; then
  echo "no log was downloaded: NOT submitted. Again: $again"
  exit 1
fi
uv run python - "$LOG" "$TXT" <<'EOF'
import json
import sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
try:  # Kaggle's log is a list of records; their text is in "data"
    text = "".join(r.get("data", "") for r in json.loads(raw))
except Exception:
    text = raw
open(sys.argv[2], "w", encoding="utf-8").write(text)
EOF

show() {  # the lines to read, then the end of the log when the run stopped
  grep -E "^(casmi26 [0-9]|ZINFER)" "$TXT" | cut -c1-400 || true
}
if [[ "$state" == failed ]]; then
  say "$KERNEL v$VER FAILED on Kaggle"
  show
  echo "  the log ends ($TXT):"
  grep -vE "SyntaxWarning|NbConvertApp|^[[:space:]]*$" "$TXT" | tail -15 | cut -c1-300 | sed 's/^/    /' || true
  if grep -q "is not a supported wheel on this platform" "$TXT"; then
    echo "  -> Kaggle ran it in an image with another Python than our RDKit wheel's: see kaggle/docker_image.txt (scripts/ship.sh --image-from)"
  fi
  echo "NOT submitted"
  exit 1
fi

say "$KERNEL v$VER: checks"
ok=0
expect() { if grep -qF -- "$2" "$TXT"; then echo "  ok    $1"; else echo "  FAIL  $1 (no: $2)"; ok=1; fi; }
refuse() { if grep -qF -- "$2" "$TXT"; then echo "  FAIL  $1 (found: $2)"; ok=1; else echo "  ok    $1"; fi; }
if (( FAST )); then   # the fast commit: what the kernel attaches, and the cluster's list as its submission
  expect "the code of the wheel built here" "ZINFER code $CODE "
  expect "the pack as the cluster wrote it" "files, each of the size the cluster wrote"
  if (( GATED )); then expect "the PubChem table the bench ranked" "structures, the bench's table"; fi
  expect "the list asked for" "ZINFER list $LIST "
  if [[ -n "$MASS" ]]; then expect "the mass evidence was asked" "| mass $MASS"; fi
  if [[ -n "$DOCS" ]]; then
    expect "the documentation was asked" "| docs $DOCS"
    expect "the documentation's table is attached" "ZINFER documentation table: "
  fi
  if [[ -n "$NP" ]]; then
    expect "the NP-likeness was asked" "| np $NP"
    expect "this image's RDKit has the scorer" "ZINFER np scorer: "
  fi
  if [[ -n "$AFTER" ]]; then expect "the steps after the gate were asked" "| after the gate: $AFTER"; fi
  if [[ -n "$FRDS" ]]; then expect "the files of FR 3-25 are attached" "ZINFER FR 3-25 files: "; fi
  if [[ -n "$ISO" ]]; then
    expect "the simulators of the step iso were asked" "| iso $ISO"
    for x in ${ISO//+/ }; do [[ "$x" == s ]] || expect "the store of $x is attached" "ZINFER iso store $x: "; done
  fi
  if [[ -n "$NETW" ]]; then expect "the weight of the step net was asked" "| net weight $NETW"; fi
  if (( EXT )); then
    expect "the public libraries were asked" " | external library"
    expect "the public libraries' table is attached" "ZINFER external library table: "
  fi
  if [[ -n "$ISDB" ]]; then
    expect "ISDB-LOTUS was asked" "| isdb $ISDB"
    expect "the bank of ISDB-LOTUS is attached" "ZINFER ISDB bank: "
  fi
  if (( G5 )); then
    expect "the generator as the cluster wrote it" "gen.pt of the size the cluster wrote"
    refuse "the kernel had a GPU" "GPU: NONE"
  fi
  expect "the fast commit wrote the cluster's list" "ZINFER FAST: outside Kaggle's scoring run"
  refuse "the fast commit was possible" "ZINFER FAST not possible"
  expect "submission written" "ZINFER SUBMISSION written"
  expect "the run reached its end" "ZINFER DONE list $LIST"
  refuse "no error" "Traceback"
  echo "  note  a fast commit: the list is made in Kaggle's scoring run, whose log cannot be read; nothing of it was checked here"
else
expect "the code of the wheel built here" "ZINFER code $CODE "
expect "the pack as the cluster wrote it" "files, each of the size the cluster wrote"
if (( GATED )); then expect "the PubChem table the bench ranked" "structures, the bench's table"; fi
if [[ "$BASE" == derived || "$BASE" == chain4 || "$BASE" == chain4pub ]]; then expect "the derivatives are in the list" ", D by its "; fi
if [[ "$BASE" == chain* ]]; then expect "the list follows the gate's chain" "the list $BASE follows it at strength "; fi
if [[ "$BASE" == pub ]]; then expect "the list follows the public column" "the list pub follows it: its first structure is another than main's for "; fi
if [[ "$BASE" == chain*pub ]]; then expect "the list follows the public column" "the list $BASE follows it: with the constants, its first structure is another than "; fi
if [[ -z "$BASE" ]]; then
  :   # the writings alone: the encoders are read by lane 5, which says nothing of their copies
elif grep -qF "ZINFER encoders: " "$TXT"; then   # a pack of several encoders read as one (cluster/zero_ens.sh): each is named with its copy
  expect "the pack's encoders, read as one" " encoders read as one ("
  folds="$(grep -m1 -F "ZINFER encoders: " "$TXT" | grep -oE "[A-Za-z0-9_]+ fold" | sed 's/ fold$//' | tr '\n' ' ' || true)"
  [[ -z "$folds" ]] || echo "  note  fold copies in the pack, of ${folds% }: no all copy of them was trained (cluster/zero_all.sh trains it)"
else
  expect "the encoder's all copy" "encoder all copy"
fi
expect "the list asked for" "ZINFER list $LIST "
if [[ -n "$MASS" ]]; then
  expect "the mass evidence was asked" "| mass $MASS"
  expect "the mass evidence was weighed in" "ZINFER mass: weight $MASS, the error centred at "
fi
if [[ -n "$DOCS" ]]; then
  expect "the documentation was asked" "| docs $DOCS"
  expect "the documentation's table is attached" "ZINFER documentation table: "
  expect "the documentation was weighed in" "ZINFER docs: "
fi
if [[ -n "$NP" ]]; then
  expect "the NP-likeness was asked" "| np $NP"
  expect "this image's RDKit has the scorer" "ZINFER np scorer: "
  expect "the NP-likeness was weighed in" "ZINFER np: "
fi
if [[ -n "$NETW" ]]; then
  expect "the weight of the step net was asked" "| net weight $NETW"
  expect "the step net ran at that weight" "; weight $NETW: "
fi
if (( EXT )); then
  expect "the public libraries were asked" "| external library"
  expect "the public libraries are attached" "ZINFER external library table: "
  expect "the public libraries gave the K candidates their spectra" "ZINFER external library: "
fi
if [[ -n "$ISDB" ]]; then
  expect "ISDB-LOTUS was asked" "| isdb $ISDB"
  expect "the bank of ISDB-LOTUS is attached" "ZINFER ISDB bank: "
  expect "ISDB-LOTUS was weighed in" "ZINFER isdb: weight $ISDB inside K"
fi
if [[ -n "$ISO" ]]; then
  expect "the simulators of the step iso were asked" "| iso $ISO"
  for x in ${ISO//+/ }; do [[ "$x" == s ]] || expect "the similarity of $x was computed" "ZINFER iso $x: "; done
fi
if [[ -n "$AFTER" ]]; then
  expect "the steps after the gate were asked" "| after the gate: $AFTER"
  for s in ${AFTER//,/ }; do expect "the step $s ran" "ZINFER after $s: "; done
  expect "the steps after the gate reached their end" "ZINFER after (${AFTER//,/, }): "
fi
expect "submission written" "ZINFER SUBMISSION written"
expect "no molecule broke a step, no step fell back" "ZINFER molecules that broke a step: 0 | steps that fell back: 0"
if [[ -n "$BASE" ]]; then
  if (( EXT )); then
    expect "the lists set beside the cluster's (made without the public libraries)" "ZINFER rehearsal with the external library: "
  else
    expect "the lists compared with the cluster's" "ZINFER rehearsal: the same first structure as on the cluster for"
    refuse "the lists are the cluster's" "DIFFERENT"
  fi
fi
if (( G5 )); then
  expect "the generator as the cluster wrote it" "gen.pt of the size the cluster wrote"
  refuse "the kernel had a GPU" "GPU: NONE"
  expect "lane 5 wrote" "ZINFER lane 5: "
  expect "the beam was $WIDTH wide, on the GPU" "| beam $WIDTH on cuda"
  if [[ "$CONDS" != 1 ]]; then expect "the molecules were written from $CONDS conditions" "ZINFER lane 5 conditions: $CONDS ("; fi
  if (( HOLD )); then expect "the beam was held to the query's mass" "| beam $WIDTH on cuda, held to the query's mass"; fi
  if [[ -n "$RERANK" ]]; then expect "the writings were ordered with the encoder's match" "ZINFER lane 5 order: the encoder's match + $RERANK x the generator's log-probability"; fi
  expect "the generator was tuned on the whole panel" "tuned on the whole panel"
  if [[ -z "$BASE" ]]; then
    expect "the list is the writings alone" "ZINFER lane 5 alone: "
  elif (( INSIDE )); then
    expect "the writings went to the rankers" "ZINFER lane 5 for the set D: "
    expect "no molecule broke lane 5" "ZINFER lane 5 molecules that broke: 0"
    expect "the writings are in the set D" "ZINFER lane 5 in the set D: "
    refuse "the pack's ranker of D had the writings it reads" "this run has no writings"
  else
    expect "the writings came into the list $BASE" "ZINFER lane 5 in the list: the first $TAKE writings from place $AT on"
    expect "no molecule broke lane 5" "ZINFER lane 5 molecules that broke: 0"
    if [[ "$SURE" != 0 ]]; then
      expect "the rule read how sure the generator is" "sure at $SURE or more, "
      expect "the sure molecules' writings went where asked" "take the first $SURE_TAKE writings from place $SURE_AT on"
    fi
  fi
fi
expect "the run reached its end" "ZINFER DONE list $LIST"
refuse "no failed step" "FAILED"
refuse "no fallback" "FALLBACK"
refuse "every step had its time" "TIME SHORT"
refuse "no error" "Traceback"
fi
[[ -s "$OUTDIR/submission.csv" ]] || { echo "  FAIL  no submission.csv among the kernel's output"; ok=1; }
uv run python - "$OUTDIR/zinfer.json" <<'EOF' || true   # how long it took, against the time the kernel gives itself
import json
import sys

def span(seconds):
    return f"{seconds / 3600:.2f} h" if seconds >= 3600 else f"{seconds / 60:.0f} min" if seconds >= 120 else f"{seconds:.0f} s"


try:
    info = json.load(open(sys.argv[1]))
    took, limit = float(info["seconds"]), 3600.0 * float((info.get("time") or {}).get("hours") or 0.0)
    if limit:
        late = 3 * took > 0.85 * limit   # (casmi26.zero.infer keeps the last 15% for the steps it cannot cut)
        print(f"  note  the run took {span(took)} for the {info['molecules']:,} molecules of the visible test; the kernel gives itself "
              f"{span(limit)}. The scoring run reads a hidden file: one three times as large would take about {span(3 * took)}"
              + (", and the kernel would then leave lane 4 and the pieces out for part of its molecules" if late else ""))
except Exception:
    pass
EOF

say "$KERNEL v$VER: what it did"
show
if (( ok )); then
  if grep -qF "ZINFER code " "$TXT" && ! grep -qF "ZINFER code $CODE " "$TXT"; then
    echo "  -> the kernel ran another wheel than the one built here (Kaggle had not finished reading the new one): bash scripts/ship_zero.sh --no-wheel ..."
  fi
  echo "checks failed: NOT submitted (log: $TXT)"
  exit 1
fi
if (( SUBMIT )); then
  say "submit $KERNEL v$VER"
  if uv run kaggle competitions submit "$COMP" -k "$ID" -v "$VER" -f submission.csv -m "$MSG"; then
    echo "submitted: $KERNEL v$VER, \"$MSG\""
  else
    echo "Kaggle refused the submission (see above). Later: $manual"
    exit 1
  fi
else
  echo "checks passed, not submitted (no --submit). To submit this run:"
  echo "  $manual"
fi
