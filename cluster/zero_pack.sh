#!/usr/bin/env bash
# The pack for Kaggle: what src/casmi26/zero/infer.py needs next to the wheel, put together from the results of the
# bench, rehearsed on the visible test with this cluster's own PubChem table, then uploaded as private Kaggle datasets.
#   needs  the encoder (zero_enc.sh: enc_all.pt), the bench (zero_bench.sh: bench.json), Phase 1 (zero_rank.sh: the two
#          rankers and rank.json), the split, COCONUT and the PubChem table (zero_db.sh), the competition's test.parquet
#          and, when the rankers read the judge, its all copy (zero_judge.sh: judge_all.pt); when they read the
#          simulator, its all copy (zero_sim.sh: sim_all.pt). A Phase 1 that is the choice of a comparison
#          (cluster/zero_pick.sh) names its simulators and its judge in table.json: the pack then takes their all
#          copies (zero/sim-NAME, zero/judge-NAME; base is today's), a simulator after the first as sim_all_2.pt, ...
#          A judge trained next to a simulator (ZJUDGE_SHARES, the judge X2) takes that simulator's all copy with it,
#          as judge_sim_all.pt.
#   gives  $CASMI_RESULTS/zero/pack: enc_all.pt, rank_K.txt, rank_P.txt, rank.json, table.json, bench.json,
#          molecules.parquet, coconut.parquet, the training spectra as the library reads them (meta.json, rows.parquet,
#          mols.parquet, known.parquet, bank_mass.npy, spec_off.npy, spec_mz.npy, spec_it.npy), pack.json and the
#          three lists of the rehearsal (rehearsal_main.csv, rehearsal_known.csv, rehearsal_library.csv), which the
#          kernel compares with its own on the same file; when Phase 1 ran with lane 4 (rank.json holds the set D),
#          also rank_D.txt and a fourth list, rehearsal_derived.csv: the main list with the derivatives;
#          with ZPACK_GATE, also gate.json and the files of one chain of the gate's lab (see below), and the lists
#          that follow it: rehearsal_chain.csv and, with lane 4, rehearsal_chain4.csv;
#          $CASMI_RESULTS/zero/pack-check: the three lists of the rehearsal on the visible test (main, known, library)
#          on Kaggle  <account>/casmi26-zero (the pack) and <account>/casmi26-zero-db (pubchem_smiles.parquet: uploaded
#          when Kaggle does not have it yet, or again with ZPACK_DB=1)
# A rehearsal that fails stops the job before anything is uploaded. From the login node (every option after --submit
# goes to submit.sh; the job is queued on the node whose scratch holds the spectra and the PubChem table):
#   bash cluster/zero_pack.sh --submit [--after JOBID]
# ZPACK_UPLOAD=0 stops after the rehearsal. ZENC_RUN=name packs zero/enc-name, bench-name and rank-name into pack-name
# (dataset casmi26-zero-name).
# ZPACK_GATE=BY:STRENGTH (columns:0.5, rankers:1, ...) puts in the pack the chain BY of the gate's lab
# (cluster/zero_gate.sh, which must have run on this Phase 1: zero/gate, or gate-name) and the strength the lists chain
# and chain4 follow it with. The lists main and derived of such a pack are the ones they would be without it; every
# list that goes through the gate says what the chain reads of the file (ZINFER gate). Without ZPACK_GATE the pack holds
# no chain, as before.
# ZPACK_PUB=1 puts in the pack the public column (cluster/zero_pubcol.sh, which must have run on this Phase 1: zero/pubcol,
# or pubcol-name) and the store of predicted spectra it was measured with (cluster/zero_pub.sh: zero/pub, or
# ZPUBCOL_STORE), and rehearses the list pub: the main list with that column after the K ranker. The other lists of
# such a pack are the ones they would be without it; the ones that go through the gate say what the column would move
# (ZINFER public column). Without ZPACK_PUB the pack holds no column, as before. With ZPACK_GATE as well, the pack also
# gives chainpub and chain4pub: chain and chain4 with the column. ZPUBCOL_FIT=silver|gold|bronze|every says on which
# role's sets the column's three numbers were fitted (silver's when left out: the molecules the simulator has not seen;
# cluster/zero_pubcol.sh measures every role's).
# ZPACK_WRITINGS=FILE: the generator's writings for the visible test (zgen_writings.parquet of python -m
# casmi26.zero.lane5 --only, written on a GPU with the generator the kernel will read): the lists with lane 4 are then
# rehearsed with them in the set D, as the kernel's list chain5 makes them. A Phase 1 whose ranker of D reads the
# generator's columns (cluster/zero_rank.sh with ZRANK_LANE5) is not packed without them.
# ZPACK_LISTS="chain4 chain4pub" rehearses, of the lists beyond main, known and library, only the ones named (each takes
# ten minutes or more here): the pack then gives those alone, and scripts/ship_zero.sh can ship no other list from it.
# The log ends with the lines to read: ZINFER of the rehearsal (ZINFER time: what each
# step took here), then ZPACK (ZPACK time: about what each list will take on Kaggle's 4 cores, where the kernel holds
# itself to 8 hours).
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
source "$here/env.sh"
DBW="/work/$USER/casmi-data/zero-db"; DBS="/scratch_local/$USER/zero-db"

if [ "${1:-}" = "--submit" ]; then
  shift
  opts=(); keep=(); node=""
  for name in zrank zbench; do   # the node of Phase 1 holds the spectra, the node of the bench the PubChem table: the same one
    line="$(grep -h "zero_${name#z} on " "$CASMI_RESULTS"/logs/"$name".*.log 2>/dev/null | tail -1)"
    [ -n "$line" ] && { node="$(sed -E "s/.*zero_${name#z} on ([^ :]+):.*/\1/" <<<"$line")"; break; }
  done
  if [ -z "$node" ]; then
    line="$(grep -h "zero_db on .*: databases in " "$CASMI_RESULTS"/logs/zdb.*.log 2>/dev/null | tail -1)"
    case "$line" in ""|*"databases in /work/"*) ;; *) node="$(sed -E 's/.*zero_db on ([^ :]+): databases in.*/\1/' <<<"$line")" ;; esac
  fi
  node="${node%%.*}"
  [ -n "$node" ] && { opts+=(--host "$node"); echo "the spectra and the PubChem table are on $node: the pack is queued there"; }
  for v in ZENC_RUN ZPACK_UPLOAD ZPACK_DB ZPACK_GATE ZPACK_PUB ZPUBCOL_STORE ZPUBCOL_FIT ZPACK_LISTS ZPACK_WRITINGS; do [ -n "${!v:-}" ] && keep+=("$v=${!v}"); done
  rj="$CASMI_RESULTS/zero/rank${ZENC_RUN:+-$ZENC_RUN}/rank.json"   # a pack that would be refused for its writings stops here, not in the queue
  if [ -n "${ZPACK_WRITINGS:-}" ]; then
    [ -s "$ZPACK_WRITINGS" ] || { echo "ZPACK FAILED: ZPACK_WRITINGS=$ZPACK_WRITINGS is not there (python -m casmi26.zero.lane5 --test ... --only writes it)"; exit 2; }
  elif [ -s "$rj" ] && grep -q '"g_score"' "$rj"; then
    echo "ZPACK FAILED: the rankers of $(dirname "$rj") read what the generator says of a writing (ZRANK_LANE5), and the pack was given no writings for the test: ZPACK_WRITINGS=.../zgen_writings.parquet"; exit 2
  fi
  exec bash "$here/submit.sh" --name zpack --cpus 28 --mem 48 --hours 3 --no-stage ${opts[@]+"${opts[@]}"} "$@" -- \
    env ${keep[@]+"${keep[@]}"} bash cluster/zero_pack.sh
fi

source "$here/zero_env.sh"
cd "$CASMI_REPO"
run="${ZENC_RUN:-}"
F="$CASMI_RESULTS/zero/folds"; E="$CASMI_RESULTS/zero/enc${run:+-$run}"; B="$CASMI_RESULTS/zero/bench${run:+-$run}"
J="$CASMI_RESULTS/zero/judge"; S="$CASMI_RESULTS/zero/sim"
R="$CASMI_RESULTS/zero/rank${run:+-$run}"; K="$CASMI_RESULTS/zero/pack${run:+-$run}"; T="$CASMI_RESULTS/zero/pack-check${run:+-$run}"
G="$CASMI_RESULTS/zero/gate${run:+-$run}"; gate="${ZPACK_GATE:-}"
O="$CASMI_RESULTS/zero/pubcol${run:+-$run}"; SP="${ZPUBCOL_STORE:-$CASMI_RESULTS/zero/pub}"; pubc="${ZPACK_PUB:-0}"
fit="${ZPUBCOL_FIT:-}"; only="${ZPACK_LISTS:-}"
C="${ZRANK_CACHE:-/scratch_local/$USER/zero-lib/cache}"
P="${CASMI_CPUS:-16}"
comp="$CASMI_MASTER/competition"
slug="casmi26-zero${run:+-$run}"
mkdir -p "$K" "$T" "$C"
echo "[$(date -Is)] zero_pack on $(hostname): $P cores, pack $K, spectra $C"
[ -s "$comp/test.parquet" ] || { echo "ZPACK FAILED: no test.parquet in $comp"; exit 2; }
[ -s "$F/molecules.parquet" ] || { echo "ZPACK FAILED: no split in $F"; exit 2; }
[ -s "$E/enc_all.pt" ] || { echo "ZPACK FAILED: no enc_all.pt in $E: the encoder's all copy did not finish (grep -h ZENC $CASMI_RESULTS/logs/zenc.*.log)"; exit 2; }
[ -s "$B/bench.json" ] || { echo "ZPACK FAILED: no bench.json in $B: the bench did not finish"; exit 2; }
[ -s "$R/rank.json" ] && [ -s "$R/rank_K.txt" ] || { echo "ZPACK FAILED: no rankers in $R: Phase 1 did not finish (grep -hE 'ZRANK|FAILED' $CASMI_RESULTS/logs/zrank.*.log)"; exit 2; }
wrote="${ZPACK_WRITINGS:-}"
if [ -n "$wrote" ]; then
  [ -s "$wrote" ] || { echo "ZPACK FAILED: ZPACK_WRITINGS=$wrote is not there (python -m casmi26.zero.lane5 --test ... --only writes it)"; exit 2; }
elif grep -q '"g_score"' "$R/rank.json"; then
  echo "ZPACK FAILED: the rankers of $R read what the generator says of a writing (ZRANK_LANE5), and the pack was given no writings for the test: ZPACK_WRITINGS=.../zgen_writings.parquet"; exit 2
fi
if [ -n "$gate" ]; then   # asked for before an hour of work: the form, and the lab's results
  [[ "$gate" =~ ^(columns|rankers):(1|1\.0+|0?\.[0-9]+)$ ]] && awk -v s="${gate#*:}" 'BEGIN { exit !(s + 0 > 0) }' \
    || { echo "ZPACK FAILED: ZPACK_GATE is BY:STRENGTH, BY columns or rankers, STRENGTH above 0 and at most 1 (columns:0.5), not '$gate'"; exit 2; }
  [ -s "$G/gate.json" ] || { echo "ZPACK FAILED: ZPACK_GATE=$gate and no gate.json in $G: the gate's lab did not run (bash cluster/zero_gate.sh --submit; grep -hE 'ZGATE|FAILED' $CASMI_RESULTS/logs/zgate.*.log)"; exit 2; }
fi
if [ "$pubc" = 1 ]; then   # asked for before an hour of work: the column's measure and its store
  [ -s "$O/pub_col.json" ] || { echo "ZPACK FAILED: ZPACK_PUB=1 and no pub_col.json in $O: the column was not measured on this Phase 1 (${run:+ZENC_RUN=$run }bash cluster/zero_pubcol.sh --submit; grep -hE '^ZPUBCOL|FAILED' $CASMI_RESULTS/logs/zpubcol.*.log)"; exit 2; }
  [ -s "$SP/pub.json" ] && [ -s "$SP/pub_mz.npy" ] || { echo "ZPACK FAILED: ZPACK_PUB=1 and no store of predicted spectra in $SP (bash cluster/zero_pub.sh --submit)"; exit 2; }
  case "$fit" in ""|silver|gold|bronze|every) ;; *) echo "ZPACK FAILED: ZPUBCOL_FIT is silver, gold, bronze or every, not '$fit'"; exit 2 ;; esac
  if [ -n "$fit" ]; then
    grep -q "\"fits\"" "$O/pub_col.json" || { echo "ZPACK FAILED: ZPUBCOL_FIT=$fit and the column of $O was measured before every role's numbers were fitted: ${run:+ZENC_RUN=$run }bash cluster/zero_pubcol.sh --submit again (about a quarter of an hour), then the pack"; exit 2; }
  fi
elif [ -n "$fit" ]; then
  echo "ZPACK FAILED: ZPUBCOL_FIT=$fit says which numbers the public column takes, and the pack was not asked for the column (ZPACK_PUB=1)"; exit 2
fi
for l in $only; do
  case "$l" in derived|chain|chain4|pub|chainpub|chain4pub) ;; *) echo "ZPACK FAILED: ZPACK_LISTS names the lists to rehearse beyond main, known and library (derived, chain, chain4, pub, chainpub, chain4pub), not '$l'"; exit 2 ;; esac
done
co=""; for f in "$DBW/coconut.parquet" "$DBS/coconut.parquet" "/scratch_local/$USER/zero-enc/coconut.parquet" "$HOME/casmi-db/coconut.parquet"; do [ -s "$f" ] && { co="$f"; break; }; done
pc=""; for f in "$DBW/pubchem_smiles.parquet" "$DBS/pubchem_smiles.parquet"; do [ -s "$f" ] && { pc="$f"; break; }; done
[ -n "$co" ] || { echo "ZPACK FAILED: no COCONUT table visible from $(hostname): the bench had one, the pack must hold the same"; exit 2; }
[ -n "$pc" ] || { echo "ZPACK FAILED: no PubChem table visible from $(hostname) ($DBW, $DBS): queue the job on the node of zero_db.sh (bash cluster/zero_pack.sh --submit)"; exit 2; }
zero_env || { echo "ZPACK FAILED: the environment could not be built on $(hostname)"; exit 1; }
# the simulators and the judge this Phase 1's table was made with: a comparison's choice names them, a Phase 1 of its own does not
made="$("$ZPY" - "$R/table.json" <<'PY'
import json
import sys

try:
    t = json.load(open(sys.argv[1]))
except Exception:  # noqa: BLE001  (a Phase 1 of before wrote none)
    t = {}
print(" ".join((t.get("sim") or {}).get("simulators") or ["base"]))
print((t.get("judge") or {}).get("name") or "base")
PY
)" || { echo "ZPACK FAILED: what the table of $R was made with could not be read"; exit 1; }
simnames=($(sed -n 1p <<<"$made")); judgename="$(sed -n 2p <<<"$made")"
[ "$judgename" = base ] || J="$CASMI_RESULTS/zero/judge-$judgename"
simdirs=()
for n in "${simnames[@]}"; do
  d="$CASMI_RESULTS/zero/sim-$n"; [ "$n" = base ] && d="$S"
  simdirs+=("$d")
  [ "$n" = base ] || [ -s "$d/sim_all.pt" ] || { echo "ZPACK FAILED: the table of $R was made with the simulator $n, and there is no sim_all.pt in $d (its all copy: cluster/zero_duo.sh trains it after the fold copy)"; exit 2; }
done
[ "$judgename" = base ] || [ -s "$J/judge_all.pt" ] || { echo "ZPACK FAILED: the table of $R was made with the judge $judgename, and there is no judge_all.pt in $J (ZJUDGE_RUN=$judgename bash cluster/zero_judge.sh --submit trains it after the fold copy)"; exit 2; }
[ "${simnames[*]}" = base ] && [ "$judgename" = base ] || echo "the table of $R names what it was made with: the simulators ${simnames[*]}, the judge $judgename"
if [ -n "$only" ]; then   # asked for before the older pack's files are touched: the lists this pack can give
  can="$("$ZPY" - "$R/rank.json" "${gate:+$G/gate.json}" "$pubc" <<'PY'
import json
import sys

rank = json.load(open(sys.argv[1]))
lab = json.load(open(sys.argv[2])) if sys.argv[2] else None
can = ["derived"] if "D" in rank["kaggle"] else []
if lab is not None:
    can += ["chain"] + (["chain4"] if can and "derived" in lab.get("lists", {}) else [])
if sys.argv[3] == "1":
    can += ["pub"] + [f"{name}pub" for name in ("chain", "chain4") if name in can]
print(" ".join(can))
PY
)" || { echo "ZPACK FAILED: what this pack can give could not be read from $R/rank.json${gate:+ and $G/gate.json}"; exit 1; }
  for l in $only; do
    [[ " $can " == *" $l "* ]] || { echo "ZPACK FAILED: ZPACK_LISTS asks for the list $l, which this pack cannot give (beyond main, known and library it gives: ${can:-nothing}; chain and chain4 need ZPACK_GATE, pub ZPACK_PUB=1, chainpub and chain4pub both)"; exit 2; }
  done
fi

echo "== 1 the training spectra"   # the cache of zero_rank.sh, kept when it is this split's; built here on another node
"$ZPY" -m casmi26.zero.encdata --data "$comp" --folds "$F" --out "$C" --procs "$P" || { echo "ZPACK FAILED: the spectra cache"; exit 1; }

echo "== 2 the pack"
files=(enc_all.pt rank_K.txt rank_P.txt rank_D.txt rank.json table.json bench.json molecules.parquet coconut.parquet meta.json rows.parquet
       mols.parquet known.parquet bank_mass.npy spec_off.npy spec_mz.npy spec_it.npy pack.json rehearsal_main.csv rehearsal_known.csv
       rehearsal_library.csv rehearsal_derived.csv judge_all.pt sim_all.pt gate.json rehearsal_chain.csv rehearsal_chain4.csv
       pub_col.json pub_keys.parquet pub_off.npy pub_mz.npy pub_it.npy pub.json rehearsal_pub.csv rehearsal_chainpub.csv
       rehearsal_chain4pub.csv sim_all_2.pt sim_all_3.pt sim_all_4.pt sim_all_5.pt sim_all_6.pt judge_sim_all.pt e2_K.txt)
for l in main derived; do for b in columns rankers; do for k in K P D; do files+=("gate_${l}_${b}_${k}.txt"); done; done; done
for f in "${files[@]}"; do rm -f "$K/$f"; done   # an older pack's files, one by one: nothing else in the folder is touched
put() { cp "$1" "$K/$2.tmp" && mv "$K/$2.tmp" "$K/$2" || { echo "ZPACK FAILED: $1 did not fit in $K ($(df -h "$K" | tail -1 | awk '{print $4}') free)"; exit 1; }; }
put "$E/enc_all.pt" enc_all.pt
for f in rank_K.txt rank_P.txt rank.json table.json; do [ -s "$R/$f" ] && put "$R/$f" "$f"; done
if "$ZPY" -c "import json, sys; sys.exit(0 if 'e2' in json.load(open(sys.argv[1]))['features'].get('K', []) else 1)" "$R/rank.json"; then
  [ -s "$R/e2_K.txt" ] || { echo "ZPACK FAILED: the ranker of K of $R reads the second engine's column and there is no e2_K.txt (python -m casmi26.zero.engine2)"; exit 2; }
  put "$R/e2_K.txt" e2_K.txt                             # the second engine's trees (casmi26.zero.engine2): the kernel makes the column
  echo "the ranker of K reads the second engine: e2_K.txt is in the pack"
fi
lists=(main known library)
if "$ZPY" -c "import json, sys; sys.exit(0 if 'D' in json.load(open(sys.argv[1]))['kaggle'] else 1)" "$R/rank.json"; then   # Phase 1 ran with lane 4
  lists+=(derived)
  if "$ZPY" -c "import json, sys; sys.exit(0 if json.load(open(sys.argv[1]))['kaggle']['D']['by'] == 'ranker' else 1)" "$R/rank.json"; then
    [ -s "$R/rank_D.txt" ] || { echo "ZPACK FAILED: rank.json of $R lists the derivatives by their ranker and there is no rank_D.txt"; exit 2; }
    put "$R/rank_D.txt" rank_D.txt
  fi
  echo "Phase 1 ran with lane 4: the pack also gives the list derived (the main list with the derivatives)"
fi
if "$ZPY" -c "import json, sys; sys.exit(0 if any(c in ('x', 'x_z') for v in json.load(open(sys.argv[1]))['features'].values() for c in v) else 1)" "$R/rank.json"; then
  [ -s "$J/judge_all.pt" ] || { echo "ZPACK FAILED: the rankers of $R read the judge and there is no judge_all.pt in $J (cluster/zero_judge.sh; or Phase 1 again with ZRANK_JUDGE=0)"; exit 2; }
  put "$J/judge_all.pt" judge_all.pt
  echo "the rankers read the judge: judge_all.pt is in the pack$([ "$judgename" = base ] || echo " (the judge $judgename, of $J)")"
  # a judge trained next to a simulator (ZJUDGE_SHARES) reads its shares on Kaggle too: that simulator's all copy goes with it
  reads="$("$ZPY" -c "import sys, torch; print((torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('shares') or {}).get('name') or '')" "$J/judge_all.pt")" \
    || { echo "ZPACK FAILED: judge_all.pt of $J could not be read"; exit 1; }
  if [ -n "$reads" ]; then
    d="$CASMI_RESULTS/zero/sim-$reads"; [ "$reads" = base ] && d="$S"
    [ -s "$d/sim_all.pt" ] || { echo "ZPACK FAILED: the judge $judgename reads the simulator $reads and there is no sim_all.pt in $d (its all copy: cluster/zero_duo.sh trains it after the fold copy)"; exit 2; }
    put "$d/sim_all.pt" judge_sim_all.pt
    echo "the judge reads the simulator $reads: its all copy is in the pack as judge_sim_all.pt (of $d)"
  fi
fi
if "$ZPY" -c "import json, sys; sys.exit(0 if any(c in ('s', 's_z') for v in json.load(open(sys.argv[1]))['features'].values() for c in v) else 1)" "$R/rank.json"; then
  [ "${#simnames[@]}" -le 6 ] || { echo "ZPACK FAILED: the table of $R was made with ${#simnames[@]} simulators: a pack holds six at most"; exit 2; }
  k=0
  for d in "${simdirs[@]}"; do   # the first is sim_all.pt, as in every pack; the ones after it sim_all_2.pt, sim_all_3.pt, ...
    k=$((k + 1)); to="sim_all.pt"; [ "$k" -gt 1 ] && to="sim_all_$k.pt"
    [ -s "$d/sim_all.pt" ] || { echo "ZPACK FAILED: the rankers of $R read the simulator and there is no sim_all.pt in $d (cluster/zero_sim.sh; or Phase 1 again with ZRANK_SIM=0)"; exit 2; }
    put "$d/sim_all.pt" "$to"
  done
  if [ "${simnames[*]}" = base ]; then echo "the rankers read the simulator: sim_all.pt is in the pack"
  elif [ "$k" = 1 ]; then echo "the rankers read the simulator ${simnames[*]}: its all copy is in the pack (sim_all.pt, of ${simdirs[0]})"
  else echo "the rankers read the simulators ${simnames[*]}: their all copies are in the pack (sim_all.pt$([ "$k" = 2 ] && echo " and sim_all_2.pt")$([ "$k" -gt 2 ] && echo ", then sim_all_2.pt up to sim_all_$k.pt"))"; fi
fi
if [ -n "$gate" ]; then   # the chain of the gate's lab, with the strength the lists that follow it use
  # (by the rankers, the chain reads every set in its ranker's order: the derivatives' too, where the list goes by the encoder's)
  [ "${gate%%:*}" = rankers ] && [ -s "$R/rank_D.txt" ] && [ ! -s "$K/rank_D.txt" ] && [[ " ${lists[*]} " == *" derived "* ]] && put "$R/rank_D.txt" rank_D.txt
  "$ZPY" -m casmi26.zero.gate --out "$G" --pack "$K" --by "${gate%%:*}" --strength "${gate#*:}" || { echo "ZPACK FAILED: the gate's chain (ZPACK_GATE=$gate)"; exit 1; }
  chains=(chain); [[ " ${lists[*]} " == *" derived "* ]] && "$ZPY" -c "import json, sys; sys.exit(0 if 'derived' in json.load(open(sys.argv[1]))['lists'] else 1)" "$K/gate.json" && chains+=(chain4)
  lists+=("${chains[@]}")
  echo "the pack holds a chain of the gate's lab: it also gives the lists ${chains[*]} (main and derived keep the constants)"
fi
if [ "$pubc" = 1 ]; then   # the public column with its three numbers, and the store it was measured with
  "$ZPY" -m casmi26.zero.pubcol --out "$O" --pack "$K" --store "$SP" ${fit:+--fit "$fit"} || { echo "ZPACK FAILED: the public column (ZPACK_PUB=1${fit:+, ZPUBCOL_FIT=$fit})"; exit 1; }
  withc=(pub)
  for l in chain chain4; do [[ " ${lists[*]} " == *" $l "* ]] && withc+=("${l}pub"); done   # the lists that follow the chain, with the column
  lists+=("${withc[@]}")
  echo "the pack holds the public column: it also gives the lists ${withc[*]} (the other lists are what they were)"
fi
if [ -n "$only" ]; then   # of the lists beyond the three every pack gives, only the ones asked for
  for l in $only; do
    [[ " ${lists[*]} " == *" $l "* ]] || { echo "ZPACK FAILED: ZPACK_LISTS asks for the list $l, which this pack cannot give (it gives: ${lists[*]}; chain and chain4 need ZPACK_GATE, pub ZPACK_PUB=1, chainpub and chain4pub both)"; exit 2; }
  done
  lists=(main known library $only)
  echo "ZPACK_LISTS: the pack rehearses and gives the lists ${lists[*]} alone"
fi
put "$B/bench.json" bench.json
put "$F/molecules.parquet" molecules.parquet
put "$co" coconut.parquet
for f in meta.json rows.parquet mols.parquet known.parquet bank_mass.npy spec_off.npy spec_mz.npy spec_it.npy; do put "$C/$f" "$f"; done
"$ZPY" - "$K" "$pc" "$co" "$E" "$(git rev-parse --short HEAD 2>/dev/null)" <<'PY' || { echo "ZPACK FAILED: the pack's manifest"; exit 1; }
import hashlib
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

pack, pubchem, coconut, enc, commit = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


files = {p.name: {"bytes": p.stat().st_size, "md5": md5(p)} for p in sorted(pack.iterdir()) if p.is_file() and p.name != "pack.json"}
pm = pq.ParquetFile(pubchem).metadata
rank = json.loads((pack / "rank.json").read_text())
fold = json.loads((enc / "enc_fold.json").read_text()) if (enc / "enc_fold.json").exists() else {}
info = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "commit": commit, "files": files,
        "pubchem": {"rows": pm.num_rows, "row_groups": pm.num_row_groups, "bytes": Path(pubchem).stat().st_size, "path": pubchem},
        "coconut": {"rows": pq.ParquetFile(coconut).metadata.num_rows, "path": coconut},
        "encoder": {"fold_best_step": fold.get("best_step"), "fold_steps": fold.get("steps"), "panel": (fold.get("panel") or {}).get("every", {}).get("both_all")},
        "kaggle": rank.get("kaggle"), "bench_board": {name: v.get("board") for name, v in (rank.get("variants") or {}).items()}}
(pack / "pack.json").write_text(json.dumps(info, indent=1) + "\n")
total = sum(f["bytes"] for f in files.values())
print(f"ZPACK pack of {info['made']} (commit {commit or 'unknown'}; the kernel's log names the pack it read the same way): "
      f"{len(files)} files, {total / 1e6:,.0f} MB; PubChem table {pm.num_rows:,} structures in {pm.num_row_groups:,} row groups "
      f"({info['pubchem']['bytes'] / 1e9:.1f} GB); COCONUT {info['coconut']['rows']:,}")
print("ZPACK lists the bench measured, on the board if the worlds' shares are right: "
      + "; ".join(f"{name}: gold {b['gold']:.3f}, every {b['every']:.3f}" for name, b in info["bench_board"].items() if b))
PY
ls -lh "$K"

echo "== 3 rehearsal on the visible test: the ${#lists[@]} lists, with the code and the files Kaggle will run"
for list in "${lists[@]}"; do
  echo "-- list $list"
  with=(); case "$list" in derived|chain4|chain4pub) [ -n "$wrote" ] && with=(--writings "$wrote") ;; esac
  "$ZPY" -m casmi26.zero.infer --test "$comp/test.parquet" --pack "$K" --pubchem "$pc" --out "$T/$list/submission.csv" --list "$list" \
    --procs "$P" --errors raise ${with[@]+"${with[@]}"} || { echo "ZPACK FAILED: the rehearsal of the list $list (nothing was uploaded)"; exit 1; }
done
"$ZPY" - "$T" "${lists[@]}" <<'PY' || echo "ZPACK warning: the lists could not be compared"
import sys
from pathlib import Path

import pandas as pd

root = Path(sys.argv[1])
subs = {name: pd.read_csv(root / name / "submission.csv").set_index("molecule_id")["smiles"] for name in ("main", "known", "library")}
first = {name: s.str.split(";").str[0] for name, s in subs.items()}
n = len(subs["main"])
print(f"ZPACK rehearsal: {n:,} molecules; the first structure is the same in main and known for {(first['main'] == first['known']).mean():.1%}, "
      f"in main and library for {(first['main'] == first['library']).mean():.1%}; molecules without a library list: "
      f"{(subs['library'] == 'C').mean():.1%}; without any list: {(subs['main'] == 'C').mean():.1%}")
if "derived" in sys.argv[2:]:
    d = pd.read_csv(root / "derived" / "submission.csv").set_index("molecule_id")["smiles"].reindex(subs["main"].index)
    print(f"ZPACK rehearsal, the list with lane 4: the first structure is the same as in main for {(d.str.split(';').str[0] == first['main']).mean():.1%}, "
          f"the whole list for {(d == subs['main']).mean():.1%}")
# the lists that follow the gate's chain, against the ones that keep the constants; the list with the public column, against main
for name, like, what in (("chain", "main", "the gate reads the sets"), ("chain4", "derived", "the gate reads the sets"),
                         ("pub", "main", "the public column after the K ranker"),
                         ("chainpub", "chain", "the public column after the K ranker, then the gate that reads the sets"),
                         ("chain4pub", "chain4", "the public column after the K ranker, then the gate that reads the sets")):
    if name in sys.argv[2:] and like in sys.argv[2:]:
        c = pd.read_csv(root / name / "submission.csv").set_index("molecule_id")["smiles"].reindex(subs["main"].index)
        o = pd.read_csv(root / like / "submission.csv").set_index("molecule_id")["smiles"].reindex(subs["main"].index)
        print(f"ZPACK rehearsal, the list {name} ({what}): the first structure is the same as in {like} for "
              f"{(c.str.split(';').str[0] == o.str.split(';').str[0]).mean():.1%}, the whole list for {(c == o).mean():.1%}")
try:  # what the kernel will take on Kaggle's 4 cores, from what each step took here
    import json

    from casmi26.zero.infer import on_cores, span

    took = {name: json.loads((root / name / "zinfer.json").read_text()) for name in sys.argv[2:]}
    one = next(iter(took.values()))
    print(f"ZPACK time on Kaggle's 4 cores, estimated from this node's {one['time']['procs']} for the {one['molecules']:,} molecules of the visible "
          "test: " + ", ".join(f"{name} about {span(on_cores(info['time'], 4))} (here {span(info['seconds'])})" for name, info in took.items())
          + "; the kernel holds itself to 8 h (kaggle/zero/zero.py) and the scoring run reads a hidden file, possibly several times as large")
except Exception as err:  # noqa: BLE001
    print(f"ZPACK warning: the time on Kaggle could not be estimated ({type(err).__name__}: {err})")
PY
for list in "${lists[@]}"; do put "$T/$list/submission.csv" "rehearsal_$list.csv"; done   # the kernel compares its lists with these

if [ "${ZPACK_UPLOAD:-1}" != 1 ]; then
  echo "ZPACK pack ready in $K, not uploaded (ZPACK_UPLOAD=0)"
  echo "[$(date -Is)] zero_pack done"; exit 0
fi
echo "== 4 upload"
# the account: the one the wheel's dataset names (the laptop's scripts/ship_zero.sh reads the same file), else this node's own
owner="${KAGGLE_USERNAME:-$("$ZPY" -c "
import json, os
try:
    print(json.load(open('kaggle/code-dataset/dataset-metadata.json'))['id'].split('/')[0])
except Exception:
    print(json.load(open(os.path.expanduser('~/.kaggle/kaggle.json')))['username'])" 2>/dev/null)}"
[ -n "$owner" ] || { echo "ZPACK FAILED: no Kaggle account found (kaggle/code-dataset/dataset-metadata.json, ~/.kaggle/kaggle.json, KAGGLE_USERNAME): the pack waits in $K"; exit 1; }
bash "$here/upload_models.sh" "$owner/$slug" "$slug" "$K" > "$T/upload.log" 2>&1
rc=$?; tail -3 "$T/upload.log" | grep -o "status: .*" | tail -1
[ "$rc" = 0 ] && grep -q "ready" "$T/upload.log" || { tail -15 "$T/upload.log"; echo "ZPACK FAILED: the upload of $slug (whole output in $T/upload.log); the pack waits in $K"; exit 1; }
echo "ZPACK uploaded: $slug (ready)"
if [ "${ZPACK_DB:-0}" = 1 ] || ! uv run --group dev kaggle datasets status "$owner/casmi26-zero-db" >/dev/null 2>&1; then
  bash "$here/upload_models.sh" "$owner/casmi26-zero-db" "casmi26-zero-db" "$pc" > "$T/upload_db.log" 2>&1
  rc=$?; tail -3 "$T/upload_db.log" | grep -o "status: .*" | tail -1
  [ "$rc" = 0 ] && grep -q "ready" "$T/upload_db.log" || { tail -15 "$T/upload_db.log"; echo "ZPACK FAILED: the upload of casmi26-zero-db (whole output in $T/upload_db.log)"; exit 1; }
  echo "ZPACK uploaded: casmi26-zero-db (ready)"
else
  echo "ZPACK casmi26-zero-db is already on Kaggle: kept (ZPACK_DB=1 uploads the table again)"
fi
echo "ZPACK done: on the laptop, bash scripts/ship_zero.sh ${run:+--run $run }\"MESSAGE\"$([[ " ${lists[*]} " == *" derived "* ]] && echo " (the list with lane 4: bash scripts/ship_zero.sh ${run:+--run $run }--list derived \"MESSAGE\")")$([[ " ${lists[*]} " == *" chain "* ]] && echo " (the list that follows the gate's chain: bash scripts/ship_zero.sh ${run:+--run $run }--list chain \"MESSAGE\")")$([[ " ${lists[*]} " == *" pub "* ]] && echo " (the list with the public column: bash scripts/ship_zero.sh ${run:+--run $run }--list pub \"MESSAGE\")")$(for l in chainpub chain4pub; do [[ " ${lists[*]} " == *" $l "* ]] && echo " (${l%pub} with the public column: bash scripts/ship_zero.sh ${run:+--run $run }--list $l \"MESSAGE\")"; done)"
echo "[$(date -Is)] zero_pack done"
