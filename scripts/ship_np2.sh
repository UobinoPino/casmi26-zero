#!/usr/bin/env bash
# The new pipeline's decision stage, version 0, on the 0.509 base (scripts/ship_base0509.sh, unchanged) + one final
# cell: scripts/cells/vtgl_probe.py (the GLACIER worker) + scripts/cells/gl_lib_probe.py (the library search) +
# scripts/cells/np2_decide.py (the lanes, the common judge, the gate). ONE SUBMISSION per launch, sent as soon as the
# commit run ends.
#   lanes   tier  the virtual tier's candidates that the list given to the tier did not hold
#           lib   the simulated COCONUT library searched by mass (dataset robertomanea/casmi26-glsim)
#           pc    the pinned pipeline's PubChem lane, its 25 candidates per molecule: the pipeline orders them by the
#                 fingerprint product, GLACIER never sees them (gold, cluster/gl_pc_gate.sh v2: the answer first of
#                 the lane's 25 in 16% of the molecules by fingerprint, in 42% by GLACIER)
#   judge   the pipeline's GLACIER, one run for the list's first two answers and every challenger
#   gate    d = judge(best challenger) - judge(the list's first):  d >= M1 rank 1 | M2 <= d < M1 rank 2 | else unchanged
# The two margins are REQUIRED: they come from the table of cluster/gl_lib_gate.py margins (job glmargin) read with
# the board shares of each lane (vtnew1 0.015, vtgl1, gll). There is no default on purpose.
#   NP2_M1=0.30 NP2_M2=0.12 bash scripts/ship_np2.sh > kout-logs/np2.log 2>&1; tail -n 8 kout-logs/np2.log
#   NP2_LANES="tier lib"   which lanes bring challengers: tier, lib, pc
#   NP2_NTIER=30 NP2_NLIB=15 NP2_NPC=25   challengers per molecule and lane (GLACIER's time: 400 x (2 + their sum))
#   NP2_PROBE=only1 | only2 | best   a probe instead of the real list (kernel casmi26-np2-<probe>):
#       only1  only the challengers promoted to rank 1, alone in their list: board x 400 = right promotions
#       only2  the challengers promoted to rank 1 or 2, alone in their list
#       best   the judge's best challenger of every molecule, whatever its margin: the ceiling of the two lanes
#       ranked   no margins: the lanes' candidates in GLACIER's order, top 25, alone (nothing excluded). With
#                NP2_LANES=pc: against 0.060, the board score of the same candidates in the lane's own order
#                NP2_LANES=pc NP2_PROBE=ranked bash scripts/ship_np2.sh > kout-logs/np2-pc-ranked.log 2>&1
#       rankedf  as ranked, by the mean of the lane's rank and GLACIER's rank (ONE lane). Gold (cluster/gl_pc_gate.sh):
#                (gold, cluster/gl_pc_gate.sh v2: lane order 0.294, GLACIER 0.516, the mean of the two ranks 0.441)
#                NP2_LANES=pc NP2_PROBE=rankedf bash scripts/ship_np2.sh > kout-logs/np2-pc-rankedf.log 2>&1
#       libnew   NO judge and NO margins: the library's candidates that the 0.509 list does not hold, in the library's
#                order, top 25, alone in their list. Against the probe gll (the same search, nothing removed): what
#                the library brings that the list lacks. This is the share the gate lives on.
#                NP2_PROBE=libnew bash scripts/ship_np2.sh > kout-logs/np2-libnew.log 2>&1; tail -n 8 kout-logs/np2-libnew.log
#       libnew1  only the first of them
#   NP2_RULE=inplace   the REAL list by another rule, no margins (ONE lane, kernel casmi26-np2-<lane>-inplace): the
#       lane's candidates that the list holds from rank 2 down keep their slots but are ordered among themselves by
#       GLACIER. Nothing enters or leaves the list, rank 1 is not touched. NP2_RULE=inplacef: by the mean of the lane's
#       rank and GLACIER's rank instead (gold: worse than GLACIER alone).
#       NP2_LANES=pc NP2_RULE=inplace bash scripts/ship_np2.sh > kout-logs/np2-pc-inplace.log 2>&1
#   NP2_TAG=b   a second kernel (casmi26-np2-b) to run two settings side by side
# Reading the real list against 0.509: one molecule moved from absent to rank 1 is +0.0025; from rank 1 to rank 2 is
# -0.00125. 0.509 exactly with promotions in the scoring run means they cancel; the probe only1 says how many were right.
# The commit run is a fast commit: every list is a placeholder there, so the gate takes the judge's best challenger
# for every molecule (the whole path runs for real, with GLACIER); it prints "NP2 {...}" with the time GLACIER would
# need on 400 molecules. A problem in the commit run fails it and nothing is submitted. In the scoring run a failure
# of this cell leaves the 0.509 list exactly as it was (a probe then answers the placeholder: 0.000 = did not run).
# Before launching: no other Kaggle GPU session open.
set -uo pipefail
cd "$(dirname "$0")/.."
case "${NP2_PROBE:-}" in libnew|libnew1) NP2_M1=0; NP2_M2=0; NP2_LANES=lib ;; esac     # these probes use neither judge nor margins
case "${NP2_PROBE:-}" in ranked|rankedf|best) NP2_M1="${NP2_M1:-0}"; NP2_M2="${NP2_M2:-0}" ;; esac  # these do not depend on the margins
rule="${NP2_RULE:-gate}"; case "$rule" in inplace|inplacef) NP2_M1=0; NP2_M2=0 ;; esac     # nor do the rules inplace
[ -n "${NP2_M1:-}" ] && [ -n "${NP2_M2:-}" ] || { echo "give the two margins: NP2_M1=... NP2_M2=... bash scripts/ship_np2.sh (from the glmargin table)"; exit 2; }
lanes="${NP2_LANES:-tier lib}"; probe="${NP2_PROBE:-}"; DS="${GLL_DATASET:-robertomanea/casmi26-glsim}"
ltag=""; [ "$lanes" = "tier lib" ] || ltag="-$(echo "$lanes" | tr -d ' ')"       # other lanes: a kernel of their own
case "$probe" in libnew*) ltag="" ;; esac
rtag=""; [ "$rule" = gate ] || rtag="-$rule"
slug="casmi26-np2$ltag$rtag${probe:+-$probe}${NP2_TAG:+-$NP2_TAG}"; cell="/tmp/$slug-cell.py"
for f in vtgl_probe gl_lib_probe np2_decide; do
  uv run python -c "import ast, sys; ast.parse(open(sys.argv[1], encoding='utf-8').read())" "scripts/cells/$f.py" \
    || { echo "scripts/cells/$f.py does not parse"; exit 1; }
done
uv run python - "$cell" "$lanes" "$NP2_M1" "$NP2_M2" "${NP2_NTIER:-30}" "${NP2_NLIB:-15}" "$probe" "${NP2_NPC:-25}" "$rule" <<'PY' || exit 1
import sys
out, lanes, m1, m2, nt, nl, probe, npc, rule = sys.argv[1:10]
cfg = dict(lanes=lanes.split(), m1=float(m1), m2=float(m2), n_tier=int(nt), n_lib=int(nl), n_pc=int(npc), probe=probe, rule=rule)
assert rule in ("gate", "inplace", "inplacef"), f"NP2_RULE {rule!r}: gate, inplace or inplacef"
assert not (rule != "gate" and probe), "NP2_RULE=inplace is a real list: no NP2_PROBE with it"
assert len(cfg["lanes"]) == 1 or not (rule != "gate" or probe == "rankedf"), "NP2_RULE=inplace and NP2_PROBE=rankedf need ONE lane (NP2_LANES=pc)"
assert cfg["lanes"] and set(cfg["lanes"]) <= {"tier", "lib", "pc"}, f"NP2_LANES {lanes!r}: tier, lib, pc"
assert 1 <= cfg["n_pc"] <= 25, "NP2_NPC 1-25 (the lane file holds 25 candidates)"
assert cfg["m2"] <= cfg["m1"], f"NP2_M2 {m2} must not be above NP2_M1 {m1}"
assert probe in ("", "only1", "only2", "best", "ranked", "rankedf", "libnew", "libnew1"), f"NP2_PROBE {probe!r}: only1, only2, best, ranked, rankedf, libnew or libnew1"
assert 1 <= cfg["n_tier"] <= 50 and 1 <= cfg["n_lib"] <= 25 and cfg["n_tier"] + cfg["n_lib"] <= 60, "NP2_NTIER 1-50, NP2_NLIB 1-25, 60 together at most"
code = f"NP2_CFG = {cfg!r}\n"
for f in ("vtgl_probe", "gl_lib_probe", "np2_decide"):
    code += open(f"scripts/cells/{f}.py", encoding="utf-8").read().rstrip("\n") + "\n\n\n"
assert not any(l.startswith("PROBE_MODE") for l in code.splitlines()), "the probe cells must not run on their own here"
compile(code, out, "exec")
open(out, "w", encoding="utf-8").write(code)
print("cell:", out, len(code), "chars |", cfg)
PY
add=""
case " $lanes " in *" lib "*)
  uv run kaggle datasets files "$DS" 2>&1 | grep -q "gl_lib_mass" \
    || { echo "the dataset $DS does not list gl_lib_mass.npy (not uploaded, or Kaggle is still processing it): not shipped"; exit 1; }
  add="$DS" ;;
esac
mkdir -p kout-logs
msg="0.509 base + decision stage v0 (lanes $lanes, GLACIER judge, margins $NP2_M1/$NP2_M2)${probe:+, probe $probe}"
case "$probe" in
  libnew*) msg="0.509 base, probe $probe: the library candidates the 0.509 list does not hold, alone" ;;
  ranked) msg="0.509 base, probe ranked: the candidates of the lanes $lanes in GLACIER order, alone" ;;
  rankedf) msg="0.509 base, probe rankedf: the candidates of the lane $lanes by the mean of lane rank and GLACIER rank, alone" ;;
  best) msg="0.509 base, probe best: GLACIER's best candidate of the lanes $lanes outside the list's first two, alone" ;;
esac
[ "$rule" = inplace ] && msg="0.509 base, lane $lanes reordered in place by GLACIER (rank 1 untouched)"
[ "$rule" = inplacef ] && msg="0.509 base, lane $lanes reordered in place by the mean of lane rank and GLACIER rank (rank 1 untouched)"
echo "==> np2: kernel robertomanea/$slug | $msg"
SLUG="$slug" MSG="$msg" \
  APPEND_CELL="$cell" ADD_DATASETS="$add" bash scripts/ship_base0509.sh
rc=$?
echo "==> np2 in the commit run:"
grep -ho 'NP2 {.\{0,1500\}' "kout-$slug"/*.log 2>/dev/null | sed -e 's/\\n.*$//' -e 's/\\"/"/g' | head -n 1
exit "$rc"
