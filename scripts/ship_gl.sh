#!/usr/bin/env bash
# Board test of GLACIER in V16 (its third re-scoring term, GL_LAM = 1.0), two variants, one submission each:
#   glft    fine-tuned GLACIER (robertomanea/casmi26-glacier-ft), GL_LAM 1.0
#   glc     contrastively fine-tuned GLACIER (robertomanea/casmi26-glacier-ctr), GL_LAM 1.0
#   gloff   GL_LAM 0: GLACIER's term off (what GLACIER contributes at all)
#   gl05 / gl2   shipped GLACIER, GL_LAM 0.5 / 2.0
#   top120  ICEBERG + GLACIER re-score each molecule's top 120 (V16: 60), budgets raised (ICE 5400 -> 7200 s, GL 4000 -> 6000 s)
#   glall   GLACIER on every covered spectrum ([M+H]+ and [M+Na]+; V16: [M+H]+ only)
#   bash scripts/ship_gl.sh [VARIANT ...]          logs: kout-logs/casmi26-dg16-<variant>.log
set -uo pipefail
GLL="GL_SCORES, gl_stats, GL_LAM, GL_BUDGET = {}, dict(molecules=0, changed_vs_ice_top25=0, changed_vs_ice_top1=0), 1.0, 4000"
FT="    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))\\n=>    GL_PKG = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))\\n    exec(open(find('gl_ft_apply.py')).read())  # casmi26 fine-tuned GLACIER\\n"
LAM="TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True"
GLI="    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') == '[M+H]+']) for it in items]"
vs=("$@"); [ ${#vs[@]} -gt 0 ] || vs=(glft gloff)
mkdir -p kout-logs
for v in "${vs[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-dg16-$v"
  case "$v" in
    glft)  a=(bash scripts/ship_dg16.sh "$slug" "dg16 + fine-tuned GLACIER (fold-0 model), GL_LAM 1.0" "robertomanea/casmi26-glacier-ft" "$FT") ;;
    glc)   a=(bash scripts/ship_dg16.sh "$slug" "dg16 + contrastive fine-tuned GLACIER (fold-0 model), GL_LAM 1.0" "robertomanea/casmi26-glacier-ctr" "$FT") ;;
    gloff) a=(bash scripts/ship_dg16.sh "$slug" "dg16, GL_LAM 0 (GLACIER term off)" "" "$GLL=>${GLL/1.0, 4000/0.0, 4000}") ;;
    gl05)  a=(bash scripts/ship_dg16.sh "$slug" "dg16, GL_LAM 0.5 (shipped GLACIER)" "" "$GLL=>${GLL/1.0, 4000/0.5, 4000}") ;;
    top120) a=(bash scripts/ship_dg16.sh "$slug" "dg16, ICEBERG+GLACIER re-score top 120 (V16 60)" "" "$LAM=>${LAM/60, 1.0, 5400/120, 1.0, 7200}" "$GLL=>${GLL/1.0, 4000/1.0, 6000}") ;;
    glall) a=(bash scripts/ship_dg16.sh "$slug" "dg16, GLACIER on [M+H]+ and [M+Na]+" "" "$GLI=>    gl_items = [dict(it, spectra=[s for s in it['spectra'] if s.get('adduct') in ('[M+H]+', '[M+Na]+')]) for it in items]") ;;
    gl2)   a=(bash scripts/ship_dg16.sh "$slug" "dg16, GL_LAM 2.0 (shipped GLACIER)" "" "$GLL=>${GLL/1.0, 4000/2.0, 4000}") ;;
    *) echo "unknown variant $v"; exit 2 ;;
  esac
  echo "==> $v: kernel robertomanea/$slug, log kout-logs/$slug.log"
  "${a[@]}" > "kout-logs/$slug.log" 2>&1 &
  sleep 30
done
wait
for v in "${vs[@]}"; do echo "$v: $(tail -n 1 "kout-logs/casmi26-dg16-$v.log")"; done
