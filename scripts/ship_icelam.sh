#!/usr/bin/env bash
# Board test of ICEBERG's weight in V16's final re-scoring (ICE_LAM, V16 = 1.0), three variants, two Kaggle runs at a
# time, one submission each:
#   ftlam2   fine-tuned ICEBERG (robertomanea/casmi26-iceberg-ft), ICE_LAM 2.0
#   lam2     shipped ICEBERG, ICE_LAM 2.0             (control: the weight alone)
#   lam0     ICE_LAM 0: ICEBERG's term off            (what ICEBERG contributes at all)
#   bash scripts/ship_icelam.sh [VARIANT ...]          logs: kout-logs/casmi26-dg16-<variant>.log
set -uo pipefail
LAM="TOPN, ICE_LAM, ICE_BUDGET, ICE_PC = 60, 1.0, 5400, True"
FT="    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\\n=>    ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))\\n    exec(open(find('ice_ft_apply.py')).read())  # casmi26 fine-tuned ICEBERG\\n"
vs=("$@"); [ ${#vs[@]} -gt 0 ] || vs=(ftlam2 lam2 lam0)
mkdir -p kout-logs
for v in "${vs[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n; done
  slug="casmi26-dg16-$v"
  case "$v" in
    ftlam2) a=(bash scripts/ship_dg16.sh "$slug" "dg16 + fine-tuned ICEBERG, ICE_LAM 2.0" "robertomanea/casmi26-iceberg-ft" "$FT" "$LAM=>${LAM/1.0,/2.0,}") ;;
    lam2)   a=(bash scripts/ship_dg16.sh "$slug" "dg16, ICE_LAM 2.0 (shipped ICEBERG)" "" "$LAM=>${LAM/1.0,/2.0,}") ;;
    lam0)   a=(bash scripts/ship_dg16.sh "$slug" "dg16, ICE_LAM 0 (ICEBERG term off)" "" "$LAM=>${LAM/1.0,/0.0,}") ;;
    *) echo "unknown variant $v"; exit 2 ;;
  esac
  echo "==> $v: kernel robertomanea/$slug, log kout-logs/$slug.log"
  "${a[@]}" > "kout-logs/$slug.log" 2>&1 &
  sleep 30
done
wait
for v in "${vs[@]}"; do echo "$v: $(tail -n 1 "kout-logs/casmi26-dg16-$v.log")"; done
