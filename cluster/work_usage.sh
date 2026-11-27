#!/usr/bin/env bash
# What /work holds and what still depends on it. Run ON gpu01: its /scratch_local copies of the datasets
# (casmi-data-b0487, casmi-data-dg16) are partly SYMLINKS into /work/$USER/casmi-data (casmi26.mirror reuses
# identical files), so a /work dataset that looks unused can still be the real file behind a scratch copy.
#   ssh gpu01 bash /work/$USER/casmi26/cluster/work_usage.sh          (or through cluster/submit.sh --host gpu01)
set -uo pipefail
M=/work/$USER/casmi-data; R=/work/$USER/casmi-results; REPO=/work/$USER/casmi26
links="$(mktemp)"
find /scratch_local/"$USER" -type l -printf '%l\n' 2>/dev/null | grep "^$M/" > "$links"
echo "== /work datasets: size | symlinks from gpu01 scratch into it | cluster scripts naming it"
for d in "$M"/datasets/*/*; do
  rel="${d#$M/datasets/}"; slug="${rel#*/}"
  n=$(grep -c "^$d/" "$links")
  s=$(grep -l -- "$slug" "$REPO"/cluster/*.sh "$REPO"/cluster/*.py 2>/dev/null | wc -l)
  printf '%7s  %5s links  %3s scripts  %s\n' "$(du -sh "$d" 2>/dev/null | cut -f1)" "$n" "$s" "$rel"
done | sort -hr
printf '%7s  %5s links  %15s  %s\n' "$(du -sh "$M/competition" | cut -f1)" "$(grep -c "^$M/competition" "$links")" "" competition
echo; echo "== other folders in $M"; du -sh "$M"/* 2>/dev/null | grep -v "/datasets$\|/competition$" | sort -hr
echo; echo "== $R"; du -sh "$R"/* 2>/dev/null | sort -hr | head -40
echo; echo "== /work/$USER/.cache"; du -sh /work/"$USER"/.cache/* 2>/dev/null | sort -hr | head
echo; echo "== where ~/.cache points"; ls -ld ~/.cache 2>/dev/null
echo; echo "== quota"; (lfs quota -hu "$USER" /work 2>/dev/null || quota -s 2>/dev/null) | tail -n 4
rm -f "$links"
