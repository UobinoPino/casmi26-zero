#!/usr/bin/env bash
# The files of the public column that the GPU node could not take by itself (cluster/zero_pub.sh), taken from a
# machine that can open their sites: bash and curl are all it needs.
#   wheels   the three wheels ms-pred's environment takes from two sites that are not PyPI, for Python 3.11 and
#            CUDA 12.4, from the very pages ms-pred's pyproject.toml names: DGL (data.dgl.ai, a few hundred MB) and
#            torch-scatter and torch-sparse (data.pyg.org, a few MB each). The job points ms-pred's environment at
#            the folder only when the node cannot open those sites itself.
#   ckpt     the archive of the checkpoint its authors publish, GLACIER trained on MassSpecGym (the Dropbox link of
#            ms-pred's README; its size is not declared: the line before the download says it when the site does)
# Every file's size is printed before it is taken; a file that is there already is kept, so a machine that opens the
# sites on one network and the cluster on another (a VPN) runs it twice: once to download, once to copy.
#
#   bash cluster/zero_pub_fetch.sh DIR            into DIR/wheels and DIR/ckpt
#                                                 (bash cluster/zero_pub.sh --fetch calls it with $CASMI_RESULTS/zero/pub)
#   bash cluster/zero_pub_fetch.sh --to-cluster   on the laptop, when the login node cannot open the sites either: into a
#                                                 folder of /tmp, then copied (scp) to the cluster, beside the repository
#                                                 that `git remote get-url cluster` names
#   --wheels | --ckpt after either: only that part
# ZPUB_URL the checkpoint's link | ZPUB_DGL_PAGE, ZPUB_PYG_PAGE the two pages | ZPUB_DGL_ALT the page tried when DGL's
# does not open | ZPUB_PYTAG (cp311)
set -uo pipefail

ZPUB_URL="${ZPUB_URL:-https://www.dropbox.com/scl/fo/r82eluc6qhm48h9b4xgze/AK_SVKXUOcJlGk8TnC6na9I?rlkey=c4upk39c21h6go4rbzxfmd9jo&st=ej5jyzdp&dl=1}"
DGL_PAGE="${ZPUB_DGL_PAGE:-https://data.dgl.ai/wheels/torch-2.6/cu124/repo.html}"   # [[tool.uv.index]] dgl-cu124 of ms-pred
# the same folder at the storage behind that site: on 29 November 2026 the site answered no network, and this did
DGL_ALT="${ZPUB_DGL_ALT:-https://dgl-data.s3.us-west-2.amazonaws.com/wheels/torch-2.6/cu124/repo.html}"
PYG_PAGE="${ZPUB_PYG_PAGE:-https://data.pyg.org/whl/torch-2.6.0+cu124.html}"       # [[tool.uv.index]] pyg-cu124
PYTAG="${ZPUB_PYTAG:-cp311}"                                                       # zero_pub.sh: uv sync --python 3.11
usage='usage: bash cluster/zero_pub_fetch.sh DIR|--to-cluster [--wheels|--ckpt]'

to_cluster=0; dir=""; part=all
case "${1:-}" in
  --to-cluster) to_cluster=1 ;;
  ""|-*) echo "$usage" >&2; exit 2 ;;
  *) dir="$1" ;;
esac
case "${2:-}" in "") ;; --wheels) part=wheels ;; --ckpt) part=ckpt ;; *) echo "$usage" >&2; exit 2 ;; esac
command -v curl > /dev/null || { echo "ZPUBFETCH FAILED: no curl here"; exit 2; }

if [ "$to_cluster" = 1 ]; then   # where the cluster keeps the results: beside the repository the laptop pushes to
  url="$(git remote get-url cluster 2>/dev/null)" || { echo "ZPUBFETCH FAILED: no git remote named cluster here: run it from the repository on the laptop"; exit 2; }
  case "$url" in
    ssh://*) rest="${url#ssh://}"; host="${rest%%/*}"; path="/${rest#*/}" ;;
    *:*) host="${url%%:*}"; path="${url#*:}" ;;
    *) echo "ZPUBFETCH FAILED: the remote cluster is not an ssh address"; exit 2 ;;
  esac
  case "$path" in /*) ;; *) echo "ZPUBFETCH FAILED: the remote cluster does not name a whole path on the cluster"; exit 2 ;; esac
  dest="$(dirname "$path")/casmi-results/zero/pub"
  dir="${TMPDIR:-/tmp}/casmi-pub-fetch"
fi
mkdir -p "$dir/wheels" "$dir/ckpt" || { echo "ZPUBFETCH FAILED: $dir cannot be written"; exit 2; }

mb() { awk -v b="${1:-0}" 'BEGIN { if (b + 0 > 0) printf "%.0f MB", b / 1048576; else printf "size not declared" }'; }
is_zip() { [ "$(head -c 2 "$1" 2>/dev/null)" = "PK" ]; }
size_of() {   # what the site says the file weighs, in bytes (nothing when it does not say)
  curl -sSIL --connect-timeout 30 --max-time 60 "$1" 2>/dev/null | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { if (n + 0 > 0) print n }'
}
take() {   # take URL FILE WHAT: the file, unless it is there already; a wheel and the archive are zip files
  local url="$1" file="$2" what="$3" n
  if [ -s "$file" ] && is_zip "$file"; then echo "   kept: ${file##*/} ($(mb "$(wc -c < "$file")"))"; return 0; fi
  n="$(size_of "$url")"
  echo "   downloading $what: ${file##*/}, $(mb "$n")"
  if curl -sSfL --connect-timeout 30 --retry 3 --max-time 7200 -o "$file.part" "$url" && is_zip "$file.part"; then
    mv "$file.part" "$file"; echo "   done: ${file##*/} ($(mb "$(wc -c < "$file")"))"; return 0
  fi
  echo "   what the site sent: $(wc -c < "$file.part" 2>/dev/null || echo 0) bytes, $(head -c 200 "$file.part" 2>/dev/null | tr -c '[:print:]' ' ' | cut -c1-100)"
  rm -f "$file.part"
  return 1
}
links() {   # links PAGE: the wheels a page of links names, as whole addresses (a link is read from the page's own folder)
  local page="$1" html base root h
  html="$(curl -sSfL --connect-timeout 30 --retry 3 --max-time 120 "$page")" || return 1
  base="${page%/*}"; root="$(sed -E 's#^(https?://[^/]+).*#\1#' <<<"$page")"
  grep -oiE "href=[\"'][^\"']+\.whl([#?][^\"']*)?[\"']" <<<"$html" | sed -E "s/^[^\"']*[\"']//; s/[\"']\$//; s/[#?].*\$//" | while IFS= read -r h; do
    case "$h" in http://*|https://*) echo "$h" ;; //*) echo "https:$h" ;; /*) echo "$root$h" ;; *) echo "$base/$h" ;; esac
  done
}
name_of() { local n="${1##*/}"; n="${n//%2B/+}"; echo "${n//%2b/+}"; }   # the wheel's file name, as pip and uv read it
newest() {   # newest PACKAGE < addresses: the last release for this Python on Linux (a final release before a preview)
  local pkg="$1" all pick
  all="$(while IFS= read -r u; do n="$(name_of "$u")"
           [[ "$n" == "$pkg"-[0-9]*-"$PYTAG"-"$PYTAG"-*linux*x86_64.whl ]] && printf '%s\t%s\n' "$n" "$u"; done)"
  pick="$(grep -E "^$pkg-[0-9]+(\.[0-9]+)*(\.post[0-9]+)?[+-]" <<<"$all" | sort -t "$(printf '\t')" -k1,1V | tail -1)"
  [ -n "$pick" ] || pick="$(sort -t "$(printf '\t')" -k1,1V <<<"$all" | tail -1)"
  cut -f2 <<<"$pick"
}
wheel() {   # wheel PAGE PACKAGE...: the newest wheel of each package the page names
  local page="$1" all u pkg f ok=0; shift
  all="$(links "$page")" || {   # the page is closed from here: a wheel an earlier run took is kept
    for pkg in "$@"; do
      f="$(find "$dir/wheels" -maxdepth 1 -type f -name "$pkg-[0-9]*-$PYTAG-$PYTAG-*linux*x86_64.whl" 2>/dev/null | sort -V | tail -1)"
      if [ -n "$f" ] && is_zip "$f"; then echo "   kept: ${f##*/} ($(mb "$(wc -c < "$f")")), taken earlier (this machine cannot open $page now)"
      else echo "   this machine cannot open $page: no $pkg wheel"; ok=1; fi
    done
    return "$ok"; }
  for pkg in "$@"; do
    u="$(newest "$pkg" <<<"$all")"
    [ -n "$u" ] || { echo "   $page names no $pkg wheel for $PYTAG on Linux ($(grep -c . <<<"$all") wheels in all)"; ok=1; continue; }
    take "$u" "$dir/wheels/$(name_of "$u")" "from ${page#https://}" || ok=1
  done
  return "$ok"
}

bad=0
if [ "$part" != ckpt ]; then
  echo "ZPUBFETCH wheels, into $dir/wheels"
  wheel "$DGL_PAGE" dgl || { echo "   the same folder at the storage behind the site:"; wheel "$DGL_ALT" dgl; } || bad=1
  wheel "$PYG_PAGE" torch_scatter torch_sparse || bad=1
fi
if [ "$part" != wheels ]; then
  echo "ZPUBFETCH checkpoint (GLACIER trained on MassSpecGym, the authors' link), into $dir/ckpt"
  if [ -n "$(find "$dir/ckpt" -type f -name '*.ckpt' 2>/dev/null | head -1)" ]; then echo "   kept: a .ckpt file is there already"
  else take "$ZPUB_URL" "$dir/ckpt/glacier_msg.zip" "from the authors' Dropbox folder" || bad=1; fi
fi
have="$(find "$dir/wheels" "$dir/ckpt" -type f \( -name '*.whl' -o -name '*.zip' -o -name '*.ckpt' \) 2>/dev/null | wc -l)"
echo "ZPUBFETCH $have files in $dir$([ "$bad" = 0 ] || echo "; some could not be taken from this machine (above)")"

if [ "$to_cluster" = 1 ]; then
  [ "$have" -gt 0 ] || { echo "ZPUBFETCH FAILED: nothing to copy to the cluster"; exit 1; }
  echo "ZPUBFETCH copying to the cluster: $dest"
  # shellcheck disable=SC2029
  ssh "$host" "mkdir -p '$dest/wheels' '$dest/ckpt'" || { echo "ZPUBFETCH FAILED: the cluster did not answer (ssh)"; exit 1; }
  for sub in wheels ckpt; do
    files=(); while IFS= read -r f; do files+=("$f"); done < <(find "$dir/$sub" -maxdepth 1 -type f \( -name '*.whl' -o -name '*.zip' -o -name '*.ckpt' \))
    [ "${#files[@]}" -eq 0 ] || scp -q "${files[@]}" "$host:$dest/$sub/" || { echo "ZPUBFETCH FAILED: the copy of $sub (scp)"; exit 1; }
  done
  if [ "$bad" = 0 ]; then echo "ZPUBFETCH copied. On the cluster: cd /work/\$USER/casmi26 && bash cluster/zero_pubq.sh"
  else echo "ZPUBFETCH copied what this machine could take. What it could not (above) is still missing on the cluster: the job would stop again without it"; fi
elif [ "$bad" != 0 ]; then
  echo "ZPUBFETCH next, if the job cannot take them either: on the laptop, bash cluster/zero_pub_fetch.sh --to-cluster"
fi
exit "$bad"
