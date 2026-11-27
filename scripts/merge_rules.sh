# Sourced by scripts/ship_rules.sh and scripts/ship_fpn2.sh: E006's PubChem merge rules from the
# offline grid (cluster/merge_grid.json) as literal notebook edits, '|'-separated (each must occur
# exactly once; the knobs are only read in the merge cell, so an edit equals the grid's replay).
# Leaderboard (2026-10-13, Ahmed's models): base 0.440, pcheavy_s4 0.438, promote_r0 0.434,
# promote_s2_pop0 0.419, pcfirst_all 0.366.
_S='S_TAU, POP_TAU = 6.0, 5.0'
_L='LIB_TAU, REL_TH = 0.9, 600.0'
_G='SLOTS_AGG, SLOTS_GENTLE = [2, 4, 6, 8, 10], [4, 8, 12, 16, 20]'
_R='(rel > 250.0)'
declare -A EDITS DESC
EDITS[promote_s2_pop0]="$_S=>S_TAU, POP_TAU = 2.0, -1e9"
DESC[promote_s2_pop0]="offline c2 0.432 c1 0.947"
EDITS[pcfirst_all]="$_L=>LIB_TAU, REL_TH = 0.9, -1e9|$_G=>SLOTS_AGG, SLOTS_GENTLE = [1, 2, 3, 4, 5], [4, 8, 12, 16, 20]"
DESC[pcfirst_all]="offline c2 0.521 c1 0.849"
EDITS[pcheavy_s4]="$_G=>SLOTS_AGG, SLOTS_GENTLE = [1, 2, 3, 5, 7], [2, 3, 5, 7, 9]|$_S=>S_TAU, POP_TAU = 4.0, -1e9"
DESC[pcheavy_s4]="offline c2 0.383 c1 0.947"
EDITS[promote_r0]="$_R=>(rel > 0.0)"
DESC[promote_r0]="offline c2 0.368 c1 0.952"
