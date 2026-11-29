# The recipes of the runs cluster/zero_duo.sh trains (sourced): what a name asks of its trainer.
#   recipe KIND:NAME   KIND is enc (the encoder E, casmi26.zero.encoder) or sim (the simulator S, casmi26.zero.sim)
# sets R_ARGS (the trainer's options), R_MIN (the minutes of the fold copy; the all copy follows the fold copy's choice)
# and R_ALTS (an array: what to train instead when the recipe's rehearsal on the GPU fails or is too slow, in this order).
# A name that ends in _sN is the same recipe with the seed N (enc:e1_s1, sim:base_s1): another drawing of the same model,
# to be read together with the first. Returns 1 for a name it does not know.
# The results of a run go to $CASMI_RESULTS/zero/enc-NAME or zero/sim-NAME.
#
# The encoder E (the plan's E1: what it learns from, and what it reads)
#   e1    the five changes together: 24 hard decoys per molecule (the structures of its own PubChem window most like it,
#         from the judge's mining), natural products drawn three times as often, the instrument hidden in 15% of the
#         training queries, 256 tokens instead of 160, and the attention reads the mass difference of every two peaks
#   e1a   the half that changes what it learns from: hard decoys, natural products, hidden instrument
#   e1b   the half that changes what it reads: 256 tokens, mass differences
#   base  today's recipe (for another seed: base_s2)
# The simulator S (the plan's S1)
#   wide  a larger network: graph 256 wide and 6 layers deep, transformer 256 wide and 4 layers, 200 minutes
#   base  today's recipe (base_s1 is its second seed: the mean of two simulators is the measure)
recipe() {
  local item="$1" kind name seed="" learn="--k-hard 24 --np-weight 3 --hide-inst 0.15" i
  R_ARGS=""; R_MIN=0; R_ALTS=()
  [[ "$item" =~ ^(enc|sim):([A-Za-z0-9]+)(_s([0-9]+))?$ ]] || return 1
  kind="${BASH_REMATCH[1]}"; name="${BASH_REMATCH[2]}"; seed="${BASH_REMATCH[4]}"
  case "$kind:$name" in
    enc:e1)   R_MIN=300; R_ARGS="$learn --max-tokens 256 --pair 1"; R_ALTS=("$learn --max-tokens 256" "$learn") ;;
    enc:e1a)  R_MIN=300; R_ARGS="$learn" ;;
    enc:e1b)  R_MIN=300; R_ARGS="--max-tokens 256 --pair 1"; R_ALTS=("--pair 1") ;;
    enc:base) R_MIN=300 ;;
    sim:wide) R_MIN=200; R_ARGS="--dg 256 --gnn-layers 6 --d 256 --layers 4 --ff 768 --head 384"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:base) R_MIN=150 ;;
    *) return 1 ;;
  esac
  if [ -n "$seed" ]; then
    R_ARGS="${R_ARGS:+$R_ARGS }--seed $seed"
    for i in "${!R_ALTS[@]}"; do R_ALTS[$i]="${R_ALTS[$i]} --seed $seed"; done
  fi
  return 0
}
RECIPES="enc:e1 enc:e1a enc:e1b enc:base_sN sim:wide sim:base_sN (any name with _sN for the seed N)"
