# The recipes of the runs cluster/zero_duo.sh trains (sourced): what a name asks of its trainer.
#   recipe KIND:NAME   KIND is enc (the encoder E, casmi26.zero.encoder) or sim (the simulator S, casmi26.zero.sim)
# sets R_ARGS (the trainer's options), R_MIN (the minutes of the fold copy; the all copy follows the fold copy's choice),
# R_ALTS (an array: what to train instead when the recipe's rehearsal on the GPU fails or is too slow, in this order),
# R_INIT (for a second phase: the name of the simulator it starts from, which must have both its copies; else empty),
# R_SPEC (for an encoder that reads simulated spectra: the name of the simulator that writes them; else empty) and
# R_WIDE (1 when those spectra are the wider set of the plan's E3; else empty).
# A name that ends in _sN is the same recipe with the seed N (enc:e1_s1, sim:base_s1): another drawing of the same model,
# to be read together with the first. A simulator's name that ends in _h0 or _h1 (after the seed, if any) is the same
# recipe trained without that half of the molecules (casmi26.zero.sim half_of): sim:s2_h0 and sim:s2_h1 are the two
# halves of a cross-fit of s2, and each can be asked about the half it never saw as about molecules of the test
# (cluster/zero_judge.sh, ZJUDGE_HALVES). A second phase of a half starts from the same half of its parent.
# Returns 1 for a name it does not know.
# The results of a run go to $CASMI_RESULTS/zero/enc-NAME or zero/sim-NAME.
#
# The encoder E (the plan's E1: what it learns from, and what it reads)
#   e1    the five changes together: 24 hard decoys per molecule (the structures of its own PubChem window most like it,
#         from the judge's mining), natural products drawn three times as often, the instrument hidden in 15% of the
#         training queries, 256 tokens instead of 160, and the attention reads the mass difference of every two peaks
#   e1a   the half that changes what it learns from: hard decoys, natural products, hidden instrument
#   e1b   the half that changes what it reads: 256 tokens, mass differences
#   base  today's recipe (for another seed: base_s2)
# The encoder E with simulated spectra (the plan's E2): one training query in four is a natural product of COCONUT no
# library measured, with the spectra a simulator predicts for it on the test's platform (casmi26.zero.simspec writes
# them once, from the simulator ZDUO_E2_FROM, default s2, both copies of which must be there). They carry an
# instrument value of their own, which no measured spectrum has
#   e2    e1 with them        e2a   e1a with them        e2b   e1b with them        e2s   today's recipe with them
# The encoder E with the wider set of simulated spectra (the plan's E3): COCONUT's natural products over the whole mass
# range of the hidden test as the competition describes it (157 to 1,159 Da, not only the 247 to 429 where the
# platform's training molecules are), drawn with masses spread as that test's would be, and on top, in at most one
# query in ten, a structure of PubChem that looks like a natural product (casmi26.zero.simextra chooses them from the
# generators' table, casmi26.zero.simspec --mass --extra writes the spectra)
#   e3s   e2s with them       e3b   e2b with them
# The simulator S (the plan's S1, S2 and S3)
#   wide  a larger network: graph 256 wide and 6 layers deep, transformer 256 wide and 4 layers, 200 minutes
#   base  today's recipe (base_s1 is its second seed: the mean of two simulators is the measure)
#   s2    the plan's S2, its changes together: 384 pieces read of a structure instead of 256, a piece may lose a small
#         neutral molecule after the cut (water, ammonia, CO, CO2 and four more), the structures with fewer than 128
#         pieces are cut a third time, an ion and a peak are matched within 10 ppm where that is less than 0.005 Da,
#         and the adduct, the energy and the instrument are read again by the last layer
#   s2a   the half that widens what the pieces can give: 384 pieces, the losses, the third cleavage
#   s2b   the half that changes how an ion is matched and how the conditions are read: 10 ppm, the last layer
#   s2w, s2aw, s2bw   the same three on the larger network of `wide`, 200 minutes
#   s3    the plan's S3, a second phase on a simulator that is trained (ZDUO_S3_FROM, default s2; s3_s1 starts from
#         its seed 1, s2_s1): 40 minutes in which, next to the regression, the answer must score above 3 of its near
#         and iso hard negatives. The network and the cut are the parent's. The step kept is the one that judges best
#         on the margin, never one whose margin cosine is more than 0.01 under the start's; when no step does better
#         than the start, both copies are the parent's
#   s3t   the variant with the timsTOF tail: 20 minutes on the timsTOF spectra alone, from the same simulator, kept
#         where the margin's cosine is highest (the start itself when no step is higher)
#   s3l   s3 for longer and on a longer leash: 120 minutes, and a step may be kept with a margin cosine as much as
#         0.04 under the start's (s3 stopped at 0.01, where its MRR as a judge was still rising). From ZDUO_S3_FROM
#   s2l   the same long phase from the simulator s2 whatever ZDUO_S3_FROM says, so that one job holds the long
#         phase of two parents (ZDUO_S3_FROM=s2a ZDUO_GPU0="sim:s3l sim:s2l")
#   s3n   the long phase with 8 negatives a molecule in the place of 3 (as many structures in a step, so fewer
#         molecules). From ZDUO_S3_FROM
#   s4    s2a trained and read with the entropy similarity in the place of the cosine (casmi26.zero.sim --entropy 1):
#         what is predicted where no peak is, and what is measured and not predicted, are counted in full. A second
#         phase on it (ZDUO_S3_FROM=s4) keeps that similarity
#   s4l   the long contrastive phase from s4 (120 minutes, 3 negatives); s4x the same for 240 minutes
#   iso   a simulator for the isomers alone: a second phase on a trained simulator (ZDUO_ISO_FROM, default s3) whose
#         negatives are only the structures with the answer's formula (near, soft, iso and known, each once), 6 a
#         molecule, the contrast weighing 2 and the regression 0.5 (casmi26.zero.sim --c-same 1 --c-reg 0.5). The step
#         kept is the one that orders best the margin's molecules among their isomers alone (1,500 of them), whatever
#         the cosine does (--c-drop 1): it is read only inside a list's block of one formula (casmi26.zero.isocol), never
#         on the whole list. 90 minutes; the network and the cut are the parent's
recipe() {
  local item="$1" kind name seed="" half="" learn="--k-hard 24 --np-weight 3 --hide-inst 0.15" i
  local wide="--dg 256 --gnn-layers 6 --d 256 --layers 4 --ff 768 --head 384"
  local give="--f-max 384 --losses 8 --depth3 128" read="--ppm 10 --late 1" simu="--sim-share 0.25" xtra="--sim-extra 0.1"
  R_ARGS=""; R_MIN=0; R_ALTS=(); R_INIT=""; R_SPEC=""; R_WIDE=""
  [[ "$item" =~ ^(enc|sim):([A-Za-z0-9]+)(_s([0-9]+))?(_h([01]))?$ ]] || return 1
  kind="${BASH_REMATCH[1]}"; name="${BASH_REMATCH[2]}"; seed="${BASH_REMATCH[4]}"; half="${BASH_REMATCH[6]}"
  { [ -z "$half" ] || [ "$kind" = sim ]; } || return 1   # the halves are the simulator's
  case "$kind:$name" in
    enc:e1)   R_MIN=300; R_ARGS="$learn --max-tokens 256 --pair 1"; R_ALTS=("$learn --max-tokens 256" "$learn") ;;
    enc:e1a)  R_MIN=300; R_ARGS="$learn" ;;
    enc:e1b)  R_MIN=300; R_ARGS="--max-tokens 256 --pair 1"; R_ALTS=("--pair 1") ;;
    enc:base) R_MIN=300 ;;
    enc:e2)   R_MIN=300; R_ARGS="$learn --max-tokens 256 --pair 1 $simu"; R_ALTS=("$learn --max-tokens 256 $simu" "$learn $simu") ;;
    enc:e2a)  R_MIN=300; R_ARGS="$learn $simu" ;;
    enc:e2b)  R_MIN=300; R_ARGS="--max-tokens 256 --pair 1 $simu"; R_ALTS=("--pair 1 $simu") ;;
    enc:e2s)  R_MIN=300; R_ARGS="$simu" ;;
    enc:e3s)  R_MIN=300; R_ARGS="$simu $xtra" ;;
    enc:e3b)  R_MIN=300; R_ARGS="--max-tokens 256 --pair 1 $simu $xtra"; R_ALTS=("--pair 1 $simu $xtra") ;;
    sim:wide) R_MIN=200; R_ARGS="$wide"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:base) R_MIN=150 ;;
    sim:s2)   R_MIN=150; R_ARGS="$give $read"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s2a)  R_MIN=150; R_ARGS="$give"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s2b)  R_MIN=150; R_ARGS="$read" ;;
    sim:s2w)  R_MIN=200; R_ARGS="$wide $give $read"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s2aw) R_MIN=200; R_ARGS="$wide $give"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s2bw) R_MIN=200; R_ARGS="$wide $read"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s3)   R_MIN=40; R_INIT="${ZDUO_S3_FROM:-s2}"; R_ARGS="--contrast 1 --c-neg 3 --lr 1e-4 --warmup 100 --eval-minutes 4 --rank-select 600" ;;
    sim:s3l)  R_MIN=120; R_INIT="${ZDUO_S3_FROM:-s2}"
              R_ARGS="--contrast 1 --c-neg 3 --c-drop 0.04 --lr 1e-4 --warmup 100 --eval-minutes 6 --rank-select 600" ;;
    sim:s2l)  R_MIN=120; R_INIT="s2"
              R_ARGS="--contrast 1 --c-neg 3 --c-drop 0.04 --lr 1e-4 --warmup 100 --eval-minutes 6 --rank-select 600" ;;
    sim:s3n)  R_MIN=120; R_INIT="${ZDUO_S3_FROM:-s2}"
              R_ARGS="--contrast 1 --c-neg 8 --c-drop 0.04 --lr 1e-4 --warmup 100 --eval-minutes 6 --rank-select 600" ;;
    sim:s4)   R_MIN=150; R_ARGS="$give --entropy 1"; R_ALTS=("$R_ARGS --batch 64") ;;
    sim:s4l)  R_MIN=120; R_INIT="s4"
              R_ARGS="--contrast 1 --c-neg 3 --c-drop 0.04 --lr 1e-4 --warmup 100 --eval-minutes 6 --rank-select 600" ;;
    sim:s4x)  R_MIN=240; R_INIT="s4"
              R_ARGS="--contrast 1 --c-neg 3 --c-drop 0.04 --lr 1e-4 --warmup 100 --eval-minutes 8 --rank-select 600" ;;
    sim:s3t)  R_MIN=20; R_INIT="${ZDUO_S3_FROM:-s2}"; R_ARGS="--only-inst timstof --lr 1e-4 --warmup 100 --eval-minutes 3" ;;
    sim:iso)  R_MIN=90; R_INIT="${ZDUO_ISO_FROM:-s3}"
              R_ARGS="--contrast 2 --c-reg 0.5 --c-same 1 --c-kinds near,soft,iso,known --c-neg 6 --c-drop 1 --lr 1e-4 --warmup 100 --eval-minutes 6 --rank-select 1500" ;;
    *) return 1 ;;
  esac
  case " $R_ARGS " in *" --sim-share "*) R_SPEC="${ZDUO_E2_FROM:-s2}" ;; esac   # every seed reads the same spectra
  case " $R_ARGS " in *" --sim-extra "*) R_WIDE=1 ;; esac                        # the wider set: a folder of its own
  if [ -n "$seed" ]; then
    [ -n "$R_INIT" ] && R_INIT="${R_INIT}_s$seed"
    R_ARGS="${R_ARGS:+$R_ARGS }--seed $seed"
    for i in "${!R_ALTS[@]}"; do R_ALTS[$i]="${R_ALTS[$i]} --seed $seed"; done
  fi
  if [ -n "$half" ]; then
    [ -n "$R_INIT" ] && R_INIT="${R_INIT}_h$half"
    R_ARGS="${R_ARGS:+$R_ARGS }--without-half $half"
    for i in "${!R_ALTS[@]}"; do R_ALTS[$i]="${R_ALTS[$i]} --without-half $half"; done
  fi
  return 0
}
RECIPES="enc:e1 enc:e1a enc:e1b enc:e2 enc:e2a enc:e2b enc:e2s enc:e3s enc:e3b enc:base_sN sim:wide sim:base_sN sim:s2 sim:s2a sim:s2b sim:s2w sim:s2aw sim:s2bw sim:s3 sim:s3l sim:s2l sim:s3n sim:s3t sim:s4 sim:s4l sim:s4x sim:iso (any name with _sN for the seed N; a simulator's name with _h0 or _h1 for one half of a cross-fit)"
