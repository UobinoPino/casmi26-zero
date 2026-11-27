"""The pipeline rebuilt from zero (27 Nov): every model retrained by us, no code, weights or data of other competitors.

Modules import only our own base modules (casmi26.chem, metric, data, spectra, structures, databases) and public
libraries. One molecule identity (keys), one fold file (folds), every model in two copies: `fold` never sees the panel
or its relatives and is the only one measured offline, `all` trains on everything and goes to Kaggle.
"""
