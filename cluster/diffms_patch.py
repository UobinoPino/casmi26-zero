"""Patch a DiffMS checkout (commit 6d62bbe) so the released end-to-end weights (Zenodo 23542112: plain state dicts, not
Lightning checkpoints, so general.test_only cannot open them) can be tested without training:
  general.test_only=weights   build the model from the command-line config, load general.load_weights, run the test
                               set only (no fit)
and so a weight file that does not fit the model stops the run; DIFFMS_NO_TEST=1 skips the test after training
(we test separately at a chosen sample count); (load_weights loads with strict=False and only logs
the missing keys: a silent mismatch would test a half-random model).
Idempotent.  usage: python diffms_patch.py DIFFMS_DIR
"""
import sys
from pathlib import Path

MARK = "# casmi26: test weights"
p = Path(sys.argv[1]) / "src" / "spec2mol_main.py"
t = p.read_text()


def sub(text, old, new):
    if text.count(old) != 1:
        raise SystemExit(f"{p}: expected one {old[:70]!r}, found {text.count(old)}")
    return text.replace(old, new)


if MARK not in t:
    t = sub(t, "    if cfg.general.test_only:\n        # When testing, previous configuration is fully loaded\n",
            f"    if cfg.general.test_only and cfg.general.test_only != 'weights':  {MARK}\n        # When testing, previous configuration is fully loaded\n")
    t = sub(t, "        trainer.test(model, datamodule=datamodule, ckpt_path=cfg.general.test_only)\n",
            "        trainer.test(model, datamodule=datamodule, ckpt_path=None if cfg.general.test_only == 'weights' else cfg.general.test_only)\n")
    t = sub(t, "    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)\n",
            "    missing_keys, unexpected_keys = model.load_state_dict(filtered_state_dict, strict=False)\n"
            f"    print(f'WEIGHTS {{path}}: {{len(filtered_state_dict)}} loaded, {{len(missing_keys)}} missing, {{len(state_dict) - len(filtered_state_dict)}} not in the model', flush=True)  {MARK}\n"
            f"    if missing_keys: raise SystemExit(f'weights do not fit the model: missing {{missing_keys[:20]}}')  {MARK}\n")
    p.write_text(t)
    print("patched", p)

MARK2 = "# casmi26: no test after fit"
t = p.read_text()
if MARK2 not in t:
    t = sub(t, "        if cfg.general.name not in ['debug', 'test']:\n",
            f"        if cfg.general.name not in ['debug', 'test'] and not os.environ.get('DIFFMS_NO_TEST'):  {MARK2}\n")
    p.write_text(t)
    print("patched", p, "(DIFFMS_NO_TEST)")
