"""Patch an ms-pred checkout (commit 708148c, the one V16's ICEBERG / GLACIER runners ship) for fine-tuning:
  --init-checkpoint FILE  start ICEBERG's generator (train_gen), intensity model (train_inten) or GLACIER (train_joint)
                          from saved weights ({state_dict} or a Lightning checkpoint) instead of random ones; skipped
                          when the run resumes from its own last.ckpt
  GLACIER also resumes from last.ckpt (save_last), so a run cut by the cluster's 16 h limit continues where it stopped.
  NumPy 2: common/misc_utils.py's MassSpec cast integer arrays with astype(np.integer), which NumPy 2 refuses (predict_gen
  fails); int64 instead.
Idempotent: a file already patched is left alone.  usage: python mspred_patch.py MS_PRED_DIR
"""
import sys
from pathlib import Path

root = Path(sys.argv[1])
MARK = "# casmi26: init-checkpoint"
ARG = ('    parser.add_argument("--test-checkpoint", default="", action="store", type=str)\n',
       '    parser.add_argument("--test-checkpoint", default="", action="store", type=str)\n'
       f'    parser.add_argument("--init-checkpoint", default="", action="store", type=str)  {MARK}\n')
INIT = (f"    if kwargs.get('init_checkpoint') and not Path(str(last_checkpoint)).exists():  {MARK}\n"
        "        _sd = __import__('torch').load(kwargs['init_checkpoint'], map_location='cpu', weights_only=False)\n"
        "        _sd = _sd.get('state_dict', _sd)\n"
        "        _res = model.load_state_dict(_sd, strict=True)\n"
        "        logging.info(f\"initialised from {kwargs['init_checkpoint']}: {_res}\")\n")


def sub(text, old, new, path):
    if text.count(old) != 1:
        raise SystemExit(f"{path}: expected one {old[:60]!r}, found {text.count(old)}")
    return text.replace(old, new)


for rel in ("src/ms_pred/iceberg/train_gen.py", "src/ms_pred/iceberg/train_inten.py"):
    p = root / rel
    t = p.read_text()
    if MARK in t:
        continue
    t = sub(t, *ARG, p)
    anchor = "    ckpt_path = str(last_checkpoint) if last_checkpoint.exists() else None\n"
    t = sub(t, anchor, INIT + anchor, p)
    p.write_text(t)
    print("patched", rel)

p = root / "src/ms_pred/glacier/train_joint.py"
t = p.read_text()
if MARK not in t:
    t = sub(t, *ARG, p)
    t = sub(t, '        filename="best",\n        save_weights_only=False,\n    )\n',
            '        filename="best",\n        save_weights_only=False,\n        save_last=True,\n    )\n', p)
    anchor = '    if not kwargs["test_checkpoint"]:\n        if kwargs["debug_overfit"]:\n            trainer.fit(model, train_loader)\n'
    t = sub(t, anchor, "    last_checkpoint = Path(tb_path) / 'last.ckpt'\n" + INIT +
            "    ckpt_path = str(last_checkpoint) if last_checkpoint.exists() else None\n" + anchor, p)
    t = sub(t, 'tb_logger = pl_loggers.TensorBoardLogger(save_dir, name="")',
            'tb_logger = pl_loggers.TensorBoardLogger(save_dir, name="", version=0)', p)   # a fixed folder: resumable
    t = sub(t, "            trainer.fit(model, train_loader, val_loader)\n",
            "            trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)\n", p)
    if "from pathlib import Path" not in t:
        t = "from pathlib import Path\n" + t
    p.write_text(t)
    print("patched", p.relative_to(root))

p = root / "src/ms_pred/common/misc_utils.py"
t = p.read_text()
NP2 = "# casmi26: numpy 2"
if NP2 not in t:
    t = sub(t, "                    x_np = x_np.astype(np.integer)\n",
            f"                    x_np = x_np.astype(np.int64)  {NP2}\n", p)
    p.write_text(t)
    print("patched", p.relative_to(root))

# GLACIER contrastive fine-tune from a checkpoint: the learning rate given on the command line (the loaded model
# otherwise keeps the one it was first trained with)
p = root / "src/ms_pred/glacier/train_contr_joint.py"
t = p.read_text()
LR = "# casmi26: contrastive lr"
if LR not in t:
    t = sub(t, '        model.upper_limit = kwargs["upper_limit"]\n',
            f'        model.upper_limit = kwargs["upper_limit"]\n        model.lr = kwargs["learning_rate"]  {LR}\n', p)
    p.write_text(t)
    print("patched", p.relative_to(root))
