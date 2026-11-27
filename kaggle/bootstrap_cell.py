# First cell of an interactive Kaggle notebook.
# Needs: Settings > Internet ON, and Add-ons > Secrets > GITHUB_TOKEN attached to this notebook.
# Afterwards run a second cell with:
#     %load_ext autoreload
#     %autoreload 2
import os
import pathlib
import subprocess
import sys

from kaggle_secrets import UserSecretsClient

REPO = "UobinoPino/casmi26"  # your private repository
BRANCH = "main"
DEST = pathlib.Path("/tmp/casmi26")  # outside /kaggle/working, so it is never saved as output
GIT_NAME = "Roberto Manea"
GIT_EMAIL = "162191231+UobinoPino@users.noreply.github.com"  # or the noreply address from GitHub > Settings > Emails

# The token stays in an environment variable and reaches git through GIT_ASKPASS:
# it never appears in a URL, in .git/config or in the notebook's saved output.
os.environ["GITHUB_TOKEN"] = UserSecretsClient().get_secret("GITHUB_TOKEN")
askpass = pathlib.Path("/tmp/git-askpass.sh")
askpass.write_text(
    '#!/bin/sh\ncase "$1" in Username*) echo x-access-token ;; *) echo "$GITHUB_TOKEN" ;; esac\n'
)
askpass.chmod(0o700)
os.environ.update(GIT_ASKPASS=str(askpass), GIT_TERMINAL_PROMPT="0")

if (DEST / ".git").exists():
    subprocess.run(["git", "-C", str(DEST), "pull", "--ff-only"], check=True)
else:
    subprocess.run(
        ["git", "clone", "-q", "--branch", BRANCH, f"https://github.com/{REPO}.git", str(DEST)],
        check=True,
    )
subprocess.run(["git", "-C", str(DEST), "config", "user.name", GIT_NAME], check=True)
subprocess.run(["git", "-C", str(DEST), "config", "user.email", GIT_EMAIL], check=True)

# Use Kaggle's preinstalled numpy/pandas/torch; install only what the image lacks.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rdkit==2026.3.3"], check=True)
sys.path.insert(0, str(DEST / "src"))
head = subprocess.run(
    ["git", "-C", str(DEST), "log", "-1", "--oneline"], capture_output=True, text=True, check=True
)
print("Ready:", head.stdout.strip())
