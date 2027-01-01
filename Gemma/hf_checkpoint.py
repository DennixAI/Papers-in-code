"""Checkpoint storage on Hugging Face: the only copy that survives a lost Kaggle or Colab session.

The token is never written in code. It is read from (first found wins): the HF_TOKEN env var,
a Colab secret named HF_TOKEN, a Kaggle secret named HF_TOKEN, or a file named hf_token in an
attached private Kaggle dataset.
"""
import glob
import os
import shutil
import time
from pathlib import Path


def find_hf_token():
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN") or ""
        except Exception:
            pass
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient
            token = UserSecretsClient().get_secret("HF_TOKEN") or ""
        except Exception:
            pass
    if not token:
        for token_file in sorted(glob.glob("/kaggle/input/**/hf_token", recursive=True)):
            token = Path(token_file).read_text().strip()
            break
    return token


class HFCheckpointStore:
    """Uploads every file of a checkpoint in one commit, so the remote copy is never half-written."""

    def __init__(self, repo_name, folder, token=None):
        from huggingface_hub import HfApi

        token = token or find_hf_token()
        if not token:
            raise RuntimeError("No Hugging Face token found: training without checkpoint uploads is not allowed.")
        self.token = token
        self.api = HfApi(token=token)
        if "/" not in repo_name:
            repo_name = f"{self.api.whoami()['name']}/{repo_name}"
        self.repo = repo_name
        self.folder = folder.strip("/")
        # New repositories are private; exist_ok keeps an existing repository's visibility.
        self.api.create_repo(repo_id=self.repo, repo_type="model", private=True, exist_ok=True)
        self.consecutive_failures = 0

    def describe(self):
        return f"{self.repo}/{self.folder}"

    def remote(self, name):
        return f"{self.folder}/{name}"

    def download(self, name, local_dir):
        from huggingface_hub import hf_hub_download

        if not self.api.file_exists(self.repo, self.remote(name), repo_type="model"):
            return None
        return Path(hf_hub_download(self.repo, self.remote(name), token=self.token,
                                    force_download=True, local_dir=str(local_dir)))

    def upload(self, files, message, attempts=3, max_consecutive_failures=3):
        """files maps remote name -> local path. Stops training after repeated failures."""
        from huggingface_hub import CommitOperationAdd

        operations = [CommitOperationAdd(path_in_repo=self.remote(name), path_or_fileobj=str(path))
                      for name, path in files.items()]
        for attempt in range(attempts):
            try:
                self.api.create_commit(repo_id=self.repo, repo_type="model",
                                       operations=operations, commit_message=message)
                self.consecutive_failures = 0
                print(f"Uploaded to {self.describe()}: {message}", flush=True)
                return True
            except Exception as exc:
                print(f"Upload attempt {attempt + 1}/{attempts} failed: {exc}", flush=True)
                if attempt + 1 < attempts:
                    time.sleep(15 * (attempt + 1))
        self.consecutive_failures += 1
        print("Upload failed; the previous remote checkpoint remains available.", flush=True)
        if self.consecutive_failures >= max_consecutive_failures:
            raise RuntimeError("Checkpoint uploads keep failing; stopping rather than training unprotected.")
        return False


class LocalCheckpointStore:
    """Same interface backed by a local folder. Only for smoke tests on a laptop."""

    def __init__(self, root, folder):
        self.root = Path(root) / folder
        self.root.mkdir(parents=True, exist_ok=True)
        print("WARNING: local checkpoint store; a lost machine loses the run.", flush=True)

    def describe(self):
        return str(self.root)

    def download(self, name, local_dir):
        source = self.root / name
        if not source.exists():
            return None
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        return Path(shutil.copy(source, Path(local_dir) / name))

    def upload(self, files, message, **_):
        for name, path in files.items():
            shutil.copy(path, self.root / name)
        print(f"Saved to {self.describe()}: {message}", flush=True)
        return True
