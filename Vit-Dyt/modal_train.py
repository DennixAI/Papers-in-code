"""Run dyt_cifar10.ipynb unchanged on a Modal GPU, one container per experiment.

The notebook does all checkpointing itself: it resumes from the experiment's Hugging Face
folder if a checkpoint exists and uploads a full checkpoint every five epochs. If Modal
restarts a container (worker failure, preemption), the notebook re-runs from the top and
resumes from the last uploaded checkpoint.

Setup (once):
    modal secret create vit-dyt-hf --from-dotenv <file with HF_TOKEN=...>
    modal volume create vit-dyt-data
    modal volume put vit-dyt-data cifar-10-python.tar.gz /cifar-10-python.tar.gz

Launch (detached, survives closing the terminal):
    modal deploy modal_train.py
    python modal_train.py conv_stem_v1

The experiment name selects the Hugging Face checkpoint folder. A name with no checkpoint
starts a fresh run; an existing one resumes, provided its saved config matches the notebook.
"""
import json
import sys
from pathlib import Path

import modal

APP_NAME = "vit-dyt-cifar10"
NOTEBOOK = "dyt_cifar10.ipynb"
DEFAULT_EXPERIMENT_LINE = 'EXPERIMENT = "conv_stem_v1"'

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.16.0", "torchvision==0.29.2", "numpy", "pillow", "matplotlib",
                 "huggingface_hub", "papermill", "ipykernel")
    .run_commands("python -m ipykernel install --user --name python3")
    .add_local_file(Path(__file__).with_name(NOTEBOOK), f"/root/{NOTEBOOK}")
)
data = modal.Volume.from_name("vit-dyt-data")
runs = modal.Volume.from_name("vit-dyt-runs", create_if_missing=True)
app = modal.App(APP_NAME, image=image)


# A list is tried in order, so a shortage of one GPU type cannot leave the runs queued forever.
@app.function(gpu=["A10G", "L40S", "T4"], cpu=4, memory=16384, timeout=24 * 3600,
              secrets=[modal.Secret.from_name("vit-dyt-hf")],
              volumes={"/data": data, "/runs": runs},
              retries=modal.Retries(max_retries=3, initial_delay=30.0))
def train(experiment: str):
    import shutil
    import papermill

    work = Path(f"/work/{experiment}")
    (work / "data").mkdir(parents=True, exist_ok=True)
    archive = work / "data" / "cifar-10-python.tar.gz"
    if not archive.exists():
        shutil.copy("/data/cifar-10-python.tar.gz", archive)

    nb = json.loads(Path(f"/root/{NOTEBOOK}").read_text())
    matches = [cell for cell in nb["cells"]
               if DEFAULT_EXPERIMENT_LINE in "".join(cell["source"])]
    if len(matches) != 1:
        raise RuntimeError("Could not find exactly one EXPERIMENT line in the notebook.")
    source = "".join(matches[0]["source"])
    matches[0]["source"] = source.replace(
        DEFAULT_EXPERIMENT_LINE, f'EXPERIMENT = "{experiment}"').splitlines(keepends=True)
    prepared = work / f"{experiment}.ipynb"
    prepared.write_text(json.dumps(nb))

    out_dir = Path("/runs") / experiment
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        papermill.execute_notebook(str(prepared), str(out_dir / "executed.ipynb"), cwd=str(work),
                                   kernel_name="python3", log_output=True, progress_bar=False,
                                   request_save_on_cell_execute=True)
    finally:
        runs.commit()


if __name__ == "__main__":
    experiments = sys.argv[1:]
    if not experiments:
        sys.exit("usage: python modal_train.py <experiment> [<experiment> ...]")
    fn = modal.Function.from_name(APP_NAME, "train")
    for name in experiments:
        call = fn.spawn(name)
        print(f"{name}: spawned function call {call.object_id}")
