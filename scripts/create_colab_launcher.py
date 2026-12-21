"""Build the Drive-backed Colab variant without changing the local notebook."""
from copy import deepcopy
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FOLDER = "Visiona3D_Colab_Training_2026-12-17"


def main():
    source = ROOT / "notebooks/visiona_joint_training.ipynb"
    notebook = deepcopy(json.loads(source.read_text(encoding="utf-8")))
    helper = (ROOT / "scripts/colab_bundle_setup.py").read_text(encoding="utf-8")
    helper += f'''

UPLOAD_FOLDER = Path("/content/drive/MyDrive/{FOLDER}")
WORKSPACE = prepare_workspace(UPLOAD_FOLDER, Path("/content/Visiona3D"))
os.environ["VISIONA_REPO"] = str(WORKSPACE)
os.environ["VISIONA_DATA"] = str(WORKSPACE / "notebooks" / "Datasets")
os.environ["VISIONA_BASE_WEIGHTS"] = str(WORKSPACE / "weights" / "yolo26n-seg.pt")
os.environ["VISIONA_OUTPUT"] = str(UPLOAD_FOLDER / "runs")
print("Project/data prepared locally:", WORKSPACE)
print("Checkpoints will persist in:", os.environ["VISIONA_OUTPUT"])
'''

    def cell(kind, text):
        value = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            value.update(execution_count=None, outputs=[])
        return value

    introduction = f'''# Visiona3D: Google Drive to Colab training

The required files are in your private Drive folder **{FOLDER}**. Use the same
Google account that owns this folder. No public sharing is required.

1. Choose **Runtime → Change runtime type**, set **Runtime version: 2026.07
   (Python 3.12)** and **T4 GPU** (or another available CUDA GPU). The pinned
   NumPy/OpenCV environment does not support Python 3.13 or newer.
2. Run the next two setup cells. Complete Google's Drive authorization yourself.
   Every archive part is checked before extraction. Data is unpacked onto the
   runtime disk; checkpoints are saved under the Drive folder's `runs` directory.
3. Continue through the project cells. This Colab variant enables dependency
   installation; restart the kernel if needed, then rerun setup. The setup reuses
   the same completed bundle. Do not switch package versions during a resumed run.
4. Enable data preparation and baseline measurement, then the training stages
   one at a time as described below. **Full training is disabled by default.**

All archive parts and `bundle_manifest.json` must have finished uploading before
setup can succeed. A new runtime needs extraction again. The current prototype
is preserved; this notebook does not promote a trained model into it.

Detailed protocol: open `GPU_TRAINING_GUIDE.md` in the same Drive folder.
'''
    notebook["cells"] = [cell("markdown", introduction),
        cell("code", 'from google.colab import drive\ndrive.mount("/content/drive")\n'),
        cell("code", helper)] + notebook["cells"]
    for item in notebook["cells"]:
        if item["cell_type"] == "code":
            code = "".join(item["source"])
            code = code.replace("RUN_INSTALL = False\n", "RUN_INSTALL = True\n")
            compile(code, "colab_launcher_cell", "exec")
            item["source"] = code.splitlines(keepends=True)
            item["outputs"], item["execution_count"] = [], None
    notebook.setdefault("metadata", {})["accelerator"] = "GPU"
    notebook["metadata"]["colab"] = {"name": "Visiona3D_Colab_Training.ipynb", "provenance": []}
    output = ROOT / "notebooks/visiona_colab_training.ipynb"
    output.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
