# Foundations of Quantum Information Science (QIS101)

## Using VS Code, JupyterLab, and IBM Qiskit

[QIS101 Slides](https://brookhavenlab.sharepoint.com/:f:/s/QIS101/IgBODKjMlnDCSLFAF7FVrMxLASDbYGwVHOfwfGlg_8bEIX4?e=HaMC2H)

## Setup

Install [Git](https://git-scm.com/downloads), [VS Code](https://code.visualstudio.com/)
and [uv](https://docs.astral.sh/uv/). Open a terminal and run the commands for
your operating system. If you already have a clone, open its folder and run
only the last command.

### Windows (PowerShell)

```powershell
git clone https://github.com/dbiersach/qis101.git
cd qis101
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

The execution policy applies only to this PowerShell session.

### macOS and Linux (Bash)

```bash
git clone https://github.com/dbiersach/qis101.git
cd qis101
bash install.sh
```

On macOS, the installer also looks for VS Code in `/Applications` and
`~/Applications` if the `code` command is missing from your path.

### What the installer does

- Uses `uv sync --locked` to create or update `.venv` with Python 3.13 and
  the packages in `uv.lock`. uv downloads Python if needed.
- Checks that Jupyter can find the `python3` kernel.
- Registers the Git hooks and the notebook filter in this clone. The filter
  removes the interpreter version and execution timestamps from staged notebooks.
- Checks for Python, Pylance, Python Debugger, Jupyter, Jupyter Notebook
  Renderers, Ruff and Code Spell Checker in VS Code and installs any that
  are missing.

You can rerun the same script after pulling changes. To install only the
Python environment, run `uv sync --locked` in the project folder.

### Try the course workspace

Open [qis101.code-workspace](qis101.code-workspace) in VS Code.
Open [welcome.ipynb](Session%2002%20-%20Installing%20Courseware/welcome.ipynb),
select the Python kernel in `.venv` and choose **Run All**. The notebook
plots a heart. The course environment includes Qiskit and Qiskit Aer.

See [the notebook tools guide](nb_check%20vs%20nb_clean.md) for details
about the pre-commit checks and the Git filter.

### Linux graphics

The PySide6 wheels in `uv.lock` require glibc 2.34 or later on x86-64 and
glibc 2.39 or later on ARM64. Run `ldd --version` to check your version.
If Qt reports that it cannot load the `xcb` platform plugin on Ubuntu or
Linux Mint, install the cursor library with the following command.

```sh
sudo apt install libxcb-cursor0
```
