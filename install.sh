#!/usr/bin/env bash
# Run from the project folder with bash install.sh
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")"

if ! command -v uv >/dev/null 2>&1; then
    echo "Install uv from https://docs.astral.sh/uv/ and open a new terminal." >&2
    exit 1
fi

echo "Setting up the QIS101 workspace in .venv ..."
uv sync --locked

echo "Checking the Jupyter python3 kernel ..."
uv run --no-sync python -c "import ipykernel; from jupyter_client.kernelspec import KernelSpecManager; KernelSpecManager().get_kernel_spec('python3')"

# Skip Git settings for a copy downloaded as a ZIP file
if [ -e .git ]; then
    git config --local core.hooksPath githooks
    git config --local filter.nbclean.clean 'uv run --quiet --no-project python nb_clean.py'
fi

# On macOS the app can include the CLI even when it is missing from PATH
code_command=code
if ! command -v code >/dev/null 2>&1 && [ "$(uname -s)" = Darwin ]; then
    for folder in /Applications "$HOME/Applications"; do
        candidate="$folder/Visual Studio Code.app/Contents/Resources/app/bin/code"
        if [ -x "$candidate" ]; then
            code_command="$candidate"
            break
        fi
    done
fi
if ! command -v "$code_command" >/dev/null 2>&1; then
    echo "Install VS Code and add code to PATH, then rerun this script in a new terminal." >&2
    exit 1
fi

extensions=(
    ms-python.python
    ms-python.vscode-pylance
    ms-python.debugpy
    ms-toolsai.jupyter
    ms-toolsai.jupyter-renderers
    charliermarsh.ruff
    streetsidesoftware.code-spell-checker
)

echo "Checking VS Code extensions ..."
installed=$("$code_command" --list-extensions)
failed=()
for extension in "${extensions[@]}"; do
    if grep -Fxiq "$extension" <<< "$installed"; then
        continue
    fi
    "$code_command" --install-extension "$extension" --force || failed+=("$extension")
done
if [ "${#failed[@]}" -gt 0 ]; then
    echo "Could not install ${failed[*]}. Check your connection and rerun this script." >&2
    exit 1
fi

echo "Open qis101.code-workspace in VS Code."
echo "Select the Python interpreter in .venv for this course."
