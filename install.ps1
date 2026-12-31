# Run from PowerShell with powershell -ExecutionPolicy Bypass -File .\install.ps1
$ErrorActionPreference = 'Stop'
Push-Location -LiteralPath $PSScriptRoot
try {
    if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
        throw 'Install uv with winget install --id astral-sh.uv -e, then open a new terminal.'
    }

    Write-Host 'Setting up the QIS101 workspace in .venv ...'
    uv sync --locked
    if ($LASTEXITCODE -ne 0) { throw 'uv could not sync the course environment.' }

    Write-Host 'Checking the Jupyter python3 kernel ...'
    uv run --no-sync python -c "import ipykernel; from jupyter_client.kernelspec import KernelSpecManager; KernelSpecManager().get_kernel_spec('python3')"
    if ($LASTEXITCODE -ne 0) { throw 'Jupyter could not find the Python kernel.' }

    # Skip Git settings for a copy downloaded as a ZIP file
    if (Test-Path -LiteralPath '.git') {
        git config --local core.hooksPath githooks
        if ($LASTEXITCODE -ne 0) { throw 'Could not register the Git hooks.' }
        git config --local filter.nbclean.clean 'uv run --quiet --no-project python nb_clean.py'
        if ($LASTEXITCODE -ne 0) { throw 'Could not register the notebook filter.' }
    }

    if (-not (Get-Command code -ErrorAction SilentlyContinue)) {
        throw 'Install VS Code and add code to PATH, then rerun this script in a new terminal.'
    }

    $extensions = @(
        'ms-python.python'
        'ms-python.vscode-pylance'
        'ms-python.debugpy'
        'ms-toolsai.jupyter'
        'ms-toolsai.jupyter-renderers'
        'charliermarsh.ruff'
        'streetsidesoftware.code-spell-checker'
    )

    Write-Host 'Checking VS Code extensions ...'
    $installed = @(code --list-extensions)
    if ($LASTEXITCODE -ne 0) { throw 'Could not list the installed VS Code extensions.' }
    $failed = @()
    foreach ($extension in $extensions) {
        if ($installed -contains $extension) { continue }
        code --install-extension $extension --force
        if ($LASTEXITCODE -ne 0) { $failed += $extension }
    }
    if ($failed.Count -gt 0) {
        throw "Could not install $($failed -join ', '). Check your connection and rerun this script."
    }

    Write-Host 'Open the workspace with code qis101.code-workspace'
    Write-Host 'Select the Python interpreter in .venv for this course.'
}
finally {
    Pop-Location
}
