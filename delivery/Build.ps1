param(
    [ValidateSet('cpu','cuda118')] [string] $Variant = 'cpu',
    [string] $Output = 'output\windows'
)

$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$Output = [System.IO.Path]::GetFullPath($Output)
$Work = Join-Path $Output ("build-" + $Variant)
$Venv = Join-Path $Work 'venv'
$Dist = Join-Path $Work 'dist'
$Packages = Join-Path $Work 'wheels'
$Bundle = Join-Path $Dist 'SABG'
$Dependencies = if ($Variant -eq 'cpu') { 'cpu' } else { 'cu118' }
$ArchiveVariant = if ($Variant -eq 'cpu') { 'CPU' } else { 'CUDA11.8' }
$BuildLog = Join-Path $Output ("build-" + $Variant + ".log")

function Invoke-CheckedCommand {
    param([string] $Executable, [string[]] $Arguments)
    & $Executable @Arguments 2>&1 | Tee-Object -FilePath $BuildLog -Append | Out-Host
    if ($LASTEXITCODE -ne 0) {
        if ($env:GITHUB_ACTIONS -eq 'true') {
            $Tail = (Get-Content -Tail 85 $BuildLog) -join "`n"
            $Tail = $Tail -replace 'https?://[^\s]+\?[^\s]+', '[URL]'
            $Tail = $Tail.Replace('%','%25').Replace("`r",'%0D').Replace("`n",'%0A')
            Write-Host "::error title=SABG $Variant command failed::$Tail"
        }
        throw "$Executable exited with code $LASTEXITCODE"
    }
}

if (Test-Path $Work) {
    throw "Choose a fresh output directory. This build directory exists: $Work"
}
New-Item -ItemType Directory -Force $Work, $Packages | Out-Null
Invoke-CheckedCommand 'python' @('-c', "import struct,sys; assert sys.platform=='win32' and sys.version_info[:2]==(3,12) and struct.calcsize('P')==8, 'Use Windows x64 Python 3.12'")
Invoke-CheckedCommand 'python' @('-m', 'venv', $Venv)
$Python = Join-Path $Venv 'Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'

Invoke-CheckedCommand $Python @(
    '-m', 'pip', 'install', '--no-cache-dir', '--no-deps', '--index-url',
    "https://download.pytorch.org/whl/$Dependencies",
    "torch==2.7.0+$Dependencies", "torchvision==0.22.0+$Dependencies"
)
Invoke-CheckedCommand $Python @(
    '-m', 'pip', 'install', '--no-cache-dir', '.[gui]', 'PySide6-Essentials==6.12.1',
    'pyinstaller==6.22.3', 'pyinstaller-hooks-contrib==2026.11'
)
Invoke-CheckedCommand $Python @('-m', 'pip', 'check')
Invoke-CheckedCommand $Python @('-m', 'unittest', 'discover', '-v')
Invoke-CheckedCommand $Python @('-m', 'pip', 'wheel', '--no-cache-dir', '--no-deps', '--wheel-dir', $Packages, '.')
Invoke-CheckedCommand $Python @('-m', 'pip', 'download', '--no-cache-dir', '--no-deps', '--only-binary=:all:', '--dest', $Packages, 'uv==0.10.12')
$Wheel = (Get-ChildItem (Join-Path $Packages 'sabg_analysis-*.whl') | Select-Object -First 1).FullName
$UvWheel = (Get-ChildItem (Join-Path $Packages 'uv-*.whl') | Select-Object -First 1).FullName
$ModelRevision = & $Python -c 'from delivery.launcher import MODEL_REVISION; print(MODEL_REVISION)'

Invoke-CheckedCommand $Python @(
    '-m', 'PyInstaller', '--noconfirm', '--onedir', '--windowed', '--name', 'SABG',
    '--distpath', $Dist, '--workpath', (Join-Path $Work 'pyinstaller'), '--specpath', $Work,
    '--collect-binaries', 'torchvision', '--copy-metadata', 'sabg-analysis',
    '--hidden-import', 'matplotlib.backends.backend_qtagg', 'delivery\launcher.py'
)
Invoke-CheckedCommand $Python @(
    'delivery\assemble.py', 'stage', $Bundle, '--variant', $Variant,
    '--wheel', $Wheel, '--uv-wheel', $UvWheel, '--model-revision', $ModelRevision
)
Invoke-CheckedCommand $Python @(
    '-c', "from huggingface_hub import hf_hub_download; hf_hub_download('Neki419/sabg', 'maskrcnn_weights.pth', revision='$ModelRevision')"
)
$env:HF_HUB_OFFLINE = '1'
$Report = Join-Path $Output ("verify-" + $Variant + ".json")
$App = Join-Path $Bundle 'SABG.exe'
$Check = Start-Process -FilePath $App -ArgumentList @('--verify', 'cpu', '--report', "`"$Report`"") -PassThru -Wait
if (Test-Path $Report) {
    Get-Content -Raw -Encoding utf8 $Report | Write-Output
} else {
    throw "The executable exited without writing its verification report (code $($Check.ExitCode))."
}
if ($Check.ExitCode -ne 0) {
    if ($env:GITHUB_ACTIONS -eq 'true') {
        $Failure = Get-Content -Raw -Encoding utf8 $Report | ConvertFrom-Json
        $Details = "$($Failure.error)`n$($Failure.traceback)"
        $Details = $Details.Replace('%','%25').Replace("`r",'%0D').Replace("`n",'%0A')
        Write-Host "::error title=SABG demo check::$Details"
    }
    throw "The executable failed the demo check (code $($Check.ExitCode))."
}
if ($Variant -eq 'cpu') {
    Invoke-CheckedCommand (Join-Path $PSScriptRoot 'Check-Notebooks.cmd') @($Bundle)
}

# Release the build environment before compressing the CUDA distribution.
Remove-Item -Recurse -Force -LiteralPath $Venv, (Join-Path $Work 'pyinstaller')
$Archive = Join-Path $Output "SABG-Windows-x64-$ArchiveVariant.zip"
Invoke-CheckedCommand 'python' @('delivery\assemble.py', 'archive', $Bundle, $Archive)
Write-Output ("Archive: " + $Archive)
