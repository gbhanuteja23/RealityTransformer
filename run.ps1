<#
.SYNOPSIS
    One-command PowerShell launcher for RealityTransformer Studio, World Model training,
    C++ ONNX verification, and native Windows MSVC builds.

.EXAMPLE
    .\run.ps1 studio              # Launch live Jolt Hi-Fi + C++ ONNX Ghost Studio (WSLg NVIDIA GPU)
    .\run.ps1 studio-tejas        # Launch HAL Tejas 6-DOF Airbase Takeoff/Landing + ONNX Pilot & Ghost
    .\run.ps1 studio-replay       # Launch Compute Path-Traced Replay of ghost_trajectory_hifi.json
    .\run.ps1 studio-cornell      # Launch Cornell Box Compute Path Tracer
    .\run.ps1 render-showcase     # Render headless path-traced showcase PPM to build\bin\examples\
    .\run.ps1 train-tejas         # Train HAL Tejas SAC Pilot + Stage 1/2 World Models on RTX 5060 CUDA
    .\run.ps1 train-worldmodel    # Train full Stage 1 + Stage 2 World Models on RTX 5060 CUDA
    .\run.ps1 train-cartpole      # Train CartPole3D World Model on RTX 5060 CUDA
    .\run.ps1 train-rover         # Train RoverPusher3D Nominal + Stage 2 Hi-Fi Residual World Model
    .\run.ps1 verify              # Run prebuilt bench_throughput + rt_infer_verify from build\bin\
    .\run.ps1 build-windows       # Compile native Windows MSVC .exe binaries into build\bin\win64\
#>

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet(
        "help",
        "studio",
        "studio-tejas",
        "studio-replay",
        "studio-cornell",
        "studio-showcase",
        "studio-stage",
        "demo-bridge",
        "render-showcase",
        "train-tejas",
        "train-worldmodel",
        "train-cartpole",
        "train-rover",
        "verify",
        "build-windows"
    )]
    [string]$Command = "help",

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$RepoWin = $PSScriptRoot

function Convert-ToWslPath([string]$WinPath) {
    $full = (Resolve-Path $WinPath).Path
    if ($full -match "^([A-Za-z]):\\(.*)$") {
        $drive = $matches[1].ToLower()
        $rest = $matches[2] -replace "\\", "/"
        return "/mnt/$drive/$rest"
    }
    throw "Unable to convert Windows path to WSL path: $full"
}

if ($Command -eq "build-windows") {
    Write-Host "[Windows MSVC] Configuring and building native Windows binaries..." -ForegroundColor Cyan
    cmake --preset windows-msvc-release
    cmake --build --preset windows-msvc-release

    $WinBinDir = Join-Path $RepoWin "build\bin\win64"
    New-Item -ItemType Directory -Force -Path $WinBinDir | Out-Null

    $BuildRoot = Join-Path $RepoWin "build\windows-msvc-release"
    $Candidates = @(
        "cpp\rt_renderer\RealityTransformer.exe",
        "cpp\rt_sim_core\bench_throughput.exe",
        "cpp\rt_inference\rt_infer_verify.exe"
    )
    foreach ($rel in $Candidates) {
        $src = Join-Path $BuildRoot $rel
        if (Test-Path $src) {
            Copy-Item $src $WinBinDir -Force
        }
    }
    $OrtDll = Join-Path $RepoWin "third_party\onnxruntime\win-x64\onnxruntime.dll"
    if (Test-Path $OrtDll) {
        Copy-Item $OrtDll $WinBinDir -Force
    }
    $DefaultLayout = Join-Path $RepoWin "cpp\rt_renderer\src\editor\studio_layout.ini"
    $WinLayout = Join-Path $WinBinDir "studio_layout.ini"
    if ((Test-Path $DefaultLayout) -and -not (Test-Path $WinLayout)) {
        Copy-Item $DefaultLayout $WinLayout
    }
    $UiFont = Join-Path $RepoWin "cpp\rt_renderer\assets\fonts\Roboto-Medium.ttf"
    if (Test-Path $UiFont) {
        $WinFontDir = Join-Path $WinBinDir "fonts"
        New-Item -ItemType Directory -Force -Path $WinFontDir | Out-Null
        Copy-Item $UiFont $WinFontDir -Force
    }
    $UiIconsDir = Join-Path $RepoWin "cpp\rt_renderer\assets\icons"
    if (Test-Path $UiIconsDir) {
        $WinIconsDir = Join-Path $WinBinDir "icons"
        New-Item -ItemType Directory -Force -Path $WinIconsDir | Out-Null
        Copy-Item (Join-Path $UiIconsDir "*.png") $WinIconsDir -Force
        Copy-Item (Join-Path $UiIconsDir "*.ico") $WinIconsDir -Force
    }
    $UiStagesDir = Join-Path $RepoWin "cpp\rt_renderer\assets\stages"
    if (Test-Path $UiStagesDir) {
        $WinStagesDir = Join-Path $WinBinDir "stages"
        New-Item -ItemType Directory -Force -Path $WinStagesDir | Out-Null
        Copy-Item (Join-Path $UiStagesDir "*.usda") $WinStagesDir -Force
    }

    Write-Host "[Windows MSVC] Native binaries copied to: $WinBinDir" -ForegroundColor Green
    Write-Host "Example launch:" -ForegroundColor Yellow
    Write-Host "  .\build\bin\win64\RealityTransformer.exe --scene worldmodel_live --onnx build\bin\examples\rover_hifi_wm.onnx --regime hifi --mode raster"
    exit 0
}

$RepoWsl = Convert-ToWslPath $RepoWin
$EscapedArgs = ""
if ($ExtraArgs -and $ExtraArgs.Count -gt 0) {
    $EscapedArgs = ($ExtraArgs | ForEach-Object { "'" + ($_ -replace "'", "'\\''") + "'" }) -join " "
}

$BashCmd = "cd '$RepoWsl' && bash scripts/run.sh '$Command' $EscapedArgs"
Write-Host "[RealityTransformer] Running '$Command' via WSL2..." -ForegroundColor Cyan
& wsl.exe -- bash -lc $BashCmd
exit $LASTEXITCODE
