param(
    [Parameter(Mandatory = $true)]
    [string]$BundleDirectory,
    [string]$SmokeTestWindowTitle,
    [string]$SmokeTestModel = "tts_models/en/vctk/vits",
    [string]$ExpectedSpeaker,
    [string]$SmokeEvidenceReport,
    [switch]$VerifyAutoAdvance,
    [switch]$BlockOcrNetwork,
    [switch]$ElevatedSmokeTest,
    [string]$ReportDirectory = $env:TEMP
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$BundleDirectory = (Resolve-Path $BundleDirectory).Path
$ReportDirectory = (Resolve-Path -LiteralPath $ReportDirectory).Path
$Executable = Join-Path $BundleDirectory "VisualNovelTextToSpeech.exe"
if (-not (Test-Path $Executable -PathType Leaf)) {
    throw "Packaged executable is missing: $Executable"
}
$BundledTesseract = Join-Path $BundleDirectory `
    "_internal\tesseract\tesseract.exe"
$BundledEnglishData = Join-Path $BundleDirectory `
    "_internal\tesseract\tessdata\eng.traineddata"
$BundledEspeak = Get-ChildItem `
    (Join-Path $BundleDirectory "_internal\espeak-ng") `
    -Filter "espeak-ng.exe" -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1
$BundledEspeakData = Get-ChildItem `
    (Join-Path $BundleDirectory "_internal\espeak-ng") `
    -Directory -Filter "espeak-ng-data" -Recurse -ErrorAction SilentlyContinue |
    Select-Object -First 1
if (-not (Test-Path $BundledTesseract -PathType Leaf)) {
    throw "Bundled Tesseract executable is missing."
}
if (-not (Test-Path $BundledEnglishData -PathType Leaf)) {
    throw "Bundled English Tesseract data is missing."
}
if (-not $BundledEspeak -or -not $BundledEspeakData) {
    throw "Bundled eSpeak-NG executable or voice data is missing."
}
foreach ($Name in "LICENSE.md", "Notice") {
    $FishNotice = Join-Path $BundleDirectory "_internal\third-party-licenses\fish-audio\$Name"
    if (-not (Test-Path -LiteralPath $FishNotice -PathType Leaf)) {
        throw "Bundled Fish Audio $Name is missing."
    }
}

function Invoke-BundleProbe {
    param([string]$ReportPath, [string[]]$RequiredChecks, [switch]$Ocr)
    $Arguments = @("--package-self-test")
    if ($Ocr) { $Arguments += "ocr" }
    $Arguments += @("--package-self-test-report", ('"{0}"' -f $ReportPath))
    Remove-Item -LiteralPath $ReportPath -Force -ErrorAction SilentlyContinue
    $SelfTest = Start-Process -FilePath $Executable -ArgumentList $Arguments -Wait -PassThru
    if (-not (Test-Path $ReportPath -PathType Leaf)) {
        throw "The standalone package did not create a self-test report."
    }
    $Report = Get-Content $ReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
    $Report | ConvertTo-Json -Depth 5
    if ($SelfTest.ExitCode -ne 0) {
        $Failures = $Report.checks | Where-Object { $_.status -ne 'ok' } |
            ForEach-Object { "$($_.name) - $($_.message)" }
        throw "The standalone package self-test failed. $($Failures -join ' | ')"
    }
    if ($Report.success -ne $true -or $Report.frozen -ne $true) {
        throw "The self-test did not run successfully from a frozen Python runtime."
    }
    $PythonExecutable = [System.IO.Path]::GetFullPath(
        [string]$Report.python_executable
    )
    if ($PythonExecutable -ne [System.IO.Path]::GetFullPath($Executable)) {
        throw "The self-test used an unexpected Python executable: $PythonExecutable"
    }
    $BundleRoot = [System.IO.Path]::GetFullPath([string]$Report.bundle_root)
    $BundlePrefix = $BundleDirectory.TrimEnd("\") + "\"
    if (-not $BundleRoot.StartsWith(
        $BundlePrefix,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "The embedded Python bundle root is outside the portable directory."
    }
    foreach ($Name in $RequiredChecks) {
        $Check = @($Report.checks | Where-Object { $_.name -eq $Name })
        if ($Check.Count -ne 1 -or $Check[0].status -ne "ok") {
            throw "Required standalone check did not pass: $Name"
        }
    }
}

$RequiredChecks = @(
    "Import PySide6",
    "Import PIL",
    "Import TTS.api",
    "Import TTS.tts.configs.xtts_config",
    "Import pynput",
    "Import pytesseract",
    "Import sounddevice",
    "Import torch",
    "Import torchaudio",
    "Import vntts._windows_crash",
    "Tesseract OCR",
    "Bundled native capture worker",
    "Bundled Rust audio worker",
    "Bundled game-audio decoder",
    "Bundled Tesseract",
    "Bundled eSpeak-NG"
    "Bundled Pocket TTS runtime"
    "Bundled Pocket TTS clean-cache render"
)
$EnvironmentNames = @(
    "USERPROFILE", "APPDATA", "LOCALAPPDATA", "HOME",
    "TRANSFORMERS_OFFLINE", "HF_HUB_OFFLINE",
    "PATH",
    "PYTHONHOME",
    "PYTHONPATH",
    "VIRTUAL_ENV",
    "UV_PROJECT_ENVIRONMENT",
    "TESSDATA_PREFIX",
    "ESPEAK_DATA_PATH"
    "VNTTS_CAPTURE_WORKER"
    "VNTTS_AUDIO_WORKER"
    "VNTTS_PORTAUDIO_LIBRARY"
    "VNTTS_POCKET_TTS_RUNTIME"
    "VNTTS_CHATTERBOX_RUNTIME"
    "VNTTS_MOSS_RUNTIME"
    "VNTTS_QWEN_RUNTIME"
    "VNTTS_MOSS_DELAY_RUNTIME"
    "HF_HOME"
    "HF_HUB_CACHE"
    "HUGGINGFACE_HUB_CACHE"
    "TRANSFORMERS_CACHE"
    "HF_TOKEN"
    "HUGGING_FACE_HUB_TOKEN"
)
$OriginalEnvironment = @{}
foreach ($Name in $EnvironmentNames) {
    $OriginalEnvironment[$Name] = [Environment]::GetEnvironmentVariable(
        $Name,
        "Process"
    )
}
$ProfileRoot = Join-Path $env:TEMP "vntts-ocr-$([guid]::NewGuid().ToString('N'))"
$Rule = $null
try {
    foreach ($Name in $EnvironmentNames) {
        [Environment]::SetEnvironmentVariable($Name, $null, "Process")
    }
    $env:PATH = "$env:SystemRoot\System32;$env:SystemRoot"
    $env:USERPROFILE = $ProfileRoot
    $env:HOME = $ProfileRoot
    $env:LOCALAPPDATA = Join-Path $ProfileRoot "Local"
    $env:APPDATA = Join-Path $ProfileRoot "Roaming"
    $env:HF_HOME = Join-Path $ProfileRoot "hf"
    $env:HF_HUB_OFFLINE = "1"
    $env:TRANSFORMERS_OFFLINE = "1"
    New-Item -ItemType Directory -Path $env:LOCALAPPDATA, $env:APPDATA | Out-Null
    if ($BlockOcrNetwork) {
        # Only the disposable build runner requests the outbound block.
        $Rule = New-NetFirewallRule -DisplayName "VNTTS offline OCR $([guid]::NewGuid())" `
            -Program $Executable -Direction Outbound -Action Block -Profile Any
    }
    Invoke-BundleProbe -ReportPath (Join-Path $ReportDirectory "vntts-ocr-self-test.json") `
        -Ocr -RequiredChecks @("Dialogue OCR", "Caption OCR")
    # The separate clean-cache Pocket render fetches public model weights.
    if ($Rule) {
        $Rule | Remove-NetFirewallRule
        $Rule = $null
    }
    Remove-Item Env:HF_HUB_OFFLINE, Env:TRANSFORMERS_OFFLINE
    Invoke-BundleProbe -ReportPath (Join-Path $ReportDirectory "vntts-package-self-test.json") `
        -RequiredChecks $RequiredChecks
}
finally {
    foreach ($Name in $EnvironmentNames) {
        [Environment]::SetEnvironmentVariable($Name, $OriginalEnvironment[$Name], "Process")
    }
    if ($Rule) { $Rule | Remove-NetFirewallRule }
    if (Test-Path -LiteralPath $ProfileRoot) {
        Remove-Item -LiteralPath $ProfileRoot -Recurse -Force
    }
}
if ($SmokeTestWindowTitle) {
    $SmokeReport = if ($SmokeEvidenceReport) {
        [System.IO.Path]::GetFullPath($SmokeEvidenceReport)
    }
    else {
        Join-Path $env:TEMP "vntts-release-smoke-$([guid]::NewGuid().ToString('N')).json"
    }
    $SmokeArguments = @(
        "--release-smoke-test-report",
        ('"{0}"' -f $SmokeReport),
        "--release-smoke-test-model",
        ('"{0}"' -f $SmokeTestModel),
        "--release-smoke-test-window-title",
        ('"{0}"' -f $SmokeTestWindowTitle)
    )
    if ($ExpectedSpeaker) {
        $SmokeArguments += @(
            "--release-smoke-test-expected-speaker",
            ('"{0}"' -f $ExpectedSpeaker)
        )
    }
    if ($VerifyAutoAdvance) {
        $SmokeArguments += @(
            "--release-smoke-test-auto-advance-expected-text",
            '"Auto advance acknowledged."'
        )
    }
    $SmokeParameters = @{
        FilePath = $Executable
        ArgumentList = $SmokeArguments
        Wait = $true
        PassThru = $true
    }
    if ($ElevatedSmokeTest) {
        $SmokeParameters.Verb = "RunAs"
    }
    $Smoke = Start-Process @SmokeParameters
    if ($Smoke.ExitCode -ne 0) {
        throw "Portable OCR-to-speech smoke test failed."
    }
    if ($VerifyAutoAdvance) {
        if (-not (Test-Path $SmokeReport -PathType Leaf)) {
            throw "Portable auto-advance smoke report is missing."
        }
        $SmokeEvidence = Get-Content $SmokeReport -Raw -Encoding UTF8 | ConvertFrom-Json
        if (
            $SmokeEvidence.auto_advance_dispatched -ne $true -or
            $SmokeEvidence.auto_advance_acknowledged -ne $true -or
            $SmokeEvidence.auto_advance_controller -ne
                "AppController._auto_advance_dialog"
        ) {
            throw "Portable production auto advance was not acknowledged."
        }
    }
    if (-not $SmokeEvidenceReport) {
        Remove-Item $SmokeReport -Force -ErrorAction SilentlyContinue
    }
}
Write-Host "Standalone package self-test passed without development tools on PATH."
