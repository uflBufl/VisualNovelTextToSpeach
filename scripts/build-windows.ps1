param(
    [string]$TesseractDirectory,
    [string]$EspeakDirectory,
    [switch]$SkipTests,
    [switch]$Sign,
    [switch]$RequireSignature
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

if ($env:OS -ne "Windows_NT") {
    throw "The Windows bundle must be built on Windows."
}
if ($env:PROCESSOR_ARCHITECTURE -ne "AMD64") {
    throw "Only 64-bit Windows builds are currently supported."
}
$SigningConfigured = [bool](
    $env:VNTTS_SIGNING_CERTIFICATE_PATH -or
    $env:VNTTS_SIGNING_CERTIFICATE_THUMBPRINT
)
if ($RequireSignature -and -not $SigningConfigured) {
    throw "A signed release requires an Authenticode certificate."
}

$ProjectRoot = Split-Path -Parent $PSScriptRoot
if (-not $TesseractDirectory) {
    $TesseractCommand = Get-Command "tesseract.exe" -ErrorAction SilentlyContinue
    $TesseractCandidates = @(
        $(if ($TesseractCommand) { Split-Path -Parent $TesseractCommand.Source }),
        (Join-Path $env:ProgramFiles "Tesseract-OCR"),
        (Join-Path ${env:ProgramFiles(x86)} "Tesseract-OCR")
    ) | Where-Object {
        $_ -and
        (Test-Path (Join-Path $_ "tesseract.exe") -PathType Leaf) -and
        (Test-Path (Join-Path $_ "tessdata\eng.traineddata") -PathType Leaf)
    }
    $TesseractDirectory = $TesseractCandidates | Select-Object -First 1
}
if (-not $TesseractDirectory) {
    throw "Tesseract with English language data was not found."
}
$TesseractDirectory = (Resolve-Path $TesseractDirectory).Path
$TesseractExecutable = Join-Path $TesseractDirectory "tesseract.exe"
$EnglishLanguageData = Join-Path $TesseractDirectory "tessdata\eng.traineddata"
if (-not (Test-Path $TesseractExecutable -PathType Leaf)) {
    throw "Tesseract executable is missing: $TesseractExecutable"
}
if (-not (Test-Path $EnglishLanguageData -PathType Leaf)) {
    throw "English language data is missing: $EnglishLanguageData"
}
if (-not $EspeakDirectory) {
    $EspeakCommand = Get-Command "espeak-ng.exe" -ErrorAction SilentlyContinue
    $EspeakCandidates = @(
        $(if ($EspeakCommand) { Split-Path -Parent $EspeakCommand.Source }),
        (Join-Path $env:ProgramFiles "eSpeak NG"),
        (Join-Path ${env:ProgramFiles(x86)} "eSpeak NG")
    ) | Where-Object { $_ -and (Test-Path $_ -PathType Container) }
    $EspeakDirectory = $EspeakCandidates | Select-Object -First 1
}
if (-not $EspeakDirectory) {
    throw "eSpeak-NG installation was not found."
}
$EspeakDirectory = (Resolve-Path $EspeakDirectory).Path
$EspeakExecutable = Get-ChildItem $EspeakDirectory -Filter "espeak-ng.exe" `
    -Recurse | Select-Object -First 1
$EspeakData = Get-ChildItem $EspeakDirectory -Directory `
    -Filter "espeak-ng-data" -Recurse | Select-Object -First 1
if (-not $EspeakExecutable) {
    throw "eSpeak-NG executable is missing under: $EspeakDirectory"
}
if (-not $EspeakData) {
    throw "eSpeak-NG voice data is missing under: $EspeakDirectory"
}

Push-Location $ProjectRoot
try {
    uv sync --group dev --frozen
    if ($LASTEXITCODE -ne 0) {
        throw "uv sync failed."
    }
    if (-not $SkipTests) {
        uv run --frozen python -m unittest discover -s tests
        if ($LASTEXITCODE -ne 0) {
            throw "Tests failed."
        }
    }

    & (Join-Path $PSScriptRoot "build-windows-capture.ps1")
    $AudioRoot = Join-Path $ProjectRoot "native\audio-worker"
    $AudioManifest = Join-Path $AudioRoot "Cargo.toml"
    $AudioTarget = Join-Path $AudioRoot "target"
    cargo test --locked --manifest-path $AudioManifest --target-dir $AudioTarget
    if ($LASTEXITCODE -ne 0) { throw "Windows audio worker tests failed." }
    cargo build --locked --release --target x86_64-pc-windows-msvc `
        --manifest-path $AudioManifest --target-dir $AudioTarget
    if ($LASTEXITCODE -ne 0) { throw "Windows audio worker build failed." }

    $env:VNTTS_TESSERACT_DIR = $TesseractDirectory
    $env:VNTTS_ESPEAK_DIR = $EspeakDirectory
    $WorkPath = Join-Path $ProjectRoot "build\windows\pyinstaller"
    $DistPath = Join-Path $ProjectRoot "dist\windows"
    $SpeechRuntimesPath = Join-Path $ProjectRoot `
        "build\windows\speech-runtimes"
    uv run --frozen python -m vntts.release_runtime $SpeechRuntimesPath
    if ($LASTEXITCODE -ne 0) {
        throw "Pocket speech runtime staging failed."
    }
    uv run --frozen python -m vntts.release_runtime $SpeechRuntimesPath `
        --backend qwen-tts --python-version 3.14 --append
    if ($LASTEXITCODE -ne 0) {
        throw "Qwen speech runtime staging failed."
    }
    $env:VNTTS_SPEECH_RUNTIMES_DIR = $SpeechRuntimesPath
    $env:VNTTS_VGMSTREAM_DIR = Join-Path $ProjectRoot "build\windows\vgmstream"
    if (Test-Path -LiteralPath $env:VNTTS_VGMSTREAM_DIR) {
        Remove-Item -LiteralPath $env:VNTTS_VGMSTREAM_DIR -Recurse -Force
    }
    uv run --frozen python -m vntts.game_audio_decoder $env:VNTTS_VGMSTREAM_DIR
    if ($LASTEXITCODE -ne 0) {
        throw "Game-audio decoder staging failed."
    }
    uv run --frozen pyinstaller --noconfirm --clean `
        --workpath $WorkPath `
        --distpath $DistPath `
        "packaging\windows\vntts.spec"
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller failed."
    }

    $Executable = Join-Path $DistPath `
        "VisualNovelTextToSpeech\VisualNovelTextToSpeech.exe"
    if ($Sign -or $RequireSignature) {
        & (Join-Path $PSScriptRoot "sign-windows.ps1") -Files @(
            (Join-Path $DistPath "VisualNovelTextToSpeech\_internal\native-capture\vntts-capture-worker.exe"),
            (Join-Path $DistPath "VisualNovelTextToSpeech\_internal\native-audio\vntts-audio-worker.exe"),
            $Executable
        )
    }
    $ReportPath = Join-Path $ProjectRoot "build\windows\package-self-test.json"
    Remove-Item -LiteralPath $ReportPath -Force -ErrorAction SilentlyContinue
    $SelfTest = Start-Process -FilePath $Executable `
        -ArgumentList @(
            "--package-self-test",
            "--package-self-test-report",
            ('"{0}"' -f $ReportPath)
        ) `
        -Wait `
        -PassThru
    if ($SelfTest.ExitCode -ne 0) {
        if (Test-Path $ReportPath) {
            $Report = Get-Content $ReportPath -Raw -Encoding UTF8 | ConvertFrom-Json
            $Failures = $Report.checks | Where-Object { $_.status -ne 'ok' } |
                ForEach-Object { "$($_.name) - $($_.message)" }
            throw "The packaged application self-test failed. $($Failures -join ' | ')"
        }
        throw "Package self-test exited with code $($SelfTest.ExitCode) without a report."
    }
    $PublishedReport = Join-Path $ProjectRoot `
        "dist\VisualNovelTextToSpeech-windows-x64-self-test.json"
    Copy-Item $ReportPath $PublishedReport -Force

    $Archive = Join-Path $ProjectRoot `
        "dist\VisualNovelTextToSpeech-windows-x64.zip"
    # Stream the runtime DLLs and include hidden package metadata in the ZIP.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    if (Test-Path -LiteralPath $Archive) { Remove-Item -LiteralPath $Archive }
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        (Join-Path $DistPath "VisualNovelTextToSpeech"), $Archive,
        [System.IO.Compression.CompressionLevel]::Fastest, $true
    )
    $ChecksumPath = "$Archive.sha256"
    $Checksum = (Get-FileHash $Archive -Algorithm SHA256).Hash.ToLowerInvariant()
    Set-Content -Path $ChecksumPath `
        -Value "$Checksum  $([System.IO.Path]::GetFileName($Archive))"
    Write-Host "Windows bundle: $Archive"
    Write-Host "SHA256 checksum: $ChecksumPath"
    Write-Host "Self-test report: $ReportPath"
}
finally {
    Pop-Location
}
