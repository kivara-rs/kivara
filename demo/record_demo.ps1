<#
.SYNOPSIS
    Record a reproducible Kivara terminal demo (PowerShell 5.1+).

.DESCRIPTION
    Generates the offline demo corpus, executes each non-interactive CLI
    command with real output, and writes three artifacts:

      demo/demo.cast        asciinema v2 cast (portable, replayable)
      demo/transcript.txt   plain-text transcript
      demo/demo.gif         animated GIF, only if `agg` is installed

    The cast is real: command text is recorded as input events and the actual
    CLI stdout/stderr as output events, with gentle pacing for readability.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File demo/record_demo.ps1

.EXAMPLE
    .\demo\record_demo.ps1 -Binary .\target\release\kivara.exe -Fast

.NOTES
    To render the GIF, install `agg` (https://github.com/asciinema/agg) and
    re-run this script, or run: agg demo/demo.cast demo/demo.gif
    No network or API key is required for the demo itself.
#>
[CmdletBinding()]
param(
    [string]$Binary = '',
    [string]$WorkDir = (Split-Path -Parent $PSScriptRoot),
    [string]$OutputDir = (Join-Path $PSScriptRoot ''),
    [int]$Width = 100,
    [int]$Height = 30,
    [switch]$Fast,
    [switch]$KeepArtifacts
)

$ErrorActionPreference = 'Stop'
$OutputDir = [IO.Path]::GetFullPath($OutputDir)
if (-not (Test-Path -Path $OutputDir)) { New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null }

function Write-Log { param([string]$Message) Write-Host "[kivara-demo] $Message" }
function Fail { param([string]$Message) Write-Error "[kivara-demo] error: $Message"; exit 1 }

# --- locate tools -----------------------------------------------------------
if (-not $Binary) {
    $exe = Join-Path $WorkDir 'target\release\kivara.exe'
    $dbg = Join-Path $WorkDir 'target\debug\kivara.exe'
    if (Test-Path -Path $exe) { $Binary = $exe }
    elseif (Test-Path -Path $dbg) { $Binary = $dbg }
    else {
        $found = Get-Command kivara -ErrorAction SilentlyContinue
        if ($found) { $Binary = $found.Source } else { Fail 'kivara binary not found; pass -Binary or run cargo build -p kivara-cli' }
    }
}
if (-not (Test-Path -Path $Binary)) {
    $onPath = Get-Command $Binary -ErrorAction SilentlyContinue
    if ($onPath) { $Binary = $onPath.Source } else { Fail "binary not found: $Binary" }
}

$python = $null
foreach ($candidate in @('python', 'py', 'python3')) {
    $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
    if ($cmd) { $python = $cmd.Source; break }
}
if (-not $python) { Fail 'Python 3 is required to generate the demo corpus' }

# --- generate corpus --------------------------------------------------------
Write-Log 'generating demo corpus...'
& $python (Join-Path $PSScriptRoot 'generate_demo.py') --work-dir $WorkDir
if ($LASTEXITCODE -ne 0) { Fail 'corpus generation failed' }

$env:KIVARA_EMBEDDER = 'hashing'
$bundle = Join-Path $WorkDir 'demo.kiv'
$corpus = Join-Path $WorkDir 'demo-corpus'
$password = 'demo-password'

# Reset only generated demo state so every recording starts from a clean
# baseline (a duplicate snapshot name would otherwise fail on re-runs).
foreach ($stale in @(
    $bundle, ($bundle + '-wal'), ($bundle + '-shm'),
    (Join-Path $OutputDir 'demo.key'),
    (Join-Path $OutputDir 'demo.sealed'),
    (Join-Path $OutputDir 'demo-restored.kiv')
)) {
    if (Test-Path -Path $stale) { Remove-Item -Path $stale -Force -Confirm:$false }
}

# Ordered demo steps: label, display command, argv array.
$steps = @(
    @{ label = 'Create the single-file bundle'; cmd = 'kivara init demo.kiv --quantize int8';
       args = @('init', $bundle, '--quantize', 'int8') },
    @{ label = 'Ingest the whole corpus offline'; cmd = 'kivara add demo.kiv demo-corpus --recursive --embedder hashing';
       args = @('add', $bundle, $corpus, '--recursive', '--embedder', 'hashing') },
    @{ label = 'Inspect the index'; cmd = 'kivara stats demo.kiv'; args = @('stats', $bundle) },
    @{ label = 'Hybrid query with exact citations'; cmd = 'kivara query demo.kiv "How does the retry budget work?" --top-k 5 --no-rerank';
       args = @('query', $bundle, 'How does the retry budget work?', '--top-k', '5', '--no-rerank') },
    @{ label = 'Diversity reranking with MMR'; cmd = 'kivara query demo.kiv "retry budget" --mmr-lambda 0.35 --no-rerank';
       args = @('query', $bundle, 'retry budget', '--top-k', '5', '--mmr-lambda', '0.35', '--no-rerank') },
    @{ label = 'Page-2 privacy citation'; cmd = 'kivara query demo.kiv "privacy" --no-vector --no-rerank';
       args = @('query', $bundle, 'privacy', '--top-k', '3', '--no-vector', '--no-rerank') },
    @{ label = 'Amharic / Ethiopic retrieval'; cmd = 'kivara query demo.kiv "የአማርኛ ፍለጋ" --no-vector --no-rerank';
       args = @('query', $bundle, 'የአማርኛ ፍለጋ', '--top-k', '3', '--no-vector', '--no-rerank') },
    @{ label = 'Snapshot the clean baseline'; cmd = 'kivara snapshot --db demo.kiv before-demo --note "clean baseline"';
       args = @('snapshot', '--db', $bundle, 'before-demo', '--note', 'clean baseline') },
    @{ label = 'List snapshots'; cmd = 'kivara snapshots demo.kiv'; args = @('snapshots', $bundle) },
    @{ label = 'Brand / extension compatibility'; cmd = 'kivara brand'; args = @('brand') },
    @{ label = 'Generate an Ed25519 keypair'; cmd = 'kivara keygen demo/demo.key';
       args = @('keygen', (Join-Path $OutputDir 'demo.key')) },
    @{ label = 'Sign the bundle manifest'; cmd = 'kivara sign demo.kiv --key demo/demo.key';
       args = @('sign', $bundle, '--key', (Join-Path $OutputDir 'demo.key')) },
    @{ label = 'Verify the attestation'; cmd = 'kivara verify demo.kiv'; args = @('verify', $bundle) },
    @{ label = 'Seal with ChaCha20-Poly1305'; cmd = 'kivara seal demo.kiv --output demo/demo.sealed --fast --password ...';
       args = @('seal', $bundle, '--output', (Join-Path $OutputDir 'demo.sealed'), '--fast', '--password', $password) },
    @{ label = 'Unseal back to plaintext'; cmd = 'kivara unseal demo/demo.sealed --output demo/demo-restored.kiv --password ...';
       args = @('unseal', (Join-Path $OutputDir 'demo.sealed'), '--output', (Join-Path $OutputDir 'demo-restored.kiv'), '--password', $password) }
)

# --- asciinema v2 cast state ------------------------------------------------
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$castLines = New-Object System.Collections.Generic.List[string]
$transcript = New-Object System.Collections.Generic.List[string]
$time = 0.0
$pauseInput = if ($Fast) { 0.08 } else { 0.55 }
$pauseLine = if ($Fast) { 0.0 } else { 0.035 }

$header = [ordered]@{
    version   = 2
    width     = $Width
    height    = $Height
    timestamp = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds()
    env       = [ordered]@{ SHELL = 'powershell'; TERM = 'xterm-256color' }
}
$castLines.Add(($header | ConvertTo-Json -Compress -Depth 4))

function Add-Event {
    param([double]$At, [string]$Kind, [string]$Text)
    $event = @([math]::Round($At, 3), $Kind, $Text)
    $castLines.Add(($event | ConvertTo-Json -Compress -Depth 3))
}

function Add-Output {
    param([string]$Text)
    # Normalize to CRLF and emit one event per line for readable playback.
    $normalized = $Text -replace "`r`n", "`n" -replace "`r", "`n"
    foreach ($line in ($normalized -split "`n")) {
        $script:time = $script:time + $pauseLine
        Add-Event -At $script:time -Kind 'o' -Text ($line + "`r`n")
    }
}

Add-Output "Kivara offline demo — one .kiv file, zero config, 100% local`r`n"
$transcript.Add('Kivara offline demo — one .kiv file, zero config, 100% local')

foreach ($step in $steps) {
    Write-Log ('recording: ' + $step.label)

    # Input event: the command as if typed at the prompt.
    $script:time = $script:time + $pauseInput
    Add-Event -At $script:time -Kind 'i' -Text $step.cmd
    Add-Event -At $script:time -Kind 'o' -Text ("kivara> " + $step.cmd + "`r`n")
    $transcript.Add('')
    $transcript.Add('kivara> ' + $step.cmd)

    $output = ''
    $argv = $step.args
    try {
        $output = (& $Binary @argv 2>&1 | Out-String)
    } catch {
        $output = "[demo recorder] command raised: $($_.Exception.Message)"
    }
    if (-not $output) { $output = '(no output)' }
    Add-Output $output
    $transcript.Add(($output -replace "`r`n", "`n").TrimEnd())
    $script:time = $script:time + $(if ($Fast) { 0.05 } else { 0.35 })

    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE -ne $null) {
        Write-Log ("  note: step exited with code $LASTEXITCODE (captured in cast)")
    }
}

Add-Output "`r`nDone. Next: kivara serve demo.kiv --port 8080 | kivara chat demo.kiv | kivara ui demo.kiv --open`r`n"

$castPath = Join-Path $OutputDir 'demo.cast'
$transcriptPath = Join-Path $OutputDir 'transcript.txt'
[IO.File]::WriteAllLines($castPath, $castLines, $utf8NoBom)
[IO.File]::WriteAllLines($transcriptPath, $transcript, $utf8NoBom)
Write-Log "wrote $castPath ($($castLines.Count) events)"
Write-Log "wrote $transcriptPath"

# --- optional GIF rendering -------------------------------------------------
$gifPath = Join-Path $OutputDir 'demo.gif'
$agg = Get-Command agg -ErrorAction SilentlyContinue
if ($agg) {
    Write-Log 'rendering GIF with agg...'
    & $agg.Source $castPath $gifPath
    if ($LASTEXITCODE -eq 0) { Write-Log "wrote $gifPath" }
    else { Write-Log 'agg failed; the .cast file is still replayable' }
} else {
    Write-Log 'agg not found — skipping GIF. Install it and run: agg demo/demo.cast demo/demo.gif'
    Write-Log 'The .cast file is replayable with: asciinema play demo/demo.cast'
}

if (-not $KeepArtifacts) {
    Write-Log 'demo bundle and corpus kept for manual exploration; use generate_demo.py --clean to remove them'
}
Write-Log 'done.'
