<#
.SYNOPSIS
    Kivara one-line installer (Windows PowerShell 5.1+).

.DESCRIPTION
    Detects OS/architecture, downloads the matching GitHub Release archive,
    verifies its SHA-256 against the release's SHA256SUMS.txt, installs
    kivara.exe and adds the install directory to the user PATH idempotently.
    Nothing is installed if checksum verification fails.

.EXAMPLE
    irm https://raw.githubusercontent.com/kivara-rs/kivara/main/install.ps1 | iex

.EXAMPLE
    .\install.ps1 -Version v0.1.2 -InstallDir "$env:USERPROFILE\bin"

.NOTES
    Override the repository with -Repo (or $env:KIVARA_REPO) after publishing.
    Windows ARM64 devices use the x64 binary via the built-in emulation layer.
#>
[CmdletBinding()]
param(
    [string]$Repo = $(if ($env:KIVARA_REPO) { $env:KIVARA_REPO } else { 'kivara-rs/kivara' }),
    [string]$Version = $(if ($env:KIVARA_VERSION) { $env:KIVARA_VERSION } else { 'latest' }),
    [string]$InstallDir = $(if ($env:KIVARA_INSTALL_DIR) { $env:KIVARA_INSTALL_DIR } else { (Join-Path $env:LOCALAPPDATA 'Kivara\bin') }),
    [string]$DownloadBase = $(if ($env:KIVARA_DOWNLOAD_BASE) { $env:KIVARA_DOWNLOAD_BASE } else { '' })
)

$ErrorActionPreference = 'Stop'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Write-Log { param([string]$Message) Write-Host "[kivara] $Message" }
function Fail { param([string]$Message) Write-Error "[kivara] error: $Message"; exit 1 }

# --- target selection -------------------------------------------------------
$arch = $env:PROCESSOR_ARCHITECTURE
if ($arch -eq 'ARM64') {
    Write-Log 'Windows ARM64 detected: using the x64 build (native emulation).'
}
$asset = 'kivara-windows-x64.zip'
Write-Log "target: Windows/$arch -> $asset"

if ($DownloadBase) {
    $base = $DownloadBase.TrimEnd('/')
} elseif ($Version -eq 'latest') {
    $base = "https://github.com/$Repo/releases/latest/download"
} else {
    $base = "https://github.com/$Repo/releases/download/$Version"
}

# --- workspace --------------------------------------------------------------
$tmp = Join-Path ([IO.Path]::GetTempPath()) ("kivara-install-" + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
$archive = Join-Path $tmp $asset
$sumsFile = Join-Path $tmp 'SHA256SUMS.txt'
$extract = Join-Path $tmp 'unpacked'

try {
    # --- download -----------------------------------------------------------
    Write-Log "downloading $base/$asset"
    try {
        Invoke-WebRequest -Uri "$base/$asset" -OutFile $archive -UseBasicParsing
        Invoke-WebRequest -Uri "$base/SHA256SUMS.txt" -OutFile $sumsFile -UseBasicParsing
    } catch {
        Fail "download failed: $($_.Exception.Message) (check -Repo / -Version / -DownloadBase)"
    }

    # --- SHA-256 verification -----------------------------------------------
    $expected = $null
    foreach ($line in Get-Content -Path $sumsFile) {
        $parts = $line -split '\s+', 2
        if ($parts.Count -eq 2) {
            $name = $parts[1].Trim().TrimStart('*')
            if ($name -eq $asset) {
                $expected = $parts[0].Trim().ToLowerInvariant()
                break
            }
        }
    }
    if (-not $expected) { Fail "no checksum for $asset in SHA256SUMS.txt" }

    $actual = (Get-FileHash -Path $archive -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        Fail "SHA-256 mismatch: expected $expected, got $actual"
    }
    Write-Log "checksum verified: $actual"

    # --- install ------------------------------------------------------------
    try {
        Expand-Archive -Path $archive -DestinationPath $extract -Force
    } catch {
        Fail "could not extract the archive: $($_.Exception.Message)"
    }
    $exe = Get-ChildItem -Path $extract -Filter 'kivara.exe' -Recurse -File |
        Select-Object -First 1
    if (-not $exe) { Fail "archive does not contain kivara.exe" }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    $destination = Join-Path $InstallDir 'kivara.exe'
    Copy-Item -Path $exe.FullName -Destination $destination -Force
    Write-Log "installed: $destination"

    # --- idempotent user PATH ------------------------------------------------
    $userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
    if (-not $userPath) { $userPath = '' }
    $keep = @()
    foreach ($entry in ($userPath -split ';')) {
        if ($entry -and ($entry.TrimEnd('\') -ine $InstallDir.TrimEnd('\'))) {
            $keep += $entry
        }
    }
    $newPath = (@($InstallDir) + $keep) -join ';'
    [Environment]::SetEnvironmentVariable('Path', $newPath, 'User')
    if (-not ($env:Path -split ';' | Where-Object { $_ -ieq $InstallDir })) {
        $env:Path = "$InstallDir;$env:Path"
    }
    Write-Log "PATH updated (user scope); open a new terminal to pick it up"

    $version = & $destination --version 2>&1
    Write-Log "done: $($version | Select-Object -First 1)"
} finally {
    Remove-Item -Path $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
