# ============================================================================
# VMamba Project Cleanup Script
# ============================================================================
# Usage:
#   .\cleanup_project.ps1           # Preview mode (default)
#   .\cleanup_project.ps1 -Execute  # Execute deletion
# ============================================================================

param(
    [switch]$Execute = $false
)

$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

# ============================================================================
# Items to delete - Directories (recursively matched by name)
# ============================================================================
$DirsToDelete = @(
    "__pycache__",
    ".vscode",
    ".idea",
    ".dotnet",
    "work_dirs",
    "mmseg_bak",
    "mmseg_broken",
    "home"
)

# ============================================================================
# Items to delete - File patterns (recursively matched by name pattern)
# ============================================================================
$FilePatternsToDelete = @(
    "*.pyc",
    "*.pyo",
    "*.pyd",
    "*.log",
    "*.bak",
    "*.save",
    "*Zone.Identifier*",
    "*.whl",
    "*.deb",
    "cuda_*.run",
    "cuda_*.run.1",
    "Miniconda3-*.sh"
)

# ============================================================================
# Items to delete - Specific top-level files
# ============================================================================
$SpecificFilesToDelete = @(
    "Miniconda3-latest-Linux-x86_64.sh"
)

# ============================================================================
# Helper: format file size
# ============================================================================
function Format-FileSize($bytes) {
    if ($bytes -gt 1GB) {
        return "{0:N2} GB" -f ($bytes / 1GB)
    } elseif ($bytes -gt 1MB) {
        return "{0:N2} MB" -f ($bytes / 1MB)
    } elseif ($bytes -gt 1KB) {
        return "{0:N2} KB" -f ($bytes / 1KB)
    } else {
        return "$bytes B"
    }
}

# ============================================================================
# SCAN PHASE
# ============================================================================

Write-Host ""
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "  VMamba Project Cleanup" -ForegroundColor Cyan
if ($Execute) {
    Write-Host "  MODE: EXECUTION (will delete files!)" -ForegroundColor Red
} else {
    Write-Host "  MODE: PREVIEW (no files will be deleted)" -ForegroundColor Green
}
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""
Write-Host "Project Root: $ProjectRoot"
Write-Host ""

$TotalSize = 0
$TotalCount = 0
$AllItems = @()

# ------ Scan directories ------
Write-Host "--- Directories ---" -ForegroundColor Yellow

foreach ($dirName in $DirsToDelete) {
    $targets = Get-ChildItem -Path $ProjectRoot -Directory -Recurse -ErrorAction SilentlyContinue |
               Where-Object { $_.Name -eq $dirName }

    foreach ($target in $targets) {
        # Exclude anything under .git
        if ($target.FullName -match '\\\.git\\' -or $target.FullName -match '\\\.git$') {
            continue
        }

        try {
            $subItems = Get-ChildItem -Path $target.FullName -Recurse -ErrorAction SilentlyContinue
            $size = ($subItems | Measure-Object -Property Length -Sum -ErrorAction SilentlyContinue).Sum
            if ($null -eq $size) { $size = 0 }
            $itemCount = @($subItems).Count
        } catch {
            $size = 0
            $itemCount = 0
        }

        $relPath = $target.FullName.Replace($ProjectRoot, '.').Replace('\', '/')
        $item = [PSCustomObject]@{
            Type      = "DIR"
            Path      = $target.FullName
            RelPath   = $relPath
            SizeBytes = $size
            ItemCount = $itemCount
        }
        $AllItems += $item

        $sizeLabel = Format-FileSize $size
        Write-Host "  [DIR]   $relPath ($sizeLabel, $itemCount files)"
        $TotalSize += $size
        $TotalCount += $itemCount
    }
}

# ------ Scan file patterns ------
Write-Host ""
Write-Host "--- File Patterns ---" -ForegroundColor Yellow

$zoneCount = 0
foreach ($pattern in $FilePatternsToDelete) {
    $files = Get-ChildItem -Path $ProjectRoot -File -Recurse -ErrorAction SilentlyContinue |
             Where-Object { $_.Name -like $pattern } |
             Where-Object { $_.FullName -notmatch '\\\.git\\' }

    foreach ($file in $files) {
        $relPath = $file.FullName.Replace($ProjectRoot, '.').Replace('\', '/')
        $size = $file.Length

        $item = [PSCustomObject]@{
            Type      = "FILE"
            Path      = $file.FullName
            RelPath   = $relPath
            SizeBytes = $size
            ItemCount = 1
        }
        $AllItems += $item

        $TotalSize += $size
        $TotalCount += 1

        # Zone.Identifier files are numerous; only show first 10
        if ($file.Name -like "*Zone.Identifier*") {
            $zoneCount++
            if ($zoneCount -le 10) {
                Write-Host "  [ZONE]  $relPath" -ForegroundColor DarkGray
            }
        }
        elseif ($size -gt 100MB) {
            $sizeLabel = Format-FileSize $size
            Write-Host "  [HUGE]  $relPath ($sizeLabel)" -ForegroundColor Red
        }
        elseif ($size -gt 1MB) {
            $sizeLabel = Format-FileSize $size
            Write-Host "  [LARGE] $relPath ($sizeLabel)" -ForegroundColor Magenta
        }
        else {
            $sizeLabel = Format-FileSize $size
            Write-Host "  [FILE]  $relPath ($sizeLabel)" -ForegroundColor Gray
        }
    }
}

if ($zoneCount -gt 10) {
    Write-Host "  [ZONE]  ... and $($zoneCount - 10) more Zone.Identifier files" -ForegroundColor DarkGray
}

# ------ Scan specific top-level files ------
Write-Host ""
Write-Host "--- Specific Top-Level Files ---" -ForegroundColor Yellow

foreach ($fileName in $SpecificFilesToDelete) {
    $target = Join-Path $ProjectRoot $fileName
    if (Test-Path $target) {
        $file = Get-Item $target
        $size = $file.Length
        $relPath = $file.FullName.Replace($ProjectRoot, '.').Replace('\', '/')
        $sizeLabel = Format-FileSize $size

        $item = [PSCustomObject]@{
            Type      = "FILE"
            Path      = $file.FullName
            RelPath   = $relPath
            SizeBytes = $size
            ItemCount = 1
        }
        $AllItems += $item
        Write-Host "  [FILE]  $relPath ($sizeLabel)"
        $TotalSize += $size
        $TotalCount += 1
    }
}

# ============================================================================
# SUMMARY
# ============================================================================
Write-Host ""
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host "  SUMMARY" -ForegroundColor Cyan
Write-Host ("=" * 70) -ForegroundColor Cyan
Write-Host ""

$uniqueDirs = @($AllItems | Where-Object { $_.Type -eq "DIR" }).Count
$uniqueFiles = @($AllItems | Where-Object { $_.Type -eq "FILE" }).Count
$totalLabel = Format-FileSize $TotalSize

Write-Host "  Directories to delete : $uniqueDirs"
Write-Host "  Files to delete        : $uniqueFiles"
Write-Host "  Total items affected   : $TotalCount"
Write-Host "  Total space to free    : $totalLabel"
Write-Host ""

# Top 10 by size
Write-Host "  Top 10 largest items:" -ForegroundColor Cyan
$AllItems | Sort-Object -Property SizeBytes -Descending | Select-Object -First 10 | ForEach-Object {
    $label = Format-FileSize $_.SizeBytes
    Write-Host "    $label  -  $($_.RelPath)"
}
Write-Host ""

if (-not $Execute) {
    # ======================================================================
    # PREVIEW COMPLETE
    # ======================================================================
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host "  PREVIEW COMPLETE" -ForegroundColor Cyan
    Write-Host ("=" * 70) -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  To execute deletion, run:" -ForegroundColor Green
    Write-Host "    .\cleanup_project.ps1 -Execute" -ForegroundColor White
    Write-Host ""
    Write-Host "  WARNING: This will permanently delete the items listed above." -ForegroundColor Red
    Write-Host "  Make sure you have committed your work (git) before proceeding." -ForegroundColor Red
    Write-Host ""
    exit 0
}

# ============================================================================
# EXECUTION PHASE
# ============================================================================
Write-Host ("=" * 70) -ForegroundColor Red
Write-Host "  !!! CONFIRM DELETION !!!" -ForegroundColor Red
Write-Host ("=" * 70) -ForegroundColor Red
Write-Host ""
Write-Host "  Will permanently delete: $TotalCount items ($totalLabel)" -ForegroundColor Yellow
Write-Host ""

$confirm = Read-Host "  Type YES (all caps) to confirm"

if ($confirm -ne "YES") {
    Write-Host ""
    Write-Host "  Deletion CANCELLED." -ForegroundColor Green
    exit 0
}

Write-Host ""
Write-Host "  Deleting..." -ForegroundColor Yellow

$DeletedCount = 0
$DeletedSize = 0
$ErrorList = @()

# Delete files first (sorted unique by path)
$fileItems = $AllItems | Where-Object { $_.Type -eq "FILE" } | Sort-Object -Property Path -Unique
foreach ($item in $fileItems) {
    try {
        if (Test-Path $item.Path) {
            $fsize = (Get-Item $item.Path).Length
            Remove-Item -Path $item.Path -Force -ErrorAction Stop
            $DeletedCount++
            $DeletedSize += $fsize
        }
    } catch {
        $ErrorList += "FAILED: $($item.RelPath) - $_"
        Write-Host "  [FAIL]  $($item.RelPath)" -ForegroundColor Red
    }
}

# Delete directories last (deepest first so children removed before parents)
$dirItems = $AllItems | Where-Object { $_.Type -eq "DIR" } | Sort-Object -Property Path -Unique -Descending
foreach ($item in $dirItems) {
    try {
        if (Test-Path $item.Path) {
            Remove-Item -Path $item.Path -Recurse -Force -ErrorAction Stop
            $DeletedCount += $item.ItemCount
            $DeletedSize += $item.SizeBytes
        }
    } catch {
        $ErrorList += "FAILED: $($item.RelPath) - $_"
        Write-Host "  [FAIL]  $($item.RelPath)" -ForegroundColor Red
    }
}

# ============================================================================
# FINAL REPORT
# ============================================================================
Write-Host ""
Write-Host ("=" * 70) -ForegroundColor Green
Write-Host "  DELETION COMPLETE" -ForegroundColor Green
Write-Host ("=" * 70) -ForegroundColor Green
Write-Host ""
$freedLabel = Format-FileSize $DeletedSize
Write-Host "  Items deleted : $DeletedCount"
Write-Host "  Space freed   : $freedLabel"
Write-Host "  Errors        : $($ErrorList.Count)"
Write-Host ""

if ($ErrorList.Count -gt 0) {
    Write-Host "  Errors:" -ForegroundColor Red
    $ErrorList | ForEach-Object { Write-Host "    $_" -ForegroundColor Red }
    Write-Host ""
}

Write-Host "  Done!" -ForegroundColor Green
