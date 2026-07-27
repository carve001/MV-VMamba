# ============================================================================
# VMamba Project Clean Copy Script
# ============================================================================
# Purpose: Copy only essential source files to a clean directory for open-source release.
#
# Usage:
#   .\copy_clean_project.ps1                  # Copy to default: E:\VMamba_clean
#   .\copy_clean_project.ps1 -Target "D:\my_clean_vmamba"
#   .\copy_clean_project.ps1 -DryRun          # Preview only, no files copied
#
# What's kept:
#   - All *.py source code (model definitions, datasets, utils, train/test scripts)
#   - All *.yaml / *.yml / *.json / *.toml configs
#   - All *.sh shell scripts
#   - All *.cuh / *.cu / *.cpp / *.h CUDA kernel source
#   - All *.md documentation
#   - *.txt files (requirements.txt, data index files etc.)
#   - *.pth pre-trained weights (only inside checkpoints/)
#   - LICENSE, setup.py, Dockerfile, environment.yml, pyproject.toml
#   - *.png / *.jpg / *.svg assets (documentation images)
#
# What's excluded:
#   - __pycache__/, *.pyc, *.pyo
#   - .git/, .vscode/, .idea/, *.egg-info/, .ipynb_checkpoints/
#   - build/ directories (compiled .o, .ninja, .so)
#   - cuda_*.run, Miniconda3-*.sh, *.whl, *.deb (installers)
#   - *.ckpt, work_dirs/, *.log (training artifacts)
#   - *.bak, *.save, mmseg_bak/, mmseg_broken/ (backups)
#   - *Zone.Identifier* (Windows ADS markers)
#   - home/, .dotnet/
#   - *.ipynb notebooks
# ============================================================================

param(
    [string]$Target = "E:\VMamba_clean",
    [switch]$DryRun = $false
)

$ErrorActionPreference = "Continue"
$Source = $PSScriptRoot  # E:\VMamba

Write-Host ""
Write-Host ("=" * 72) -ForegroundColor Cyan
Write-Host "  VMamba Project - Clean Copy for Open Source Release" -ForegroundColor Cyan
Write-Host ("=" * 72) -ForegroundColor Cyan
Write-Host ""
Write-Host "  Source : $Source"
Write-Host "  Target : $Target"
if ($DryRun) {
    Write-Host "  Mode   : DRY-RUN (preview only, no files copied)" -ForegroundColor Yellow
}
Write-Host ""

# ============================================================================
# SECTION 1: Define exclusion rules
# ============================================================================

# --- Directory names to exclude entirely (relative to any parent) ---
# Any directory whose NAME matches one of these is skipped,
# regardless of how deep it is in the tree.
$ExcludeDirNames = @(
    '__pycache__',
    '.git',
    '.vscode',
    '.idea',
    '.ipynb_checkpoints',
    '.dotnet',
    'build',              # C extension build artifacts (.o, .ninja, .so)
    'work_dirs',          # Training intermediate checkpoints
    'mmseg_bak',          # Broken backup of segmentation codebase
    'mmseg_broken',       # Another broken backup
    'home',               # Accidental home directory backup
    'wasted',             # Experimental configs that didn't work
    'vis'                 # Detection visualization outputs
)

# --- Specific relative paths to exclude (from project root) ---
# These paths are matched PREFIX-style against each file/folder's
# relative path. Anything starting with one of these is excluded.
$ExcludePathPrefixes = @(
    'kernels/selective_scan/selective_scan.egg-info',
    'kernels/selective_scan/build',
    'segmentation/work_dirs',
    'checkpoints/.dotnet',
    'analyze/mmpretrain_configs'   # Third-party reference configs, not our code
)

# --- File patterns to exclude (matched against file NAME) ---
$ExcludeFileNamePatterns = @(
    '*.pyc',
    '*.pyo',
    '*.pyd',
    '*.so',                # Compiled shared objects
    '*.o',                 # Compiled object files
    '*.log',               # Training / build logs
    '*.bak',               # Backup files
    '*.save',              # Temporary save files
    '*Zone.Identifier*',   # Windows ADS markers from downloaded files
    '*.whl',               # Python wheel installers
    '*.deb',               # Debian packages
    'cuda_*.run',          # CUDA installers
    'cuda_*.run.*',        # CUDA installer parts
    'Miniconda3-*.sh',     # Miniconda installer
    '*.ckpt',              # PyTorch Lightning checkpoints (intermediate)
    '*.pt',                # Generic PyTorch files (keep only .pth)
    '*.ipynb',             # Jupyter notebooks
    '.ninja_deps',         # Ninja build system deps
    '.ninja_log',          # Ninja build log
    'build.ninja',         # Ninja build file
    '*.egg-info',          # Package metadata (match via dir exclude above)
    '.DS_Store',           # macOS junk
    'Thumbs.db'            # Windows thumbnail cache
)

# --- Exceptions: specific files that WOULD be excluded but we WANT to keep ---
# These are relative paths under the source directory.
$KeepExceptions = @(
    # (none needed currently; add here if a file is caught by patterns above
    #  but you need to keep it, e.g. 'data/some_important.pt')
)

# ============================================================================
# SECTION 2: Helper functions
# ============================================================================

function Should-Exclude {
    param(
        [string]$RelativePath,
        [string]$FileName,
        [bool]$IsDirectory
    )

    # Guard: if path starts with a segment matching an excluded dir name
    $parts = $RelativePath -split '[\\/]'
    foreach ($part in $parts) {
        if ($part -in $ExcludeDirNames) {
            return $true
        }
    }

    # Check if the relative path starts with any excluded prefix
    $normalized = $RelativePath.Replace('\', '/')
    foreach ($prefix in $ExcludePathPrefixes) {
        $pfx = $prefix.Replace('\', '/').TrimEnd('/')
        if ($normalized -eq $pfx -or $normalized.StartsWith($pfx + '/')) {
            return $true
        }
    }

    # For files: check name patterns
    if (-not $IsDirectory) {
        foreach ($pattern in $ExcludeFileNamePatterns) {
            if ($FileName -like $pattern) {
                # Check exceptions
                foreach ($exc in $KeepExceptions) {
                    if ($normalized -eq $exc.Replace('\', '/')) {
                        return $false
                    }
                }
                return $true
            }
        }
    }

    return $false
}

function Format-Size {
    param([long]$Bytes)
    if ($Bytes -gt 1GB) {
        return "{0:N2} GB" -f ($Bytes / 1GB)
    } elseif ($Bytes -gt 1MB) {
        return "{0:N2} MB" -f ($Bytes / 1MB)
    } elseif ($Bytes -gt 1KB) {
        return "{0:N2} KB" -f ($Bytes / 1KB)
    } else {
        return "$Bytes B"
    }
}

# ============================================================================
# SECTION 3: Scan phase - walk the source tree
# ============================================================================

Write-Host "--- Scanning source tree ---" -ForegroundColor Yellow
Write-Host ""

$FilesToCopy = @()
$DirsToCreate = @{}
$TotalScanned = 0
$TotalSkipped = 0

# Walk all files and directories
$allItems = Get-ChildItem -Path $Source -Recurse -Force -ErrorAction SilentlyContinue

foreach ($item in $allItems) {
    $TotalScanned++

    $relPath = $item.FullName.Replace($Source, '').TrimStart('\', '/')
    if ([string]::IsNullOrEmpty($relPath)) { continue }

    $isDir = $item.PSIsContainer

    if (Should-Exclude -RelativePath $relPath -FileName $item.Name -IsDirectory $isDir) {
        $TotalSkipped++
        continue
    }

    if ($isDir) {
        # Record directories we need to create
        $DirsToCreate[$item.FullName] = $relPath
    } else {
        # Record files to copy
        $FilesToCopy += [PSCustomObject]@{
            SourcePath = $item.FullName
            RelPath    = $relPath
            Size       = $item.Length
        }
    }
}

# ============================================================================
# SECTION 4: Display what will be copied
# ============================================================================

# Group by top-level category for a clean report
$categories = @{
    'Python source'        = @()
    'YAML/JSON/TOML config' = @()
    'Shell scripts'        = @()
    'CUDA/C++ source'      = @()
    'Documentation (.md)'  = @()
    'Model weights (.pth)' = @()
    'Images/Assets'        = @()
    'Text / Data files'    = @()
    'Other'                = @()
}

foreach ($f in $FilesToCopy) {
    $ext = [System.IO.Path]::GetExtension($f.RelPath).ToLower()
    $name = [System.IO.Path]::GetFileName($f.RelPath)

    switch ($ext) {
        '.py'  { $categories['Python source'] += $f }
        '.yaml' { $categories['YAML/JSON/TOML config'] += $f }
        '.yml' { $categories['YAML/JSON/TOML config'] += $f }
        '.json' { $categories['YAML/JSON/TOML config'] += $f }
        '.toml' { $categories['YAML/JSON/TOML config'] += $f }
        '.sh'  { $categories['Shell scripts'] += $f }
        '.cu'  { $categories['CUDA/C++ source'] += $f }
        '.cuh' { $categories['CUDA/C++ source'] += $f }
        '.cpp' { $categories['CUDA/C++ source'] += $f }
        '.h'   { $categories['CUDA/C++ source'] += $f }
        '.md'  { $categories['Documentation (.md)'] += $f }
        '.pth' { $categories['Model weights (.pth)'] += $f }
        '.png' { $categories['Images/Assets'] += $f }
        '.jpg' { $categories['Images/Assets'] += $f }
        '.svg' { $categories['Images/Assets'] += $f }
        '.txt' { $categories['Text / Data files'] += $f }
        { $_ -in '.cfg', '.ini', '.pyproject' } { $categories['Other'] += $f }
        default {
            # Catch files like 'LICENSE', 'Dockerfile', 'setup.py', etc.
            if ($name -in @('LICENSE', 'Dockerfile', 'environment.yml', '.gitignore', 'pyproject.toml')) {
                $categories['Other'] += $f
            } else {
                $categories['Text / Data files'] += $f
            }
        }
    }
}

# Print category summary
Write-Host "  Category                        Files         Size" -ForegroundColor Cyan
Write-Host "  " + ("-" * 60)

$totalFiles = 0
$totalSize = 0L

foreach ($cat in $categories.Keys | Sort-Object) {
    $files = $categories[$cat]
    $count = $files.Count
    $size = ($files | Measure-Object -Property Size -Sum).Sum
    if ($count -gt 0) {
        $label = ("  {0,-32} {1,5}   {2,12}" -f $cat, $count, (Format-Size $size))
        Write-Host $label
        $totalFiles += $count
        $totalSize += $size
    }
}

Write-Host "  " + ("-" * 60)
Write-Host ("  {0,-32} {1,5}   {2,12}" -f "TOTAL", $totalFiles, (Format-Size $totalSize))
Write-Host ""

Write-Host "  Scanned : $TotalScanned items" -ForegroundColor Gray
Write-Host "  Skipped : $TotalSkipped items (excluded)" -ForegroundColor Gray
Write-Host "  Kept    : $totalFiles files" -ForegroundColor Gray
Write-Host ""

# ============================================================================
# SECTION 5: Dry-run exit
# ============================================================================

if ($DryRun) {
    Write-Host ("=" * 72) -ForegroundColor Cyan
    Write-Host "  DRY-RUN COMPLETE - No files were copied." -ForegroundColor Cyan
    Write-Host ("=" * 72) -ForegroundColor Cyan
    Write-Host ""
    Write-Host "  Run without -DryRun to execute the copy:" -ForegroundColor Green
    Write-Host "    .\copy_clean_project.ps1" -ForegroundColor White
    Write-Host "    .\copy_clean_project.ps1 -Target D:\MyCleanVMamba" -ForegroundColor White
    Write-Host ""
    exit 0
}

# ============================================================================
# SECTION 6: Copy phase
# ============================================================================

# Warn if target already exists
if (Test-Path $Target) {
    Write-Host "  WARNING: Target directory already exists:" -ForegroundColor Yellow
    Write-Host "    $Target" -ForegroundColor Yellow
    Write-Host ""
    $confirm = Read-Host "  Overwrite? (y/n)"
    if ($confirm -ne 'y') {
        Write-Host "  Aborted." -ForegroundColor Red
        exit 0
    }
    Write-Host "  Removing existing target directory..." -ForegroundColor Yellow
    Remove-Item -Path $Target -Recurse -Force -ErrorAction Stop
    Write-Host "  Done." -ForegroundColor Gray
}

Write-Host "--- Copying files ---" -ForegroundColor Yellow
Write-Host ""

# Create all directories first
$dirsCreated = 0
foreach ($kv in $DirsToCreate.GetEnumerator()) {
    $targetDir = $kv.Key.Replace($Source, $Target)
    if (-not (Test-Path $targetDir)) {
        New-Item -Path $targetDir -ItemType Directory -Force -ErrorAction SilentlyContinue | Out-Null
        $dirsCreated++
    }
}
Write-Host "  Directories created: $dirsCreated" -ForegroundColor Gray

# Copy all files
$filesCopied = 0
$bytesCopied = 0L
$copyErrors = @()
$progress = 0
$totalToCopy = $FilesToCopy.Count

foreach ($f in $FilesToCopy) {
    $targetPath = $f.SourcePath.Replace($Source, $Target)

    try {
        Copy-Item -Path $f.SourcePath -Destination $targetPath -Force -ErrorAction Stop
        $filesCopied++
        $bytesCopied += $f.Size
    } catch {
        $copyErrors += "FAILED: $($f.RelPath) - $_"
    }

    # Progress every 200 files
    $progress++
    if ($progress % 200 -eq 0) {
        $pct = [int](($progress / $totalToCopy) * 100)
        Write-Host "  Progress: $pct% ($progress / $totalToCopy)" -ForegroundColor DarkGray
    }
}

Write-Host "  Progress: 100% ($totalToCopy / $totalToCopy)" -ForegroundColor DarkGray
Write-Host ""

# ============================================================================
# SECTION 7: Generate .gitignore
# ============================================================================

Write-Host "--- Generating .gitignore ---" -ForegroundColor Yellow

$gitignore = @'
# ============================================================================
# Python
# ============================================================================
__pycache__/
*.py[cod]
*.pyo
*.pyd
*.so
*.egg-info/
*.egg
dist/
build/
*.whl

# ============================================================================
# Virtual environments
# ============================================================================
venv/
.venv/
env/
.env/

# ============================================================================
# IDE / Editor
# ============================================================================
.vscode/
.idea/
*.swp
*.swo
*~
.project
.pydevproject
.settings/

# ============================================================================
# OS generated
# ============================================================================
.DS_Store
Thumbs.db
desktop.ini
*Zone.Identifier

# ============================================================================
# Jupyter Notebooks
# ============================================================================
.ipynb_checkpoints/
*.ipynb

# ============================================================================
# Training artifacts
# ============================================================================
work_dirs/
logs/
*.log
*.ckpt

# ============================================================================
# Model checkpoints (intermediate)
# ============================================================================
*.pt
# Keep pre-trained weights in checkpoints/
!checkpoints/*.pth

# ============================================================================
# Backup / Temp / Broken code
# ============================================================================
*.bak
*.save
*.tmp
mmseg_bak/
mmseg_broken/
wasted/

# ============================================================================
# Binary installers / packages
# ============================================================================
*.run
*.run.*
*.deb
Miniconda3-*.sh
cuda_*.run*

# ============================================================================
# Build outputs
# ============================================================================
*.ninja
.ninja_deps
.ninja_log
*.o
*.obj
*.exp
*.lib

# ============================================================================
# Misc
# ============================================================================
.dotnet/
home/
vis/

# ============================================================================
# Project-specific (third-party reference code)
# ============================================================================
analyze/mmpretrain_configs/

# ============================================================================
# Custom: keep our data index files
# ============================================================================
# data/ directory .txt and .json files are tracked;
# images in data/ should be in a separate .gitignore or handled by the user.
'@

$gitignorePath = Join-Path $Target ".gitignore"
Set-Content -Path $gitignorePath -Value $gitignore -Encoding UTF8
Write-Host "  Written: $gitignorePath" -ForegroundColor Gray
Write-Host ""

# ============================================================================
# SECTION 8: Post-copy checks
# ============================================================================

Write-Host "--- Post-copy checks ---" -ForegroundColor Yellow
Write-Host ""

# Check for key files that SHOULD exist
$keyFiles = @(
    'README.md',
    'requirements.txt',
    'LICENSE',
    'setup.py',
    'vmamba.py',
    'classification/main.py',
    'classification/models/vmamba.py',
    'segmentation/tools/train.py',
    'segmentation/tools/test.py',
    'detection/tools/train.py',
    'detection/tools/test.py',
    'kernels/selective_scan/setup.py',
    'kernels/selective_scan/csrc/selective_scan/selective_scan.h'
)

$missing = @()
foreach ($key in $keyFiles) {
    $checkPath = Join-Path $Target $key
    if (-not (Test-Path $checkPath)) {
        $missing += $key
    }
}

if ($missing.Count -gt 0) {
    Write-Host "  [!] NOTE: The following expected files were NOT found" -ForegroundColor Yellow
    Write-Host "      in the source project. They may be missing or were excluded." -ForegroundColor Yellow
    Write-Host ""
    foreach ($m in $missing) {
        Write-Host "      MISSING: $m" -ForegroundColor Yellow
    }
    Write-Host ""
} else {
    Write-Host "  All key files present." -ForegroundColor Green
    Write-Host ""
}

# Check if checkpoints dir has .pth files
$checkpointDir = Join-Path $Target "checkpoints"
if (Test-Path $checkpointDir) {
    $pthFiles = Get-ChildItem -Path $checkpointDir -Filter "*.pth" -ErrorAction SilentlyContinue
    if ($pthFiles) {
        Write-Host "  Checkpoints found:" -ForegroundColor Green
        foreach ($pf in $pthFiles) {
            Write-Host "    $($pf.Name)  ($(Format-Size $pf.Length))" -ForegroundColor Gray
        }
    } else {
        Write-Host "  NOTE: No .pth files in checkpoints/." -ForegroundColor Yellow
    }
    Write-Host ""
}

# ============================================================================
# SECTION 9: Final report
# ============================================================================

Write-Host ("=" * 72) -ForegroundColor Green
Write-Host "  COPY COMPLETE" -ForegroundColor Green
Write-Host ("=" * 72) -ForegroundColor Green
Write-Host ""
Write-Host "  Target      : $Target" -ForegroundColor White
Write-Host "  Files copied: $filesCopied" -ForegroundColor White
Write-Host "  Total size  : $(Format-Size $bytesCopied)" -ForegroundColor White
Write-Host "  Directories : $dirsCreated" -ForegroundColor White

if ($copyErrors.Count -gt 0) {
    Write-Host "  Errors      : $($copyErrors.Count)" -ForegroundColor Red
    Write-Host ""
    Write-Host "  Error details:" -ForegroundColor Red
    foreach ($err in $copyErrors) {
        Write-Host "    $err" -ForegroundColor Red
    }
} else {
    Write-Host "  Errors      : 0" -ForegroundColor Green
}

Write-Host ""
Write-Host "  Next steps:" -ForegroundColor Cyan
Write-Host "    cd $Target" -ForegroundColor White
Write-Host "    git init" -ForegroundColor White
Write-Host "    git add ." -ForegroundColor White
Write-Host "    git commit -m 'Initial commit: clean VMamba source'" -ForegroundColor White
Write-Host "    git remote add origin <your-github-url>" -ForegroundColor White
Write-Host "    git push -u origin main" -ForegroundColor White
Write-Host ""

if ($missing.Count -gt 0) {
    Write-Host "  [!] Review the $($missing.Count) missing files noted above" -ForegroundColor Yellow
    Write-Host "      and add them manually if needed before pushing." -ForegroundColor Yellow
    Write-Host ""
}
