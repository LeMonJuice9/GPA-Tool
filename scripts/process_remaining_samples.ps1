param(
    [string]$DataRoot = "data/raw",
    [string]$ReferenceDir = "data/reference",
    [string]$OutputRoot = "results",
    [string[]]$SkipSamples = @("5-20251219-etch-1100nm")
)

$ErrorActionPreference = "Stop"
$workspace = (Resolve-Path ".").Path
$resultsRoot = Join-Path $workspace $OutputRoot
$samples = Get-ChildItem -LiteralPath $DataRoot -Directory |
    Where-Object { $SkipSamples -notcontains $_.Name } |
    Sort-Object Name

if (-not $samples) {
    Write-Host "No remaining samples found under $DataRoot"
    exit 0
}

$failures = @()
foreach ($sample in $samples) {
    $name = $sample.Name
    Write-Host ""
    Write-Host "===== Processing sample: $name ====="
    try {
        & python gpa_group.py full $name --data-root $DataRoot --reference-dir $ReferenceDir --output-root $OutputRoot --export both
        if ($LASTEXITCODE -ne 0) {
            throw "full failed with exit code $LASTEXITCODE"
        }

        & python gpa_group.py merge $name --output-root $OutputRoot --merge-fill nan
        if ($LASTEXITCODE -ne 0) {
            throw "merge failed with exit code $LASTEXITCODE"
        }

        $sampleResult = Join-Path $resultsRoot $name
        $resolvedSampleResult = (Resolve-Path -LiteralPath $sampleResult).Path
        $resolvedResultsRoot = (Resolve-Path -LiteralPath $resultsRoot).Path
        if (-not $resolvedSampleResult.StartsWith($resolvedResultsRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
            throw "refuse to delete NPY outside results root: $resolvedSampleResult"
        }

        $npyFiles = Get-ChildItem -LiteralPath $resolvedSampleResult -Recurse -File -Filter "*.npy"
        $count = 0
        foreach ($file in $npyFiles) {
            Remove-Item -LiteralPath $file.FullName -Force
            $count += 1
        }
        Write-Host "Deleted $count NPY file(s) under $resolvedSampleResult"
    }
    catch {
        $message = $_.Exception.Message
        $failures += "${name}: ${message}"
        Write-Host "FAILED sample ${name}: ${message}"
        continue
    }
}

Write-Host ""
Write-Host "===== Batch finished ====="
if ($failures.Count -gt 0) {
    Write-Host "Failures:"
    foreach ($failure in $failures) {
        Write-Host "  $failure"
    }
    exit 1
}

Write-Host "All remaining samples completed."
