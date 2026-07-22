# =============================================================================
# 用户配置区：修改下面的变量即可选择处理范围和可选项。
#
# 处理范围：
#   $ProcessScope = "all"     处理 data/raw 下全部样品（默认）
#   $ProcessScope = "single"  只处理 $SingleSample 指定的样品
#
# 可选功能：改为 $true 即启用；$false 使用当前 GPA 默认行为。
# 默认不做 relative detrend、self correction、valid-mask phase、位移优先拼接、
# 非晶 PNG 裁除或接缝裁边；默认会做常规应变拼接、保留 merged_strain.h5，
# 并在最后删除每张图的中间 data.h5。legacy "npy" 选项现表示 HDF5 数值导出。
#
# 运行方法（在项目根目录打开 PowerShell）：
#   .\scripts\process_remaining_samples.ps1
# 如果执行策略阻止脚本，可仅对本次进程放行：
#   Set-ExecutionPolicy -Scope Process Bypass
#   .\scripts\process_remaining_samples.ps1
# =============================================================================
$ProcessScope = "all" # "all" 或 "single"
$SingleSample = "5-20251219-etch-1100nm"
$SkipSamples = @() # 仅 all 模式使用，例如 @("Sample01", "Sample02")

$WithRelativeDetrend = $false
$WithSelfCorrection = $false
$MaskUnwrappedPhase = $false
$ValidMaskThreshold = 0.15
$StrainVmin = -0.015
$StrainVmax = 0.015

$RunDirectStrainMerge = $true
$RunDisplacementMerge = $false
$DisplacementMergeSource = "system_corrected"
$MergeStrainOnly = $true
$MergeRemoveAmorphous = $false
$MergeTrimSeams = $false
$MergeSeamTrimNm = 3.0

$CleanIntermediateData = $true
$IncludeReferenceNpyInCleanup = $false

$DataRoot = "data/raw"
$ReferenceDir = "data/reference"
$OutputRoot = "results"

# =============================================================================
# 以下是执行逻辑，通常不需要修改。
# =============================================================================
$ErrorActionPreference = "Stop"
$Workspace = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$Python = Join-Path $Workspace ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    $Python = "python"
}
$Script = Join-Path $PSScriptRoot "process_remaining_samples.py"
$Arguments = @($Script, "--data-root", $DataRoot, "--reference-dir", $ReferenceDir, "--output-root", $OutputRoot)

if ($ProcessScope -eq "all") {
    $Arguments += "--all-samples"
}
elseif ($ProcessScope -eq "single") {
    $Arguments += @("--sample", $SingleSample)
}
else {
    throw '$ProcessScope must be "all" or "single"'
}
foreach ($SampleName in $SkipSamples) {
    $Arguments += @("--skip", $SampleName)
}
if ($WithRelativeDetrend) { $Arguments += "--with-relative-detrend" }
if ($WithSelfCorrection) { $Arguments += "--with-self-correction" }
if ($MaskUnwrappedPhase) {
    $Arguments += @("--mask-unwrapped-phase", "--valid-mask-threshold", [string]$ValidMaskThreshold)
}
if ($RunDisplacementMerge) {
    $Arguments += @("--with-displacement-merge", "--merge-displacement-source", $DisplacementMergeSource)
}
if (-not $RunDirectStrainMerge) { $Arguments += "--skip-direct-merge" }
if ($MergeRemoveAmorphous) { $Arguments += "--merge-remove-amorphous" }
if ($MergeTrimSeams) {
    $Arguments += @("--merge-trim-seams", "--merge-seam-trim-nm", [string]$MergeSeamTrimNm)
}
if ($MergeStrainOnly) { $Arguments += "--merge-strain-only" }
$Arguments += @("--strain-vmin", [string]$StrainVmin, "--strain-vmax", [string]$StrainVmax)
if (-not $CleanIntermediateData) { $Arguments += "--keep-npy" }
if ($IncludeReferenceNpyInCleanup) { $Arguments += "--include-reference-npy" }

Push-Location $Workspace
try {
    & $Python @Arguments
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
