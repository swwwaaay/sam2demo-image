# ===========================================
# Windows PowerShell version of download.sh (safe UTF-8)
# ===========================================

$ErrorActionPreference = "Stop"

# ---- Create models directory ----
$destDir = "models"
if (!(Test-Path $destDir)) {
    New-Item -ItemType Directory -Force -Path $destDir | Out-Null
}

# ---- Model URLs ----
$urls = @(
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt",
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt",
    "https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt"
)

# ---- Download files ----
foreach ($url in $urls) {
    $fileName = Split-Path $url -Leaf
    $destFile = Join-Path $destDir $fileName
    Write-Host "`nDownloading $fileName ..."

    if (Get-Command curl -ErrorAction SilentlyContinue) {
        curl.exe -L $url -o $destFile
    } elseif (Get-Command wget -ErrorAction SilentlyContinue) {
        wget $url -O $destFile
    } else {
        Write-Host "Error: please install curl or wget."
        exit 1
    }

    if (!(Test-Path $destFile) -or ((Get-Item $destFile).Length -eq 0)) {
        Write-Host "Download failed: $destFile"
        exit 1
    }

    Write-Host "Downloaded successfully: $destFile"
}

Write-Host "`nAll model files downloaded successfully into: $destDir"

# ---- Clone or update the segment-anything-2-real-time repo ----
# 使用原始 SAM2 实时仓库，而不是你自己空的仓库
if (!(Test-Path "segment-anything-2-real-time")) {
    Write-Host "`nCloning segment-anything-2-real-time repository from Gy920..."
    git clone https://github.com/Gy920/segment-anything-2-real-time.git
} else {
    Write-Host "`nRepository already exists. Pulling latest changes from Gy920..."
    Set-Location "segment-anything-2-real-time"
    git pull https://github.com/Gy920/segment-anything-2-real-time.git main
    Set-Location ..
}

Write-Host "`nAll tasks completed successfully."
