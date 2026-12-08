# Windows version of dl_dataset_and_models.sh (run from the repository root):
#   powershell -ExecutionPolicy Bypass -File dl_dataset_and_models.ps1
$ErrorActionPreference = "Stop"
$archive = "deepbach_pytorch_resources.tar.gz"
Invoke-WebRequest -Uri "https://www.dropbox.com/s/iuz4ml857ycyyat/deepbach_pytorch_resources.tar.gz?dl=1" -OutFile $archive
tar -xzf $archive
Move-Item resources\dataset_cache DatasetManager\dataset_cache
Move-Item resources\models models
Remove-Item -Recurse -Force resources
Remove-Item $archive
Write-Host "Dataset cache and pretrained models installed."
