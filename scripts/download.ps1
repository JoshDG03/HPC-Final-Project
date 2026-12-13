# Download only the two official labeled CSV partitions for academic research.
[CmdletBinding()]
param()
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$directory = Join-Path (Split-Path $PSScriptRoot) 'data/raw'
New-Item -Path $directory -ItemType Directory -Force | Out-Null
$share = 'https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS'
$site = 'https://unsw-my.sharepoint.com/personal/z5025758_ad_unsw_edu_au'
$folder = '/personal/z5025758_ad_unsw_edu_au/Documents/UNSW-NB15 dataset/CSV Files/Training and Testing Sets'
$webSession = New-Object Microsoft.PowerShell.Commands.WebRequestSession
$null = Invoke-WebRequest -UseBasicParsing -WebSession $webSession -Uri $share -TimeoutSec 90
$listUrl = $site + "/_api/web/GetFolderByServerRelativeUrl('$folder')/Files" + '?$select=Name,Length'
$files = (Invoke-RestMethod -Uri $listUrl -WebSession $webSession -Headers @{Accept='application/json;odata=nometadata'}).value
foreach ($split in 'training','testing') {
    $name = "UNSW_NB15_${split}-set.csv"
    $remote = @($files | Where-Object Name -eq $name)
    if ($remote.Count -ne 1) { throw "Missing $name in official CSV folder" }
    $target = Join-Path $directory $name
    if (Test-Path -LiteralPath $target) {
        Write-Output "Using existing $name. Preparation verifies its SHA-256."
        continue
    }
    $temporary = "$target.$([guid]::NewGuid()).part"
    $download = $site + "/_api/web/GetFileByServerRelativeUrl('$folder/$name')/" + '$value'
    try {
        Invoke-WebRequest -UseBasicParsing -WebSession $webSession -Uri $download -OutFile $temporary -TimeoutSec 180
        if ((Get-Item -LiteralPath $temporary).Length -ne [int64]$remote[0].Length) {
            throw "Incomplete download of $name"
        }
        [System.IO.File]::Move($temporary,$target)
        Write-Output "$name $((Get-FileHash -Algorithm SHA256 -LiteralPath $target).Hash)"
    } finally {
        if (Test-Path -LiteralPath $temporary) { Remove-Item -LiteralPath $temporary }
    }
}
