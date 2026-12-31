param(
    [Parameter(Mandatory)][string]$VC,
    [string]$FontLicense="$PSScriptRoot\..\apps\desktop\assets\fonts\SourceHanSans-LICENSE.txt",
    [string]$Compiler="${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    [string]$Output="$PSScriptRoot\..\dist\release100",
    [string]$Flutter='flutter',
    [switch]$Offline
)
$ErrorActionPreference='Stop'
$VC=(Resolve-Path -LiteralPath $VC).Path
$Output=[IO.Path]::GetFullPath($Output)
if(Test-Path "$Output\DaguaBC-1.0.0-Windows-x64-Setup.exe"){throw 'Choose a new output directory'}
$pins=@{
    'libmpv-2.dll'='1E83192E78990C1EA0CEDBA7A0C4E942D2315DD79C92A1E4D9AF93E03BC94882'
    'runtime\bin\ffmpeg.exe'='A06F9DA312F8E1B5C230D5881E23D469BBBCEDD31EDF2869E4F2CCA79E963721'
    'runtime\bin\ffprobe.exe'='CBF69EB9CB1BD294634F04CC180BF28A007EA850DD1AB8CA13700F57580AED52'
    'runtime\python\python.exe'='9F29CE8B9A290E05E1878790493BD6396811EA1537D9B087448D18E947B0FAB3'
}
foreach($item in $pins.GetEnumerator()){
    if ((Get-FileHash -LiteralPath (Join-Path $VC $item.Key)).Hash -ne $item.Value){throw "Unexpected dependency: $($item.Key)"}
}
foreach($file in 'msvcp140.dll','vcruntime140.dll','vcruntime140_1.dll'){
    if ((Get-AuthenticodeSignature "$VC\$file").Status -ne 'Valid') { throw "Bad VC runtime: $file" }
}
Push-Location "$PSScriptRoot\..\apps\desktop"
try {
    $opts=@('--enforce-lockfile')
    if ($Offline) {$opts+='--offline'}
    & $Flutter --no-version-check pub get @opts
    if ($LASTEXITCODE) {throw 'Locked dependencies unavailable'}
    & $Flutter --no-version-check build windows --no-pub --release -t 'lib/auto_game.dart' --build-name=1.0.0 --build-number=34
    if ($LASTEXITCODE) {throw 'Desktop build failed'}
    $ui=(Resolve-Path 'build/windows/x64/runner/Release').Path
    if ((Get-Item "$ui\DaguaBC.exe").VersionInfo.ProductVersion -ne '1.0.0+34') {throw 'Unexpected shell version'}
} finally {Pop-Location}
& $Compiler /Qp "/O$Output" "/DUi=$ui" "/DPlaybackUi=$ui\data\app.so" "/DVC=$VC" "/DFontLicense=$FontLicense" "/DAssets=$ui\data\flutter_assets" "$PSScriptRoot\rc1.iss"
if($LASTEXITCODE){throw 'Installer build failed'}
Get-FileHash "$Output\DaguaBC-1.0.0-Windows-x64-Setup.exe"
