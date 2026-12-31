#define Rt ".tooling\auto-game\runtime"
[Setup]
AppId=DaGuaBasketballClip.DaguaBC.Desktop1
AppName=DaguaBC 1.0
AppVersion=1.0.0
VersionInfoVersion=1.0.0.34
AppPublisher=DaguaBC
AppPublisherURL=https://github.com/lten44/DaguaBC
DefaultDirName={localappdata}\Programs\DaguaBC-1.0
DefaultGroupName=DaguaBC 1.0
UninstallDisplayIcon={app}\DaguaBC.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
UsePreviousAppDir=no
DisableProgramGroupPage=yes
DisableDirPage=no
WizardStyle=modern
SolidCompression=yes
Compression=lzma2/fast
OutputBaseFilename=DaguaBC-1.0.0-Windows-x64-Setup
SetupIconFile=..\apps\desktop\windows\runner\resources\app_icon.ico
CloseApplications=no
CreateUninstallRegKey=not IsQA
[Languages]
Name: "chinesesimp"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
[Tasks]
Name: desktopicon; Description: "{cm:CreateDesktopIcon}"; Flags: unchecked
[Files]
Source: "..\docs\architecture\SQLITE_SCHEMA_V1.sql"; DestDir: "{app}\docs\architecture"; Flags: ignoreversion
Source: "..\{#Rt}\docs\architecture\SQLITE_SCHEMA_V1.sql"; DestDir: "{app}\{#Rt}\docs\architecture"; Flags: ignoreversion
Source: "..\{#Rt}\scripts\*.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "{#Ui}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs; Excludes: "libmpv-2.dll,engine\*,*.pdb,data\app.so,data\flutter_assets\*,*.onnx,*.pt"
Source: "{#VC}\libmpv-2.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#VC}\docs\libmpv-BUILDINFO.txt"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "{#VC}\docs\libmpv-licenses\*"; DestDir: "{app}\docs\libmpv-licenses"; Flags: ignoreversion recursesubdirs
Source: "{#VC}\docs\ffmpeg-licenses\*"; DestDir: "{app}\docs\ffmpeg-licenses"; Flags: ignoreversion recursesubdirs
Source: "{#Assets}\*"; DestDir: "{app}\data\flutter_assets"; Flags: ignoreversion recursesubdirs; Excludes: "*.onnx,*.pt"
Source: "{#PlaybackUi}"; DestDir: "{app}\data"; Flags: ignoreversion
Source: "..\docs\MODEL_AND_DATA_LICENSES.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\docs\RC1_LOCAL_MODELS.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\docs\WINDOWS_DISTRIBUTION.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\docs\RC1_BUILD.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "..\docs\THIRD_PARTY_NOTICES.md"; DestDir: "{app}\docs"; Flags: ignoreversion
Source: "{#VC}\*140*.dll"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\LICENSE"; DestDir: "{app}"
Source: "..\NOTICE"; DestDir: "{app}"
Source: "..\LICENSES\*.txt"; DestDir: "{app}\LICENSES"
Source: "{#FontLicense}"; DestDir: "{app}"
Source: "..\apps\desktop\pubspec.yaml"; DestDir: "{app}\apps\desktop"
Source: "rc1_uninstall.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "rc1_models.py"; DestDir: "{app}\scripts"
Source: "auto_game.py"; DestDir: "{app}\scripts"
Source: "inherit_projects.py"; DestDir: "{app}\scripts"
Source: "rc1_inherit.py"; DestDir: "{app}\scripts"
Source: "..\p2\auto_roi_capture.py"; DestDir: "{app}\p2"
Source: "..\p2\camera_displacement.py"; DestDir: "{app}\p2"
Source: "..\p2\hoop_candidates.py"; DestDir: "{app}\p2"
Source: "..\p2\hoop_timeline.py"; DestDir: "{app}\p2"
Source: "..\p3\event_ledger.py"; DestDir: "{app}\p3"
Source: "..\engine\python\basketball_engine\*.py"; DestDir: "{app}\engine\python\basketball_engine"; Flags: ignoreversion recursesubdirs
Source: "..\src\basketball_highlight\*.py"; DestDir: "{app}\src\basketball_highlight"; Flags: ignoreversion recursesubdirs
Source: "{#VC}\runtime\python\*"; DestDir: "{app}\{#Rt}\python"; Flags: ignoreversion recursesubdirs; Excludes: "__pycache__,*.pyc,*.pdb,*.pt,*.onnx,*.pth,*.tflite"
Source: "{#VC}\runtime\bin\ffprobe.exe"; DestDir: "{app}\{#Rt}\bin"; Flags: ignoreversion
Source: "{#VC}\runtime\bin\ffmpeg.exe"; DestDir: "{app}\{#Rt}\bin"; Flags: ignoreversion
Source: "..\engine\python\basketball_engine\*.py"; DestDir: "{app}\{#Rt}\engine\python\basketball_engine"; Flags: ignoreversion recursesubdirs
Source: "..\{#Rt}\src\*.py"; DestDir: "{app}\{#Rt}\src"; Flags: ignoreversion recursesubdirs
Source: "..\{#Rt}\scripts\*.py"; DestDir: "{app}\{#Rt}\scripts"; Flags: ignoreversion
[Icons]
Name: "{group}\DaguaBC 1.0"; Filename: "{app}\DaguaBC.exe"; WorkingDir: "{app}"; Check: not IsQA
Name: "{group}\接入旧版工程"; Filename: "{app}\{#Rt}\python\python.exe"; Parameters: "-I -B -X utf8 ""{app}\scripts\rc1_inherit.py"" --choose"; WorkingDir: "{app}"; Check: not IsQA
Name: "{userdesktop}\DaguaBC 1.0"; Filename: "{app}\DaguaBC.exe"; WorkingDir: "{app}"; Tasks: desktopicon; Check: not IsQA
[Run]
Filename: "{app}\{#Rt}\python\python.exe"; Parameters: "-I -B -X utf8 ""{app}\scripts\rc1_inherit.py"" --choose"; WorkingDir: "{app}"; Description: "接入旧版工程（选择工程库，保留原库）"; Flags: postinstall skipifsilent unchecked
Filename: "{app}\DaguaBC.exe"; WorkingDir: "{app}"; Description: "打开 DaguaBC 1.0"; Flags: nowait postinstall skipifsilent unchecked
[UninstallDelete]
Type: dirifempty; Name: "{app}\.tooling\auto-game\temp"
Type: dirifempty; Name: "{app}\.tooling\auto-game"
Type: dirifempty; Name: "{app}\.tooling"

[Code]
function IsQA: Boolean;
begin
  Result := WizardSilent and (ExpandConstant('{param:RC1QA|0}') = '1');
end;
function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := '';
  if DirExists(ExpandConstant('{app}')) and not DirExists(ExpandConstant('{app}\.tooling\auto-game\runtime')) and
     (FileExists(ExpandConstant('{app}\DaguaBC.exe')) or DirExists(ExpandConstant('{app}\runtime'))) then
    Result := '请另选独立安装目录，保留旧版本。';
end;

function RemoveCacheChosen: Boolean;
var
  Dialog: TSetupForm;
  Choice: TNewCheckBox;
  Info: TNewStaticText;
  Done: TNewButton;
begin
  Result := False;
  if UninstallSilent then Exit;
  Dialog := CreateCustomForm(ScaleX(430), ScaleY(161), False, True);
  try
    Dialog.Caption := 'DaguaBC · 卸载选项';
    Dialog.ClientWidth := ScaleX(430);
    Dialog.ClientHeight := ScaleY(161);
    Dialog.Position := poScreenCenter;
    Info := TNewStaticText.Create(Dialog);
    Info.Parent := Dialog;
    Info.SetBounds(ScaleX(18), ScaleY(16), ScaleX(396), ScaleY(25));
    Info.Caption := '工程、人工标注、原视频和导出的集锦都会保留。';
    Choice := TNewCheckBox.Create(Dialog);
    Choice.Parent := Dialog;
    Choice.SetBounds(ScaleX(18), ScaleY(47), ScaleX(390), ScaleY(23));
    Choice.Caption := '同时清除本机模型缓存和运行日志';
    Choice.Checked := False;
    Info := TNewStaticText.Create(Dialog);
    Info.Parent := Dialog;
    Info.SetBounds(ScaleX(18), ScaleY(77), ScaleX(396), ScaleY(25));
    Info.Caption := '其他版本也可能使用这些模型。清除后需要重新配置。';
    Done := TNewButton.Create(Dialog);
    Done.Parent := Dialog;
    Done.SetBounds(ScaleX(299), ScaleY(113), ScaleX(112), ScaleY(31));
    Done.Caption := '继续卸载';
    Done.Default := True;
    Done.ModalResult := mrOk;
    if Dialog.ShowModal = mrOk then Result := Choice.Checked;
  finally
    Dialog.Free;
  end;
end;

procedure CurUninstallStepChanged(Step: TUninstallStep);
var
  Status: Integer;
  Ran: Boolean;
begin
  if Step <> usUninstall then Exit;
  if not RemoveCacheChosen then Exit;
  Ran := Exec(ExpandConstant('{app}\{#Rt}\python\python.exe'),
    ExpandConstant('-I -S -B -X utf8 "{app}\scripts\rc1_uninstall.py" --confirmed'),
    ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Status);
  if (not Ran) or (Status <> 0) then
    MsgBox('部分缓存未清除。文件可能被占用、已更改或属于链接。工程和标注仍保留。', mbInformation, MB_OK);
end;

