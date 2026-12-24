; Inno Setup 6 script for AETHER — Touchless Hand Gesture Control
; Produces a self-contained Windows Setup installer (AETHER-Setup.exe) that bundles
; the application, Python/Qt6/MediaPipe/OpenCV runtimes, fonts, model, and optional
; Visual C++ 2015-2022 x64 Redistributable check.

#ifndef MyAppVersion
  #define MyAppVersion "1.0.0"
#endif

#define MyAppName "AETHER"
#define MyAppPublisher "AETHER Project"
#define MyAppExeName "AETHER.exe"
#define MyAppAssocDesc "AETHER — Touchless Hand Gesture Control"
#define VCRedistPath "redist\vc_redist.x64.exe"
#define HasVCRedist FileExists(SourcePath + VCRedistPath)

[Setup]
AppId={{8E74A2B1-5C3D-4F92-9A61-D0E4C7B2F813}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} {#MyAppVersion}
AppPublisher={#MyAppPublisher}
VersionInfoVersion={#MyAppVersion}.0
VersionInfoDescription={#MyAppAssocDesc}
VersionInfoProductName={#MyAppName}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
AllowNoIcons=yes
LicenseFile=..\LICENSE
OutputDir=..\release
OutputBaseFilename=AETHER-Setup-{#MyAppVersion}-x64
SetupIconFile=..\assets\icons\aether.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
; Per-user install by default (no admin required); user can choose All Users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog commandline
CloseApplications=yes
CloseApplicationsFilter={#MyAppExeName}
RestartApplications=no
WizardStyle=modern
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
DisableProgramGroupPage=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: checkedonce
Name: "autostart"; Description: "Launch {#MyAppName} automatically when I sign in to Windows"; GroupDescription: "Startup options:"; Flags: unchecked

[Files]
Source: "..\dist\AETHER\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
#if HasVCRedist
Source: "{#VCRedistPath}"; DestDir: "{tmp}"; Flags: dontcopy
#endif

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Comment: "{#MyAppAssocDesc}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon; Comment: "{#MyAppAssocDesc}"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "{#MyAppName}"; ValueData: """{app}\{#MyAppExeName}"""; Flags: uninsdeletevalue; Tasks: autostart

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#StringChange(MyAppName, '&', '&&')}}"; Flags: nowait postinstall skipifsilent

[Code]
function VCRedistNeedsInstall: Boolean;
var
  Installed: Cardinal;
begin
  Result := True;
  if RegQueryDWordValue(HKLM64, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Installed', Installed) then
  begin
    if Installed = 1 then
      Result := False;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
#if HasVCRedist
var
  ResultCode: Integer;
#endif
begin
  if CurStep = ssPostInstall then
  begin
#if HasVCRedist
    if VCRedistNeedsInstall then
    begin
      Log('Visual C++ 2015-2022 x64 Redistributable not found; launching silent installer.');
      ExtractTemporaryFile('vc_redist.x64.exe');
      if not ShellExec('runas', ExpandConstant('{tmp}\vc_redist.x64.exe'),
                       '/install /quiet /norestart', '', SW_HIDE, ewWaitUntilTerminated, ResultCode) then
      begin
        Log('VC++ Redistributable launch failed or was declined (code ' + IntToStr(ResultCode) + ').');
      end
      else
      begin
        Log('VC++ Redistributable installer exited with code ' + IntToStr(ResultCode) + '.');
      end;
    end
    else
    begin
      Log('Visual C++ 2015-2022 x64 Redistributable is already installed.');
    end;
#endif
  end;
end;
