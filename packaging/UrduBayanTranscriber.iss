; Inno Setup script - wraps the PyInstaller build (packaging\dist\UrduBayanTranscriber)
; into a proper Windows installer with Start Menu/Desktop shortcuts and an uninstaller.
;
; Build with: iscc packaging\UrduBayanTranscriber.iss
; Output installer lands in: packaging\output\

#define MyAppName "Urdu Bayan Transcriber"
#define MyAppVersion "1.0.0"
#define MyAppExeName "UrduBayanTranscriber.exe"
#define MyAppSourceDir "dist\UrduBayanTranscriber"

[Setup]
AppId={{5B6F0E1A-6C6A-4B7A-9C1A-URDUBAYANTX01}}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
OutputDir=output
OutputBaseFilename=UrduBayanTranscriberSetup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Files]
Source: "{#MyAppSourceDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Clean up the app's own data folders on uninstall (settings, checkpoints, cached model).
; Explicitly listed rather than a blanket wipe, so nothing outside the app's own
; directories is ever touched.
Type: filesandordirs; Name: "{userappdata}\UrduBayanTranscriber"
Type: filesandordirs; Name: "{localappdata}\UrduBayanTranscriber"
