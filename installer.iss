; Inno Setup script - builds Spinora_Setup.exe (a normal Windows installer wizard).
; Compiled by BUILD_INSTALLER.bat after PyInstaller has produced dist\Spinora\.
#define AppName "Spinora"
; the version comes from version.py (BUILD_INSTALLER.bat passes /DAppVersion=...); this is only the fallback
#ifndef AppVersion
#define AppVersion "0.3.3"
#endif
#define AppExe "Spinora.exe"

[Setup]
AppId={{366ECA1C-DC4D-443B-8DCC-6BB0B0C1BC74}
AppName={#AppName}
AppVersion={#AppVersion}
DefaultDirName={autopf}\Spinora
DefaultGroupName=Spinora
UninstallDisplayIcon={app}\{#AppExe}
SetupIconFile=spinora.ico
OutputDir=installer_output
OutputBaseFilename=Spinora_Setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
; installs for the current user without asking for an administrator password (the user can still choose "all users")
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
DisableProgramGroupPage=yes
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
#ifndef NOPT
Name: "ptbr"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
#endif

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"
Name: "assoc"; Description: "Open Spinora sessions (.spn) and JCAMP-DX spectra (.jdx, .dx) with Spinora when double-clicked"; GroupDescription: "File types:"

[Files]
Source: "dist\Spinora\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "README.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Spinora"; Filename: "{app}\{#AppExe}"
Name: "{autodesktop}\Spinora"; Filename: "{app}\{#AppExe}"; Tasks: desktopicon

[Registry]
Root: HKA; Subkey: "Software\Classes\.spn\OpenWithProgids"; ValueType: string; ValueName: "Spinora.spn"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.spn"; ValueType: string; ValueData: "Spinora session"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.spn\DefaultIcon"; ValueType: string; ValueData: "{app}\{#AppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.spn\shell\open\command"; ValueType: string; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.jdx\OpenWithProgids"; ValueType: string; ValueName: "Spinora.jdx"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.jdx"; ValueType: string; ValueData: "JCAMP-DX spectrum"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.jdx\DefaultIcon"; ValueType: string; ValueData: "{app}\{#AppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Spinora.jdx\shell\open\command"; ValueType: string; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\.dx\OpenWithProgids"; ValueType: string; ValueName: "Spinora.jdx"; ValueData: ""; Flags: uninsdeletevalue; Tasks: assoc
; "Open with Spinora" on folders (a Bruker run or experiment folder)
Root: HKA; Subkey: "Software\Classes\Directory\shell\Spinora"; ValueType: string; ValueData: "Open with Spinora"; Flags: uninsdeletekey; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Directory\shell\Spinora"; ValueType: string; ValueName: "Icon"; ValueData: "{app}\{#AppExe},0"; Tasks: assoc
Root: HKA; Subkey: "Software\Classes\Directory\shell\Spinora\command"; ValueType: string; ValueData: """{app}\{#AppExe}"" ""%1"""; Tasks: assoc

[Run]
Filename: "{app}\{#AppExe}"; Description: "Start Spinora now"; Flags: nowait postinstall skipifsilent
