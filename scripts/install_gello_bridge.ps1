<#
.SYNOPSIS
Install or update the GELLO bridge on the operator PC, for Helm on Minerva (docs/architecture/HELM_ON_JETSON.md).

.DESCRIPTION
Run as the operator, not as administrator, on the PC the GELLO leader arms are plugged into:

    powershell -ExecutionPolicy Bypass -File install_gello_bridge.ps1 -Package gello-bridge-<commit>.zip

It checks every file of the package against its manifest, unpacks it into %LOCALAPPDATA%\Minerva, installs the
hash-locked dependencies (requirements\gello-bridge.lock) into a per-lock environment, makes the bridge's SSH key once,
and registers the task Minerva-GELLO-Bridge: the bridge without a window from startup, started again within a
minute if it ever stops. It also puts the bridge's icon in the notification area, from each logon (a shortcut in the
Startup folder, which Settings > Apps > Startup can switch off) and from the Start menu: the bridge itself runs outside
the desktop, where Windows shows no icon. Running it again with a newer package moves both to it. The bridge finds
Minerva by
itself (-Robot auto): on the tether or its access point at 10.42.0.1, else on the network (docs/development/
MINERVA_NETWORK.md); -Robot takes a fixed address instead.

The bridge's key does nothing until the Jetson authorizes it, for Helm's relay only, and only from the tether, the
access point or Minerva's network:
    cd ~/minerva/current && PYTHONPATH=src python3 -m robot_platform.ops.helm_service authorize-bridge --name <pc> --key "<the public key it prints>"
#>
[CmdletBinding(DefaultParameterSetName = 'Install')]
param(
    [Parameter(Mandatory = $true, ParameterSetName = 'Install')][string]$Package,
    [Parameter(ParameterSetName = 'Install')][string]$Robot = 'auto',
    [Parameter(ParameterSetName = 'Install')][string]$Python = '',
    # The installer's own, as administrator: end every bridge run from this folder, and nothing else.
    [Parameter(Mandatory = $true, ParameterSetName = 'End')][string]$EndBridgesOf
)
$ErrorActionPreference = 'Stop'
if ($EndBridgesOf) {
    foreach ($process in @(Get-CimInstance Win32_Process | Where-Object {
        $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine.Contains($EndBridgesOf) -and
        $_.CommandLine -match '-m robot_platform\.teleop\.gello_bridge|Run-GelloBridge\.ps1' })) {
        & taskkill.exe /F /T /PID $process.ProcessId | Out-Null
    }
    exit 0
}
$base = Join-Path $env:LOCALAPPDATA 'Minerva'
$taskName = 'Minerva-GELLO-Bridge'
$control = Join-Path $base 'run'  # Where the bridge and its icon meet (teleop.gello_desk).
New-Item -ItemType Directory -Force -Path $base, (Join-Path $base 'logs'), (Join-Path $base 'keys'), $control | Out-Null

# Never under a session: ending the bridge would leave the arms holding.
$statusFile = Join-Path $control 'status.json'
if (Test-Path -LiteralPath $statusFile) {
    $status = Get-Content -LiteralPath $statusFile -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($status.leaders -eq 'session' -and [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - $status.at -lt 15) {
        throw 'A teleop session is using the leaders: stop it in Helm, then install'
    }
}

# The package: every file as its manifest lists it, nothing else.
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Package))
try {
    $entry = $zip.GetEntry('gello-bridge.json')
    if (-not $entry) { throw 'Not a GELLO bridge package: no gello-bridge.json' }
    $reader = New-Object IO.StreamReader($entry.Open())
    $manifest = $reader.ReadToEnd() | ConvertFrom-Json
    $reader.Close()
} finally { $zip.Dispose() }
if ($manifest.kind -ne 'gello_bridge_package' -or $manifest.commit -notmatch '^[0-9a-f]{40}$') { throw 'Unexpected package manifest' }
$root = Join-Path $base ('gello-bridge-' + $manifest.commit.Substring(0, 10))
if (-not (Test-Path -LiteralPath $root)) {
    $partial = "$root.partial"
    if (Test-Path -LiteralPath $partial) { Remove-Item -Recurse -Force -LiteralPath $partial }
    [IO.Compression.ZipFile]::ExtractToDirectory((Resolve-Path -LiteralPath $Package), $partial)
    Rename-Item -LiteralPath $partial -NewName (Split-Path $root -Leaf)
}
$listed = @{}
foreach ($file in $manifest.files.PSObject.Properties) {
    $path = Join-Path $root $file.Name
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower() -ne $file.Value) { throw "Package file differs: $($file.Name)" }
    $listed[[IO.Path]::GetFullPath($path)] = $true
}
foreach ($file in Get-ChildItem -LiteralPath $root -Recurse -File) {
    if ($file.Name -ne 'gello-bridge.json' -and $file.FullName -notmatch '\\__pycache__\\' -and -not $listed[[IO.Path]::GetFullPath($file.FullName)]) {
        throw "Unexpected file in the package folder: $($file.FullName)"
    }
}

# Python 3.12 and the hash-locked dependencies, one environment per lock.
if (-not $Python) {
    $local = Join-Path $base 'Python312\python.exe'
    if (Test-Path -LiteralPath $local) { $Python = $local } else { $Python = (Get-Command python -ErrorAction Stop).Source }
}
$version = & $Python -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($version -ne '3.12') { throw "The bridge's lock is for Python 3.12; $Python is $version" }
$lock = Join-Path $root 'requirements\gello-bridge.lock'
$lockId = (Get-FileHash -LiteralPath $lock -Algorithm SHA256).Hash.ToLower().Substring(0, 12)
$venv = Join-Path $base "bridge-env-$lockId"
if (-not (Test-Path -LiteralPath (Join-Path $venv '.complete'))) {
    if (Test-Path -LiteralPath $venv) { Remove-Item -Recurse -Force -LiteralPath $venv }
    & $Python -m venv $venv
    if ($LASTEXITCODE) { throw 'Creating the environment failed' }
    & "$venv\Scripts\python.exe" -m pip --disable-pip-version-check install --require-hashes --only-binary=:all: -r $lock
    if ($LASTEXITCODE) { throw 'Installing the dependencies failed' }
    & "$venv\Scripts\python.exe" -m pip check
    if ($LASTEXITCODE) { throw 'The dependencies do not fit together' }
    Set-Content -LiteralPath (Join-Path $venv '.complete') -Value $lockId
}

# The bridge's SSH key, once, inheriting no access from its folder.
$key = Join-Path $base 'keys\gello_bridge_ed25519'
if (-not (Test-Path -LiteralPath $key)) {
    $keygen = Join-Path $env:WINDIR 'System32\OpenSSH\ssh-keygen.exe'
    if (-not (Test-Path -LiteralPath $keygen)) { throw 'ssh-keygen not found: add the Windows OpenSSH Client feature' }
    # Through Python: Windows PowerShell cannot pass ssh-keygen an empty passphrase reliably.
    & "$venv\Scripts\python.exe" -c "import subprocess, sys; subprocess.run([sys.argv[1], '-q', '-t', 'ed25519', '-N', '', '-C', sys.argv[2], '-f', sys.argv[3]], check=True)" $keygen "minerva-gello-bridge@$env:COMPUTERNAME" $key
    if ($LASTEXITCODE) { throw 'Making the bridge key failed' }
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent().Name
# icacls, not Set-Acl: a new ACL object makes Set-Acl write the audit list too, which an ordinary user may not.
& icacls.exe $key /inheritance:r /grant:r "${identity}:(F)" | Out-Null
if ($LASTEXITCODE) { throw 'Restricting the bridge key failed' }

# The runner the task starts: the bridge, writing its own log (Windows PowerShell would turn each redirected stderr
# line into an error record), started again if it ever exits (it reconnects to Helm by itself; this covers a crash).
$runner = Join-Path $base 'Run-GelloBridge.ps1'
$log = Join-Path $base 'logs\gello-bridge.log'
@"
`$env:PYTHONPATH = '$root\src'
`$env:PYTHONUNBUFFERED = '1'
Set-Location -LiteralPath '$root'
while (`$true) {
    & '$venv\Scripts\python.exe' -m robot_platform.teleop.gello_bridge --key '$key' --robot '$Robot' --log '$log' --control '$control'
    Add-Content -LiteralPath '$log' -Encoding ascii -Value "`$(Get-Date -Format s) the bridge exited (`$LASTEXITCODE); starting it again in 5 s"
    Start-Sleep -Seconds 5
}
"@ | Set-Content -LiteralPath $runner -Encoding UTF8

# The task, outside the desktop session: as this user without a window (S4U), from startup, and started again within a
# minute whenever it is not running (a watchdog trigger). In the desktop session the bridge died with the window
# Windows 11 showed for it or a console event (0xC000013A), which Task Scheduler's restart does not count as a failure.
if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
    # Outside the desktop Windows hides the bridge's command line and refuses to end it from here, so the search below
    # cannot see it, and stopping the task ends only its runner (2026-12-14). Note what the task started, by their
    # parents; then ask the bridge to end itself (teleop.gello_desk), and one too old for that, as administrator.
    $service = New-Object -ComObject Schedule.Service
    $service.Connect()
    $started = @(foreach ($instance in $service.GetFolder('\').GetTask($taskName).GetInstances(0)) { [int]$instance.EnginePID })
    $processes = @(Get-CimInstance Win32_Process)
    for ($n = 0; $n -lt $started.Count; $n++) {
        $started += @($processes | Where-Object { $_.ParentProcessId -eq $started[$n] -and $started -notcontains $_.ProcessId } |
            ForEach-Object { [int]$_.ProcessId })
    }
    $left = { @(if ($started) { Get-Process -Id $started -ErrorAction SilentlyContinue }) }
    $waited = { param($tenths) foreach ($n in 1..$tenths) { if (-not (& $left)) { break }; Start-Sleep -Milliseconds 100 } }
    Disable-ScheduledTask -TaskName $taskName | Out-Null  # Or its watchdog starts the next one meanwhile.
    try {
        Stop-ScheduledTask -TaskName $taskName
        $request = @{ schema = 1; do = 'end'; at = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() } | ConvertTo-Json -Compress
        [IO.File]::WriteAllText((Join-Path $control 'command.json'), $request)  # UTF-8 without a byte order mark.
        & $waited 80
        Remove-Item -LiteralPath (Join-Path $control 'command.json') -ErrorAction SilentlyContinue
        if (& $left) {
            Write-Host 'The bridge running now is too old to end itself. Windows asks for permission to end it.'
            Start-Process -FilePath powershell.exe -Verb RunAs -WindowStyle Hidden -Wait -ArgumentList (
                "-NoProfile -ExecutionPolicy Bypass -File `"$PSCommandPath`" -EndBridgesOf `"$base`"")
            & $waited 50
        }
        if (& $left) { throw "The bridge running now did not end (process $((& $left).Id -join ', '))" }
    } catch {
        Enable-ScheduledTask -TaskName $taskName | Out-Null
        throw
    }
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
}
# Stopping the task ends its runner, not the bridge it started: end every bridge (and leader link) run from this
# folder too, so only one ever holds the leader arms, and the icon of the earlier package.
$running = { @(Get-CimInstance Win32_Process | Where-Object {
    $_.ProcessId -ne $PID -and $_.CommandLine -and $_.CommandLine.Contains($base) -and
    ($_.CommandLine -match '-m robot_platform\.teleop\.gello_(bridge|tray)|--multiprocessing-fork|Run-GelloBridge\.ps1') }) }
foreach ($process in (& $running)) { Stop-Process -Id $process.ProcessId -Force -ErrorAction SilentlyContinue }
foreach ($n in 1..50) { if (-not (& $running)) { break }; Start-Sleep -Milliseconds 200 }
if (& $running) { throw 'An earlier bridge is still running; end it before installing' }
# Each install starts a fresh log (the bridge writes UTF-8); the last one is kept beside it.
if (Test-Path -LiteralPath $log) { Move-Item -LiteralPath $log -Destination "$log.$(Get-Date -Format yyyyMMddTHHmmss)" }
$exe = Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe'
$action = New-ScheduledTaskAction -Execute $exe -Argument "-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$runner`"" -WorkingDirectory $base
$watchdog = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 1)
$watchdog.Repetition.Duration = ''  # Repeat indefinitely.
$triggers = @((New-ScheduledTaskTrigger -AtStartup), $watchdog)
$principal = New-ScheduledTaskPrincipal -UserId $identity -LogonType S4U -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -ExecutionTimeLimit ([TimeSpan]::Zero) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $triggers -Principal $principal -Settings $settings -Description 'The GELLO bridge for Helm on Minerva: the leader arms and their link over the tether' | Out-Null
Start-ScheduledTask -TaskName $taskName

# The icon, in the operator's desktop: from each logon, from the Start menu, and now.
$icon = Join-Path $base 'gello-bridge.ico'
$source = Join-Path $root 'src'
Push-Location -LiteralPath $source  # -m finds the package in the working folder.
try { & "$venv\Scripts\python.exe" -m robot_platform.teleop.gello_tray --write-icon $icon } finally { Pop-Location }
if ($LASTEXITCODE) { throw 'Writing the icon failed' }
$shell = New-Object -ComObject WScript.Shell
foreach ($folder in 'Startup', 'Programs') {
    $shortcut = $shell.CreateShortcut((Join-Path ([Environment]::GetFolderPath($folder)) 'GELLO bridge.lnk'))
    $shortcut.TargetPath = "$venv\Scripts\pythonw.exe"
    $shortcut.Arguments = "-m robot_platform.teleop.gello_tray --control `"$control`" --log `"$log`""
    $shortcut.WorkingDirectory = $source
    $shortcut.IconLocation = $icon
    $shortcut.Description = 'The GELLO bridge for Helm on Minerva: its icon and menu'
    $shortcut.Save()
}
Start-Process -FilePath (Join-Path ([Environment]::GetFolderPath('Programs')) 'GELLO bridge.lnk')
Start-Sleep -Seconds 5

[pscustomobject]@{
    package     = $root
    commit      = $manifest.commit
    environment = $venv
    task        = (Get-ScheduledTask -TaskName $taskName).State.ToString()
    log         = $log
    icon        = @(Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -match 'robot_platform\.teleop\.gello_tray' }).Count -gt 0
    public_key  = (Get-Content -LiteralPath "$key.pub" -Raw).Trim()
    log_tail    = (Get-Content -LiteralPath $log -Tail 5 -ErrorAction SilentlyContinue) -join "`n"
} | ConvertTo-Json
