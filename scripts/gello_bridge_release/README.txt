GELLO bridge for Helm on Minerva, {version}
Built from ltrlabs/platform at {commit}.

The computer the GELLO leader arms are plugged into runs this bridge. It finds Minerva, gives Helm the leaders, and shows
an icon in the notification area.

ONE COMPUTER AT A TIME
  Minerva takes the newest bridge that connects and drops the one before. Two computers with the bridge running keep taking
  it from each other, and in a session that makes the arms hold. So before step 3, turn the bridge off on the computer that
  has it now:
    1. Click its icon and choose Pause. It lets go at once, until that computer restarts.
    2. To keep it off after a restart, in PowerShell as administrator:
         Disable-ScheduledTask -TaskName Minerva-GELLO-Bridge
       Enable-ScheduledTask brings it back.

1. WHAT THIS COMPUTER NEEDS
  - Windows 10 or 11, 64-bit Intel or AMD, and the internet while installing.
  - Python 3.12 from python.org, not from the Microsoft Store:  winget install -e --id Python.Python.3.12
  - The same network as Minerva, its access point, or a cable to it.

2. INSTALL
  Extract the whole ZIP, then double-click "Install GELLO bridge.bat". Windows asks for permission once. If it warns about
  a file from the internet, choose More info, then Run anyway. Run a newer release the same way to update.

3. AUTHORIZE IT ON MINERVA, ONCE FOR EACH COMPUTER
  The installer ends by showing this computer's public key. Until Minerva knows it, the bridge cannot connect. On Minerva,
  over SSH from a computer that may log in there:

    cd ~/minerva/current && PYTHONPATH=src python3 -m robot_platform.ops.helm_service authorize-bridge --name NAME --key "THE KEY"

  NAME is any name for this computer, like workshop-pc. The key may run Helm's relay and nothing else. It is also in
    %LOCALAPPDATA%\Minerva\keys\gello_bridge_ed25519.pub

4. CHECK
  The icon turns green, and Helm's GELLO light comes on. Then plug in the leaders: they are known by their USB serial
  numbers, so they work in any port. The icon's menu says what is missing, and opens the log.
