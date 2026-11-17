"""Rebuilds the Testudo shortcut in the project folder. Only needed if the project folder
or Python moves (the shortcut holds their full paths). Run it with the project's Python:
    .venv\\Scripts\\python launcher\\make_shortcuts.py"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The .venv's pythonw hands off to the main Python installation's pythonw, and the window
# belongs to that one. Pointing the shortcut straight at it lets Windows group the open
# window under the pinned shortcut instead of showing a second taskbar icon.
base = Path(getattr(sys, "_base_executable", sys.executable)).with_name("pythonw.exe")
if not base.exists():
    base = Path(sys.executable).with_name("pythonw.exe")

ps = f"""
$shell = New-Object -ComObject WScript.Shell
foreach ($place in @('{ROOT}')) {{
    $lnk = $shell.CreateShortcut((Join-Path $place 'Testudo.lnk'))
    $lnk.TargetPath = '{base}'
    $lnk.Arguments = '"{ROOT / 'launcher' / 'desktop.py'}"'
    $lnk.WorkingDirectory = '{ROOT}'
    $lnk.IconLocation = '{ROOT / 'assets' / 'testudo-app.ico'},0'
    $lnk.Description = 'Testudo: PrizePicks NBA lines, lineups and tracking'
    $lnk.Save()
}}
"""
subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
               check=True)
print("Rebuilt the Testudo shortcut in the project folder.")
