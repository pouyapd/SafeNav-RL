"""keep_awake.py PID — asks Windows not to sleep while process PID runs and mains power is on. Changes no setting; ends with PID."""
import ctypes
import subprocess
import sys
import time

import psutil

while f'"{sys.argv[1]}"' in subprocess.run(["tasklist", "/FI", f"PID eq {sys.argv[1]}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout:
    bat = psutil.sensors_battery()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if bat is None or bat.power_plugged else 0x80000000)
    time.sleep(30)
