#blackout.pyw  Black screen + keep awake while long runs go
# Copy of Mac's blackout.pyw: full-screen black so the OLED pixels are off, Windows still counts the screen as on. plus it holds the laptop awake itself, so it works for colloc sweeps too, not just run.py.
# pythonw train/blackout.pyw              hold mode: black + awake until a key / click, no gaps between runs
# pythonw train/blackout.pyw <pid> [pid ...]  stays until ALL those processes are gone. key / click only drops the black screen, keep-awake stays on.
import ctypes
import sys
import tkinter as tk

PIDS = [int(p) for p in sys.argv[1:]]   # empty = hold mode
ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)   # CONTINUOUS | SYSTEM | DISPLAY, gone when this exits


def alive(pid):
    h = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)   # SYNCHRONIZE
    if not h:
        return False
    still = ctypes.windll.kernel32.WaitForSingleObject(h, 0) == 0x102   # WAIT_TIMEOUT = still running
    ctypes.windll.kernel32.CloseHandle(h)
    return still


def check():
    if PIDS and not any(alive(p) for p in PIDS):
        r.destroy()
        return
    r.after(2000, check)


r = tk.Tk()
r.attributes("-fullscreen", True)
r.attributes("-topmost", True)
r.configure(bg="black", cursor="none")
off = r.withdraw if PIDS else r.destroy      # watching runs: screen back, still awake. hold mode: done, Madis is back
r.bind("<Key>", lambda e: off())
r.bind("<Button>", lambda e: off())
r.after(2000, check)
r.mainloop()
