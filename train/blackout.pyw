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
r.focus_force()   # started from a terminal the terminal keeps the keyboard, grab it so a key press closes this
# ASUS Pixel Refresh is a Windows screen saver, and keep-awake doesn't stop screen savers. Windows asks the front window first
# (WM_SYSCOMMAND SC_SCREENSAVE), so while this black window is up it says no. hidden or closed = Pixel Refresh runs like normal
WNDPROC = ctypes.WINFUNCTYPE(ctypes.c_ssize_t, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t)
u32 = ctypes.windll.user32
u32.CallWindowProcW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
u32.CallWindowProcW.restype = ctypes.c_ssize_t
u32.SetWindowLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
u32.SetWindowLongPtrW.restype = ctypes.c_void_p
r.update_idletasks()
HWND = int(r.frame(), 16)


def no_saver(hwnd, msg, wp, lp):
    if msg == 0x0112 and (wp & 0xFFF0) == 0xF140 and r.state() != "withdrawn":   # WM_SYSCOMMAND, SC_SCREENSAVE
        return 0
    return u32.CallWindowProcW(OLD, hwnd, msg, wp, lp)


HOOK = WNDPROC(no_saver)   # keep a ref or python frees it and the window dies
OLD = u32.SetWindowLongPtrW(HWND, -4, ctypes.cast(HOOK, ctypes.c_void_p))   # GWLP_WNDPROC
if not OLD:
    raise SystemExit("couldn't hook the window, screen saver block is off")
# no Windows screen saver is set on this laptop, the burn-in video is ASUS's own app watching for idle. so while the black
# screen is up: a zero-distance mouse move every 60 s resets the idle clock (cursor doesn't move). hidden = no nudge, ASUS does its thing
class _MI(ctypes.Structure):
    _fields_ = [("dx", ctypes.c_long), ("dy", ctypes.c_long), ("data", ctypes.c_ulong), ("flags", ctypes.c_ulong),
                ("time", ctypes.c_ulong), ("extra", ctypes.c_size_t)]


class _IN(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("mi", _MI)]   # 40 bytes on x64, pad it and SendInput silently does nothing


def nudge():
    if r.state() != "withdrawn":
        i = _IN(0, _MI(0, 0, 0, 0x0001, 0, 0))   # INPUT_MOUSE, MOUSEEVENTF_MOVE by 0,0
        if u32.SendInput(1, ctypes.byref(i), ctypes.sizeof(_IN)) != 1:
            raise SystemExit("SendInput failed, ASUS burn-in video can come back")
    r.after(60000, nudge)


r.after(60000, nudge)
off = r.withdraw if PIDS else r.destroy      # watching runs: screen back, still awake. hold mode: done, Madis is back
r.bind("<Key>", lambda e: off())
r.bind("<Button>", lambda e: off())
r.after(2000, check)
r.mainloop()
