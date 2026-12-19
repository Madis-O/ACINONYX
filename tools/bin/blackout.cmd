:: blackout.cmd  type blackout in any terminal
:: black screen + keep awake + ASUS burn-in video quiet. any key or click and its gone
@echo off
start "" "%~dp0..\..\.venv\Scripts\pythonw.exe" "%~dp0..\..\train\blackout.pyw"
