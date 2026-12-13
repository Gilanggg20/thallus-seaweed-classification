@echo off
setlocal
cd /d "%~dp0"
if not exist "model.zip" (
 echo Ekstrak seluruh folder Thallus dahulu. Biarkan model.zip di samping app.py.
 goto gagal
)
if exist ".venv\Scripts\python.exe" goto siap
py -3.12 -m venv .venv
if errorlevel 1 (
 echo Pasang Python 3.12 dengan Python Launcher terlebih dahulu.
 goto gagal
)
:siap
if exist ".venv\thallus.ok" goto mulai
echo Memasang paket. Pastikan internet terhubung.
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto gagal
echo siap>.venv\thallus.ok
:mulai
echo Buka http://localhost:8501 jika browser tidak terbuka otomatis.
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.serverAddress localhost
:gagal
pause
