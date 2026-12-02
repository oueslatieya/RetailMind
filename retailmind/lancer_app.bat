@echo off
REM Lance l'application RetailMind avec le Python de l'environnement virtuel.
REM Fonctionne depuis n'importe quel dossier (double-clic ou terminal).
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERREUR] Environnement virtuel introuvable : .venv
    echo Creez-le avec :  py -3.12 -m venv .venv
    echo Puis installez :  .venv\Scripts\python.exe -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo Lancement de RetailMind sur http://localhost:8502 ...
echo (Ctrl+C pour arreter)
REM headless = pas de question "Email" au premier lancement ; on ouvre le navigateur nous-memes
start "" cmd /c "timeout /t 4 >nul & start http://localhost:8502"
".venv\Scripts\python.exe" -m streamlit run app\main.py --server.headless true --browser.gatherUsageStats false
pause
