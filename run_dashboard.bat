@echo off
cd /d "%~dp0"
echo Menjalankan Dashboard Deteksi Berita Hoaks (BiLSTM)...
python -m streamlit run app.py
pause
