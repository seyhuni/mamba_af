@echo off
rem ---------------------------------------------------------------------------
rem  Reproduce the results of the study from the raw archives in VERI\.
rem
rem    reproduce.bat           full pipeline (GPU; several days of computation)
rem    reproduce.bat analiz    statistics, report, figures and manuscript check
rem                            from the stored predictions (no training)
rem
rem  Run in an Anaconda Prompt, in the project folder, with the environment
rem  active:   conda activate mlst
rem  Packages: requirements.txt (pip freeze of the environment that was used).
rem
rem  Every stage resumes: finished runs are skipped. The script stops at the
rem  first stage that fails.
rem
rem  Not repeated here, because they are dated records and not computations:
rem    - freezing the analysis plan and its amendments (src\freeze_plan.py);
rem    - the first search round of Phase 3 and the first run of Phase 4A, which
rem      are kept in results\faz3\ozet_tur1.json and results\faz4\.
rem
rem  The stages were run one by one during the study. This script chains the
rem  same commands; it has not yet been run from start to finish in one pass.
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

if /i "%1"=="analiz" goto analiz

echo [1/8] Faz 0: veri kopyalama, dogrulama, acma, kayit envanteri
python src\faz0_prepare_data.py || goto hata
python src\faz0_eda.py || goto hata

echo [2/8] Faz 2: on isleme, bolme, kontroller
python src\faz2_preprocess.py || goto hata
rem  without --write the stored split is compared with the rebuilt one, not rewritten
python src\faz2_make_splits.py || goto hata
python src\faz2_checks.py || goto hata

echo [3/8] Faz 3: temel modeller
python src\faz3_run.py || goto hata

echo [4/8] Faz 4A: durum-uzay modeli ve ablasyonlari (ikinci calistirma, plan 14.2)
python src\faz4_run.py --config configs\faz4_v2.json || goto hata

echo [5/8] Faz 4B: spiking ag, ablasyonlar, enerji tahmini
python src\faz4b_run.py || goto hata

echo [6/8] Faz 5: ic test ve dis veri tabanlarinda tahminler
python src\faz5_run.py || goto hata

:analiz
echo [7/8] Faz 5: istatistik ve rapor
python src\faz5_analiz.py || goto hata

echo [8/8] Faz 6: sekiller ve makale sayilarinin kontrolu
python src\faz6_sekiller.py || goto hata
python src\faz6_dogrula.py || goto hata

echo.
echo TAMAMLANDI. Rapor: docs\faz_5_rapor.md   Sekiller: figures\faz6\
exit /b 0

:hata
echo.
echo DURDU: yukaridaki adim hata verdi. Ekran ciktisini saklayin.
exit /b 1
