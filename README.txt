Spinora - NMR spectrum viewer and processor
============================================

Run:   .venv\Scripts\python spinora.py [folder or file ...]
Tests: .venv\Scripts\python -m pytest tests          (set SPN_SAMPLES=<a folder of Bruker runs> for the real-data tests)

Opens
  Bruker TopSpin experiment folders (1D and 2D as TopSpin processed them, raw 1D FIDs processed here), JCAMP-DX,
  Varian/Agilent 1D, ppm/intensity text. Open a folder: every experiment in it is listed (type, pulse program,
  temperature, title); tick to show.

Processing - what was taken from TopSpin and MestReNova (their manuals on this PC) and how it was checked
  FID -> spectrum   digital filter (GRPDLY), windows (EM, GM, sine, sine squared), zero filling, first-point x 0.5;
                    the axis and PHC0/PHC1 follow TopSpin exactly: our FT of the FID matches TopSpin's 1r with
                    r = 0.9995. TopSpin's 1i is stored with the opposite sign; it is turned round when read.
  Phase             APKM, TopSpin's apkm, implemented from its manual (symmetric isolated peaks, signal and baseline
                    regions, PHC1 lock). On 36 of your spectra, spoiled at random: median 2 degrees from TopSpin's
                    own phase, 81 % within 5. Also minimum entropy (ACME, MestReNova "Min. entropy").
                    tools\bench_phase.py <folders> repeats the test.
  Baseline          Whittaker smoother through baseline points found by a wavelet-derivative detector (MestReNova,
                    Cobas et al. 2006) or TopSpin's abs rule - default: a point is baseline if either says so.
                    Also polynomial (TopSpin abs, ABSG 5), Bernstein polynomial, AsLS, arPLS, ablative (peak
                    clipping) and multipoint (cubic spline, segments, polynomial or Whittaker through picked points).
                    On synthetic rolls, ripples, humps and edge smiles the default stays within ~1 noise SD of the
                    true baseline, integrals within ~3 %. tools\bench_baseline.py repeats the test.
  Line shape        Reference deconvolution (Morris 1988; TopSpin refdcon, MestReNova Reference Deconvolution): a
                    clean singlet (TSP/DSS/TMS - with their 29Si and 13C satellites built into the ideal line -,
                    CHCl3 or any other) measures the shim distortion, which is then removed from every line.
                    Shows the line-shape figures (width at 50 / 0.55 / 0.11 % and asymmetry) before and after.
                    Undo restores the spectrum; sessions keep it.
  FID options       drift (DC) correction; backward linear prediction of the first points; forward linear
                    prediction to extend truncated FIDs (3-10x closer to the full FID than zero filling alone);
                    solvent signal suppression by low-frequency filtering (Marion et al. 1989) that leaves lines
                    farther than the set width untouched; Traficante, Lorentz-to-Gauss, Hanning, trapezoid windows.
  Line fitting      as MestReNova's GSD: every signal region (or the zoomed range) as a sum of pseudo-Voigt lines
                    on a straight baseline - lines found from the 2nd derivative (shoulders too), lines added where
                    the residual is largest, shift / width / height / area / Lorentz share of each line in the
                    "Fitted lines" table. Option: multiplets from the fitted lines (best after the line-shape
                    correction; lines closer than 3/4 of their width count as one).
  Unified scale     Process > Reference other nuclei from 1H: 13C, 15N, 31P ... spectra and 2D axes of the run
                    referenced from the 1H reference with the IUPAC frequency ratios (Xi; DSS in water, TMS else).
  Series            Analysis > Shifts across the series: every signal followed through the shown spectra by its
                    shape, against the internal TSP / DSS of each spectrum; slope in ppb/K and R2, plot, CSV.
  qNMR              Analysis > Concentrations from a standard: mM of every multiplet / integral from a standard of
                    known concentration (TSP / DSS 9 H).
  T1 / T2           Relaxation runs (t1ir, t1sr, cpmg ... with a ser file) show a T1 / T2 badge in the list:
                    double-click one (or Analysis > T1 / T2 relaxation, Ctrl+Shift+T). Every FID is transformed
                    alike, each signal is integrated and fitted (A - B exp(-t/T1)); table, curves, D1 advice for
                    qNMR, Copy / CSV / figure. Drag to add a signal, right-click to remove it. Untick a delay under
                    "Spectra used" to drop that spectrum from every fit; click a point of a curve to drop it for
                    that signal only (right-click for both choices); "Use all again" undoes it.
                    Phase: PH0 / PH1 boxes (one phase for every spectrum; PH1 turns about the selected
                    signal), Auto phase (water left out), Phase as read. Remove signal / Del / right-click
                    the table (also: remove all poor fits); Bring back removed undoes it.
                    Click a column heading to order the table by ppm, T1, error, R2, B/A or fit quality.
  Raw 2D            ser files processed here as TopSpin's xfb: QF / States / States-TPPI / echo-antiecho / TPPI,
                    windows per dimension, F1 linear prediction, automatic phase in both dimensions, hypercomplex
                    magnitude for HMBC / QF, non-uniformly sampled data reconstructed by iterative soft thresholding,
                    symmetrisation. Checked against TopSpin's own 2rr: COSY r = 0.997, HMBC 0.98, HSQC 0.94,
                    NOESY 0.90. All TopSpin example data (C:\Bruker\TopSpin4.5.0\examdata) opens.
  Settings          Process > Processing settings (Ctrl+Shift+E): every option on tabs (FID, window, transform,
                    phase, baseline, display: magnitude / power, smoothing, normalisation), apply to one or all
                    shown spectra, save / load templates; the same for 2D (2D page > Processing...).
  Structure         Structure > Paste structure (Ctrl+Shift+V) takes a drawing copied in Kekulex (or a SMILES when
                    RDKit is installed) onto the spectrum: drag to move, wheel to resize. Atoms are numbered (Kekulex
                    atom-map numbers when set). Assign mode (7): click an atom, then its signal - H-n / C-n appear on
                    the labels, in the tables and in the report line, the shift beside the atom. Right-click an atom
                    to change its number (assignments follow). Double-click the structure to edit it in Kekulex:
                    every save there, and closing it, updates the structure here (numbers kept by atom).
  Appearance        View > Appearance: fonts, sizes, line widths, colours (spectrum, labels, integrals,
                    multiplets, 2D contours), palettes, what is shown; kept between sessions.
  Checked against   MestReNova 14 on the same raw FID (menthyl anthranilate, TopSpin examdata): the aromatic
                    multiplets match (e.g. 7.23 ddd J = 8.5, 7.0, 1.7 Hz in both); automatic phase against the phases
                    Bruker stored with its 46 example spectra: median 2 degrees (toolsench_phase_bruker.py).
  Also              referencing (solvent incl. HDO vs temperature, TSP/TMS = 0, any signal; a whole run together),
                    peaks, integrals, multiplets (s, d, t, dd, td ... with J), the journal-style report line,
                    stacked series, 2D contours with projections and cross-peak picking, sessions (.spn), export.
