"""
nmrdata.py - NMR spectra in memory and the readers that load them.

    Spectrum1D      one 1D spectrum: ppm axis (falling, as NMR is drawn), real (and imaginary) points, parameters
    Spectrum2D      one 2D spectrum: F2 (direct, x) and F1 (indirect, y) ppm axes and the real matrix
    load(path)      a Spectrum1D / Spectrum2D from a file or experiment folder (Bruker, JCAMP-DX, Varian, CSV)
    scan(folder)    the experiments found under a folder: a list of Experiment (no data read yet)

Formats:
    Bruker TopSpin  an experiment folder (<name>/<expno>/acqus) with pdata/<procno>/1r, 1i (1D) or 2rr (2D) as TopSpin
                    processed it; without pdata the 1D FID (fid) is processed here (processing.process_fid).
    JCAMP-DX        .jdx / .dx 1D spectra (XYDATA in AFFN or the compressed ASDF forms, or NTUPLES real + imaginary),
                    as exported by TopSpin, Mnova and most other programs.
    Varian/Agilent  a .fid folder (fid + procpar), 1D only.
    Text            two columns ppm, intensity (.csv, .txt, .tsv).
"""
import glob
import os
import re
from dataclasses import dataclass, field

import numpy as np

# --------------------------------------------------------------------------------------------- data
NUCLEUS_RE = re.compile(r'^(\d+)([A-Z][a-z]?)$')


@dataclass
class Spectrum1D:
    ppm: np.ndarray                                         # falling (index 0 = the left edge of the plot)
    real: np.ndarray
    imag: np.ndarray = None                                 # None: no phasing possible
    name: str = ''
    path: str = ''
    nucleus: str = '1H'
    sf: float = 0.0                                         # spectrometer frequency of this nucleus (MHz), for Hz <-> ppm
    params: dict = field(default_factory=dict)              # acquisition parameters (acqus or the JCAMP header)
    info: dict = field(default_factory=dict)                # what the experiment list shows: title, pulse program ...
    fid: np.ndarray = None                                  # the raw complex FID, when there is one (reprocessing)
    proc: dict = field(default_factory=dict)                # the processing that made real/imag (processing.DEFAULTS)
    kind: str = '1d'

    @property
    def hz_per_point(self):
        return abs(self.ppm[1] - self.ppm[0]) * self.sf if len(self.ppm) > 1 and self.sf else 0.0


@dataclass
class Spectrum2D:
    ppm2: np.ndarray                                        # F2, the direct dimension (x axis), falling
    ppm1: np.ndarray                                        # F1, the indirect dimension (y axis), falling
    data: np.ndarray                                        # shape (len(ppm1), len(ppm2))
    name: str = ''
    path: str = ''
    nuclei: tuple = ('1H', '1H')                            # (F2, F1)
    sf: tuple = (0.0, 0.0)
    params: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    levels: np.ndarray = None                               # the contour levels TopSpin saved (clevels), if any
    proc: dict = field(default_factory=dict)                # processing used, when made here from the ser file
    kind: str = '2d'


@dataclass
class Experiment:
    """One entry of the experiment list (scan): enough to show and sort it without reading the data."""
    path: str                                               # what load() takes
    name: str                                               # e.g. "ParentBeet / 2"
    expno: str = ''
    title: str = ''
    pulprog: str = ''
    nucleus: str = ''
    nucleus2: str = ''                                      # the F1 nucleus of a 2D
    solvent: str = ''
    temperature: float = None                               # deg C
    kind: str = '1d'                                        # '1d' or '2d'
    date: float = None                                      # seconds since 1970

    @property
    def label(self):
        return experiment_label(self)


def experiment_type(pulprog, kind, nucleus='', nucleus2=''):
    """A short readable name for the experiment: 1H, 13C, COSY, HSQC, HMBC, NOESY, TOCSY ..."""
    p = (pulprog or '').lower()
    if kind == '2d':
        import relax
        rk = relax.kind_of({'PULPROG': p})
        if rk:
            return rk                                       # a T1 / T2 series (pseudo-2D)
        for key, name in (('hsqc', 'HSQC'), ('hmqc', 'HMQC'), ('hmbc', 'HMBC'), ('cosy', 'COSY'), ('noesy', 'NOESY'),
                          ('roesy', 'ROESY'), ('tocsy', 'TOCSY'), ('mlev', 'TOCSY'), ('dipsi', 'TOCSY'),
                          ('ledbp', 'DOSY'), ('stebp', 'DOSY'), ('jres', 'J-res'), ('inadeq', 'INADEQUATE')):
            if key in p:
                return name
        return '2D'
    if 'dept' in p:
        return 'DEPT-135' if '135' in p else 'DEPT'
    if 'apt' in p or 'jmod' in p:
        return 'APT'
    if 'noesy1d' in p or 'selno' in p:
        return '1D NOESY'
    if 'tocsy1d' in p or 'seltocsy' in p:
        return '1D TOCSY'
    return nucleus or '1D'


def experiment_label(e):
    bits = [experiment_type(e.pulprog, e.kind, e.nucleus, e.nucleus2)]
    if e.pulprog:
        bits.append(e.pulprog)
    if e.temperature is not None:
        bits.append(f'{e.temperature:.0f} °C')
    t = e.title.splitlines()[0].strip() if e.title else ''
    return f"{e.expno or e.name}  –  {'  '.join(bits)}" + (f'  –  {t}' if t else '')


# --------------------------------------------------------------------------------------------- JCAMP parameters
def _value(v):
    v = v.strip()
    if v.startswith('<') and v.endswith('>'):
        return v[1:-1]
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def read_jcamp_params(path):
    """The ##$KEY= value lines of a Bruker parameter file (acqus, procs ...) as a dict; arrays like (0..63) become
    lists. Keys without the $ too (##TITLE)."""
    out = {}
    with open(path, 'rb') as f:
        text = f.read().decode('latin-1')
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.startswith('##'):
            continue
        key, _, val = line[2:].partition('=')
        key = key.lstrip('$').strip()
        val = val.strip()
        m = re.match(r'^\((\d+)\.\.(\d+)\)$', val)
        if m:                                               # an array: the values follow on the next lines
            n = int(m.group(2)) - int(m.group(1)) + 1
            items = []
            while i < len(lines) and not lines[i].startswith('##') and len(items) < n:
                s = lines[i].strip()
                i += 1
                if s.startswith('$$'):
                    continue
                items += re.findall(r'<[^>]*>|\S+', s)
            out[key] = [_value(x) for x in items]
        elif val.startswith('<') and not val.endswith('>'):  # a string running over several lines
            parts = [val]
            while i < len(lines) and not lines[i].startswith('##'):
                parts.append(lines[i]); i += 1
                if parts[-1].rstrip().endswith('>'):
                    break
            out[key] = '\n'.join(parts).strip()[1:-1]
        else:
            out[key] = _value(val)
    return out


# --------------------------------------------------------------------------------------------- Bruker
def _text(path):
    try:
        with open(path, 'rb') as f:
            return f.read().decode('latin-1').strip()
    except OSError:
        return ''


def is_bruker_expt(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, 'acqus'))


def _bruker_expt_and_proc(path):
    """(experiment folder, procno folder or None) for a path that is an experiment folder, a pdata/<n> folder or one of
    the files in them."""
    p = os.path.abspath(path)
    if os.path.isfile(p):
        p = os.path.dirname(p)
    if os.path.basename(os.path.dirname(p)).lower() == 'pdata':
        return os.path.dirname(os.path.dirname(p)), p
    if is_bruker_expt(p):
        pdata = os.path.join(p, 'pdata')
        procs = sorted(glob.glob(os.path.join(pdata, '*', 'procs')),
                       key=lambda s: (not s.endswith(os.sep + '1' + os.sep + 'procs'), s))
        return p, (os.path.dirname(procs[0]) if procs else None)
    return None, None


def _temperature(acq):
    te = acq.get('TE')
    return round(float(te) - 273.15, 1) if isinstance(te, (int, float)) and te > 100 else None


def _nucleus(acq, n=1):
    nuc = acq.get(f'NUC{n}', '') or ''
    return nuc if NUCLEUS_RE.match(nuc) else ('1H' if n == 1 else '')


def bruker_experiment(path):
    """The Experiment entry for a Bruker experiment folder."""
    acq = read_jcamp_params(os.path.join(path, 'acqus'))
    expt, proc = _bruker_expt_and_proc(path)
    two_d = (os.path.isfile(os.path.join(path, 'acqu2s')) and
             (proc is None or os.path.isfile(os.path.join(proc, '2rr')) or not os.path.isfile(os.path.join(proc, '1r'))))
    title = _text(os.path.join(proc, 'title')) if proc else ''
    nuc2 = ''
    if two_d:
        try:
            nuc2 = _nucleus(read_jcamp_params(os.path.join(path, 'acqu2s')))
        except OSError:
            pass
    parent = os.path.basename(os.path.dirname(path))
    return Experiment(path=path, name=f'{parent} / {os.path.basename(path)}', expno=os.path.basename(path),
                      title=title, pulprog=str(acq.get('PULPROG', '')), nucleus=_nucleus(acq), nucleus2=nuc2,
                      solvent=str(acq.get('SOLVENT', '')), temperature=_temperature(acq),
                      kind='2d' if two_d else '1d', date=acq.get('DATE') if isinstance(acq.get('DATE'), (int, float)) else None)


def _read_binary(path, dtype_code, byteorder, count=None):
    endian = '>' if byteorder == 1 else '<'
    dt = np.dtype(endian + ('f8' if dtype_code == 2 else 'i4'))
    return np.fromfile(path, dtype=dt, count=-1 if count is None else count).astype(float)


def _ppm_axis(procs):
    si = int(procs['SI'])
    sw_ppm = float(procs['SW_p']) / float(procs['SF'])
    return float(procs['OFFSET']) - np.arange(si) * sw_ppm / si


def read_bruker_fid(expt, acq=None):
    """The complex FID of a 1D experiment (digital filter still in it; processing removes it with GRPDLY)."""
    acq = acq or read_jcamp_params(os.path.join(expt, 'acqus'))
    path = os.path.join(expt, 'fid')
    raw = _read_binary(path, acq.get('DTYPA', 0), acq.get('BYTORDA', 0))
    td = int(acq.get('TD', len(raw)))
    raw = raw[:td] if td <= len(raw) else raw
    raw = raw[:len(raw) // 2 * 2]
    return raw[0::2] + 1j * raw[1::2]


def group_delay(acq):
    """Points of the digital filter at the start of a Bruker FID (GRPDLY, or the classic DECIM / DSPFVS table)."""
    g = acq.get('GRPDLY', -1)
    if isinstance(g, (int, float)) and g >= 0:
        return float(g)
    table = {10: {2: 44.75, 3: 33.5, 4: 66.625, 6: 59.083, 8: 68.5625, 12: 60.375, 16: 69.53125, 24: 61.020833,
                  32: 70.015625, 48: 61.34375, 64: 70.2578125, 96: 61.505208, 128: 70.37890625, 192: 61.5859375,
                  256: 70.439453, 384: 61.626302, 512: 70.4697265625, 768: 61.646484, 1024: 70.48486328125,
                  1536: 61.656575, 2048: 70.492431640625},
             11: {2: 46.0, 3: 36.5, 4: 48.0, 6: 50.1667, 8: 53.25, 12: 69.5, 16: 72.25, 24: 70.1667, 32: 72.75,
                  48: 70.5, 64: 73.0, 96: 70.6667, 128: 72.5, 192: 71.3333, 256: 72.25, 384: 71.6667, 512: 72.125,
                  768: 71.8333, 1024: 72.0625, 1536: 71.9167, 2048: 72.03125},
             12: {2: 46.0, 3: 36.5, 4: 48.0, 6: 50.1667, 8: 53.25, 12: 69.5, 16: 71.625, 24: 70.1667, 32: 72.125,
                  48: 70.5, 64: 72.375, 96: 70.6667, 128: 72.5, 192: 71.3333, 256: 72.25, 384: 71.6667, 512: 72.125,
                  768: 71.8333, 1024: 72.0625, 1536: 71.9167, 2048: 72.03125}}
    try:
        return float(table[int(acq.get('DSPFVS'))][int(acq.get('DECIM'))])
    except (KeyError, TypeError, ValueError):
        return 0.0


def _read_bruker_2d(path, procs, proc2s):
    si2, si1 = int(procs['SI']), int(proc2s['SI'])
    x2 = int(procs.get('XDIM') or si2) or si2
    x1 = int(proc2s.get('XDIM') or si1) or si1
    flat = _read_binary(path, procs.get('DTYPP', 0), procs.get('BYTORDP', 0), count=si1 * si2)
    if flat.size < si1 * si2:
        raise ValueError(f'{os.path.basename(path)} is shorter than SI x SI ({flat.size} < {si1 * si2} points)')
    if x2 == si2 and x1 == si1:
        m = flat.reshape(si1, si2)
    else:                                                   # TopSpin stores the matrix in x1 x x2 tiles
        n1, n2 = si1 // x1, si2 // x2
        m = flat.reshape(n1, n2, x1, x2).transpose(0, 2, 1, 3).reshape(si1, si2)
    return m


def read_bruker(path):
    expt, proc = _bruker_expt_and_proc(path)
    if expt is None:
        raise ValueError(f'{path} is not a Bruker experiment folder (no acqus)')
    acq = read_jcamp_params(os.path.join(expt, 'acqus'))
    e = bruker_experiment(expt)
    info = dict(title=e.title, pulprog=e.pulprog, solvent=e.solvent, temperature=e.temperature,
                expno=e.expno, type=experiment_type(e.pulprog, e.kind, e.nucleus, e.nucleus2), date=e.date,
                ns=acq.get('NS'), instrument=acq.get('INSTRUM', ''), probe=acq.get('PROBHD', ''))
    name = e.name
    if proc and os.path.isfile(os.path.join(proc, '2rr')):
        procs = read_jcamp_params(os.path.join(proc, 'procs'))
        proc2s = read_jcamp_params(os.path.join(proc, 'proc2s'))
        m = _read_bruker_2d(os.path.join(proc, '2rr'), procs, proc2s) * 2.0 ** int(procs.get('NC_proc', 0))
        levels = None
        cl = os.path.join(proc, 'clevels')
        if os.path.isfile(cl):
            lv = np.array([v for v in read_jcamp_params(cl).get('LEVELS', []) if isinstance(v, (int, float)) and v],
                          float)
            levels = lv if lv.size else None              # already in the scaled (absolute) units
        try:
            nuc1 = _nucleus(read_jcamp_params(os.path.join(expt, 'acqu2s')))
        except OSError:
            nuc1 = ''
        if not nuc1:                                        # homonuclear: F1 is the same nucleus
            nuc1 = _nucleus(acq)
        return Spectrum2D(ppm2=_ppm_axis(procs), ppm1=_ppm_axis(proc2s), data=m, name=name, path=expt,
                          nuclei=(_nucleus(acq), nuc1), sf=(float(procs['SF']), float(proc2s['SF'])), params=acq,
                          info=info, levels=levels)
    if os.path.isfile(os.path.join(expt, 'acqu2s')) and not (proc and os.path.isfile(os.path.join(proc, '1r'))):
        return read_bruker_ser(expt, acq, e, info)
    fid = None
    if os.path.isfile(os.path.join(expt, 'fid')):
        try:
            fid = read_bruker_fid(expt, acq)
        except (OSError, ValueError):
            fid = None
    if proc and os.path.isfile(os.path.join(proc, '1r')):
        procs = read_jcamp_params(os.path.join(proc, 'procs'))
        scale = 2.0 ** int(procs.get('NC_proc', 0))
        si = int(procs['SI'])
        real = _read_binary(os.path.join(proc, '1r'), procs.get('DTYPP', 0), procs.get('BYTORDP', 0), si) * scale
        imag = None
        if os.path.isfile(os.path.join(proc, '1i')):
            # TopSpin's 1i has the opposite sign to the imaginary part of our own FT (checked on real data: r = -0.9998
            # against the FID processed here); turned round so phase, reference deconvolution etc. work the same way
            imag = -_read_binary(os.path.join(proc, '1i'), procs.get('DTYPP', 0), procs.get('BYTORDP', 0), si) * scale
            if imag.size != real.size:
                imag = None
        ppm = _ppm_axis(procs)[:real.size]
        wdw = {0: 'none', 1: 'em', 2: 'gm', 3: 'sine', 4: 'qsine'}.get(procs.get('WDW'), 'em')
        proc = dict(source='topspin', lb=float(procs.get('LB', 0) or 0), gb=float(procs.get('GB', 0) or 0),
                    window=wdw, ssb=float(procs.get('SSB', 0) or 0), si=si, ph0=float(procs.get('PHC0', 0) or 0),
                    ph1=float(procs.get('PHC1', 0) or 0), offset=float(procs['OFFSET']), sw_p=float(procs['SW_p']))
        acq['_SF'] = float(procs['SF'])
        return Spectrum1D(ppm=ppm, real=real, imag=imag, name=name, path=expt, nucleus=_nucleus(acq),
                          sf=float(procs['SF']), params=acq, info=info, fid=fid, proc=proc)
    if fid is None:
        raise ValueError(f'{name}: neither processed data (pdata/1/1r) nor an FID was found')
    import processing
    s = Spectrum1D(ppm=np.zeros(0), real=np.zeros(0), name=name, path=expt, nucleus=_nucleus(acq),
                   sf=float(acq.get('BF1') or acq.get('SFO1')), params=acq, info=info, fid=fid)
    opts = dict(processing.DEFAULTS, auto_phase=True)
    if proc and os.path.isfile(os.path.join(proc, 'procs')):
        # TopSpin's own processing parameters are there (only the spectrum is missing): use them as 'efp' would
        pr = read_jcamp_params(os.path.join(proc, 'procs'))
        wdw = {0: 'none', 1: 'em', 2: 'gm', 3: 'sine', 4: 'qsine'}.get(pr.get('WDW'), 'em')
        opts.update(window=wdw, lb=float(pr.get('LB', 0.3) or 0), gb=float(pr.get('GB', 0) or 0),
                    ssb=float(pr.get('SSB', 0) or 0), si=int(pr.get('SI', 0) or 0))
        if pr.get('PHC0') or pr.get('PHC1'):
            opts.update(auto_phase=False, ph0=float(pr.get('PHC0', 0)), ph1=float(pr.get('PHC1', 0)))
        if pr.get('SF'):
            acq['_SF'] = float(pr['SF'])
    processing.reprocess(s, opts)
    s.proc['from_procs'] = bool(proc)
    return s


def read_bruker_ser(expt, acq, e, info, opts=None):
    """A raw 2D experiment (ser, no TopSpin processing) processed here (nmr2d.process_ser)."""
    import nmr2d
    if nmr2d.ser_path(expt) is None:
        raise ValueError(f'{e.name}: a 2D experiment with neither processed data (pdata/1/2rr) nor a ser file')
    data, ppm2, ppm1, sf, used = nmr2d.process_ser(expt, opts)
    try:
        nuc1 = _nucleus(read_jcamp_params(os.path.join(expt, 'acqu2s')))
    except OSError:
        nuc1 = ''
    if not nuc1:
        nuc1 = _nucleus(acq)
    s = Spectrum2D(ppm2=ppm2, ppm1=ppm1, data=data, name=e.name, path=expt, nuclei=(_nucleus(acq), nuc1), sf=sf,
                   params=acq, info=dict(info, processed='here'), levels=None)
    s.proc = used
    return s


def bruker_fid_axis(acq, si, sf=None):
    """ppm axis of an FID processed here: the carrier SFO1 against SF (TopSpin's procs SF, which carries its
    referencing; BF1 when there is none), width SW_h."""
    sfo1 = float(acq['SFO1'])
    sf = float(sf or acq.get('BF1') or sfo1)
    sw_h = float(acq['SW_h'])
    centre = (sfo1 - sf) * 1e6 / sf                         # ppm of the carrier
    return centre + sw_h / sf / 2 - np.arange(si) * sw_h / sf / si


# --------------------------------------------------------------------------------------------- JCAMP-DX spectra
_SQZ = {c: (i + 1) for i, c in enumerate('ABCDEFGHI')}
_SQZ.update({c: -(i + 1) for i, c in enumerate('abcdefghi')})
_SQZ['@'] = 0
_DIF = {c: (i + 1) for i, c in enumerate('JKLMNOPQR')}
_DIF.update({c: -(i + 1) for i, c in enumerate('jklmnopqr')})
_DIF['%'] = 0
_DUP = {c: i + 1 for i, c in enumerate('STUVWXYZ', start=1)}
_DUP['s'] = 9
_TOKEN = re.compile(r'([@A-Ia-i%J-Rj-rS-Zs]\d*|[+-]?\d+\.?\d*(?:[Ee][+-]?\d+)?|[+-]?\.\d+(?:[Ee][+-]?\d+)?|\?)')
_TOKEN_ASDF = re.compile(r'([@A-Ia-i%J-Rj-rS-Zs]\d*|[+-]?\d+\.?\d*|[+-]?\.\d+|\?)')
_ASDF_CHARS = re.compile(r'[@A-DF-Za-df-z%]')


def decode_asdf_line(line):
    """The numbers of one (X++(Y..Y)) data line, in AFFN or ASDF (SQZ / DIF / DUP) form; the first is the X value.
    Returns (values, last_was_dif)."""
    vals, last_dif, prev_tok = [], False, None
    text = line.split('$$')[0]
    pattern = _TOKEN_ASDF if _ASDF_CHARS.search(text) else _TOKEN      # compressed: no exponents (E is a digit)
    for tok in pattern.findall(text):
        c = tok[0]
        if tok == '?':
            vals.append(np.nan); last_dif = False; prev_tok = None
        elif c in _SQZ:
            vals.append(_num(_SQZ, tok)); last_dif = False; prev_tok = ('v', vals[-1])
        elif c in _DIF:
            d = _num(_DIF, tok)
            vals.append(vals[-1] + d); last_dif = True; prev_tok = ('d', d)
        elif c in _DUP:
            n = _num(_DUP, tok) - 1
            for _ in range(int(n)):
                if prev_tok and prev_tok[0] == 'd':
                    vals.append(vals[-1] + prev_tok[1])
                else:
                    vals.append(vals[-1])
        else:
            vals.append(float(tok)); last_dif = False; prev_tok = ('v', vals[-1])
    return vals, last_dif


def _num(table, tok):
    """The value of a pseudo-digit token: its first character carries the first digit (and sign), the rest are digits."""
    first = table[tok[0]]
    rest = tok[1:]
    if not rest:
        return float(first)
    sign = -1 if first < 0 else 1
    return float(sign * int(str(abs(first)) + rest))


def _jcamp_blocks(text):
    """(labels dict, list of (label, data lines)) for each ##DATA-like block of a JCAMP-DX file."""
    labels, data = {}, []
    cur_key, cur_lines = None, None
    for raw in text.splitlines():
        line = raw.rstrip()
        if line.startswith('##'):
            if cur_key is not None:
                data.append((cur_key, cur_lines))
                cur_key = None
            key, _, val = line[2:].partition('=')
            k = re.sub(r'[\s\-_/]', '', key).upper()
            if k in ('XYDATA', 'DATATABLE', 'XYPOINTS', 'PEAKTABLE'):
                cur_key, cur_lines = (k, val.strip()), []
            else:
                if k in labels and k in ('PAGE', 'FIRST', 'LAST', 'FACTOR', 'UNITS', 'SYMBOL', 'VARNAME', 'VARTYPE',
                                         'VARFORM', 'VARDIM', 'MIN', 'MAX'):
                    labels.setdefault('_pages', []).append((k, val.strip()))
                labels.setdefault(k, val.strip())
                if k == 'PAGE':
                    data.append(('PAGE', val.strip()))
        elif cur_key is not None:
            cur_lines.append(line)
    if cur_key is not None:
        data.append((cur_key, cur_lines))
    return labels, data


def _decode_xy(lines, firstx, lastx, npoints, xfactor, yfactor):
    """Y values of (X++(Y..Y)) lines. After a line that ends in DIF form, the next line starts with a check value
    (the same Y again), which is dropped."""
    out, prev_dif = [], False
    for line in lines:
        if not line.strip() or line.lstrip().startswith('$$'):
            continue
        vals, last_dif = decode_asdf_line(line)
        if len(vals) < 2:
            continue
        yv = vals[1:]
        if prev_dif and out:
            yv = yv[1:]
        out.extend(yv)
        prev_dif = last_dif
    y = np.array(out, float) * yfactor
    n = len(y) if not npoints else min(int(npoints), len(y))
    y = y[:n]
    x = np.linspace(firstx, lastx, n) if n > 1 else np.array([firstx])
    return x, y


def _f(labels, key, default=None):
    v = labels.get(key)
    if v is None:
        return default
    try:
        return float(str(v).split(',')[0].strip())
    except ValueError:
        return default


def read_jcamp(path):
    with open(path, 'rb') as f:
        text = f.read().decode('latin-1')
    labels, blocks = _jcamp_blocks(text)
    title = labels.get('TITLE', os.path.basename(path))
    sf = _f(labels, '.OBSERVEFREQUENCY') or _f(labels, '$SFO1') or _f(labels, '$BF1') or 0.0
    nuc = (labels.get('.OBSERVENUCLEUS') or labels.get('$NUC1') or '1H').strip().strip('^<>')
    nuc = nuc if NUCLEUS_RE.match(nuc) else '1H'
    info = dict(title=title, solvent=labels.get('.SOLVENTNAME', labels.get('$SOLVENT', '')).strip('<>'),
                pulprog=labels.get('.PULSESEQUENCE', labels.get('$PULPROG', '')).strip('<>'), type=nuc)
    dtype = (labels.get('DATATYPE', '') + labels.get('DATACLASS', '')).upper()
    if 'NTUPLES' in labels or 'NTUPLES' in dtype:
        return _read_jcamp_ntuples(path, text, labels, sf, nuc, info)
    if 'FID' in dtype:
        raise ValueError(f'{os.path.basename(path)} holds an FID in JCAMP-DX; only spectra are read from JCAMP files')
    xy = [b for b in blocks if b[0] != 'PAGE' and b[0][0] in ('XYDATA', 'DATATABLE')]
    if not xy:
        xy = [b for b in blocks if b[0] != 'PAGE' and b[0][0] == 'XYPOINTS']
        if not xy:
            raise ValueError(f'{os.path.basename(path)}: no ##XYDATA in this JCAMP-DX file')
        pts = []
        for line in xy[0][1]:
            for pair in re.split(r'[;\s]+', line.strip()):
                if ',' in pair:
                    a, b = pair.split(',')[:2]
                    pts.append((float(a), float(b)))
        arr = np.array(pts)
        x, y = arr[:, 0] * (_f(labels, 'XFACTOR', 1.0)), arr[:, 1] * (_f(labels, 'YFACTOR', 1.0))
    else:
        x, y = _decode_xy(xy[0][1], _f(labels, 'FIRSTX'), _f(labels, 'LASTX'), _f(labels, 'NPOINTS'),
                          _f(labels, 'XFACTOR', 1.0), _f(labels, 'YFACTOR', 1.0))
    xunits = labels.get('XUNITS', 'PPM').upper()
    if 'HZ' in xunits:
        if not sf:
            raise ValueError(f'{os.path.basename(path)}: X is in Hz but the file gives no observe frequency')
        x = x / sf
        off = _f(labels, '$OFFSET') or _f(labels, '.SHIFTREFERENCE')
        if _f(labels, '$OFFSET') is not None and x.max() - x.min() > 0:
            x = x - x.max() + off
    order = np.argsort(x)[::-1]
    return Spectrum1D(ppm=x[order], real=y[order], name=os.path.splitext(os.path.basename(path))[0], path=path,
                      nucleus=nuc, sf=sf, params=labels, info=info, proc=dict(source='file'))


def _read_jcamp_ntuples(path, text, labels, sf, nuc, info):
    """NTUPLES (real + imaginary pages), the way TopSpin writes 1D spectra with tojdx."""
    def row(key):
        v = labels.get(key, '')
        return [s.strip() for s in v.split(',')]
    names = [s.upper() for s in row('SYMBOL')]
    firsts, lasts = row('FIRST'), row('LAST')
    factors = row('FACTOR')
    dims = row('VARDIM')
    units = [s.upper() for s in row('UNITS')]
    pages = re.split(r'^##PAGE=.*$', text, flags=re.M)[1:]
    arrays = {}
    for page in pages:
        m = re.search(r'^##DATA\s*TABLE=\s*\(?\s*\w*\+\+\s*\(\s*(\w+)', page, flags=re.M | re.I)
        if not m:
            continue
        sym = m.group(1).upper()
        body = page[m.end():].split('\n', 1)[1] if '\n' in page[m.end():] else ''
        body = re.split(r'^##', body, flags=re.M)[0]
        k = names.index(sym) if sym in names else 1
        x, y = _decode_xy(body.splitlines(), float(firsts[0]), float(lasts[0]), float(dims[k]) if k < len(dims) and
                          dims[k] else None, 1.0, float(factors[k]) if k < len(factors) and factors[k] else 1.0)
        arrays[sym] = (x, y)
    if not arrays:
        raise ValueError(f'{os.path.basename(path)}: no data pages found in the NTUPLES')
    syms = list(arrays)
    real_key = next((s for s in syms if s.startswith('R')), syms[0])
    imag_key = next((s for s in syms if s.startswith('I')), None)
    x, real = arrays[real_key]
    imag = arrays[imag_key][1] if imag_key else None
    xunit = units[0] if units else 'HZ'
    if 'HZ' in xunit:
        x = x / sf if sf else x
        off = _f(labels, '$OFFSET')
        if off is not None:
            x = x - x.max() + off
    order = np.argsort(x)[::-1]
    return Spectrum1D(ppm=x[order], real=real[order], imag=None if imag is None or imag.size != real.size else
                      imag[order], name=os.path.splitext(os.path.basename(path))[0], path=path, nucleus=nuc, sf=sf,
                      params=labels, info=info, proc=dict(source='file'))


# --------------------------------------------------------------------------------------------- Varian / Agilent
def read_procpar(path):
    """procpar as {name: [values]} (strings unquoted)."""
    out = {}
    with open(path, 'rb') as f:
        lines = f.read().decode('latin-1').splitlines()
    i = 0
    while i < len(lines):
        head = lines[i].split()
        i += 1
        if len(head) < 2 or i >= len(lines):
            continue
        name, subtype = head[0], int(head[1]) if head[1].isdigit() else 0
        vals_line = lines[i]; i += 1
        parts = vals_line.split(None, 1)
        try:
            n = int(parts[0])
        except (ValueError, IndexError):
            continue
        if subtype in (2, 4):                               # strings, one per line after the first
            vals = re.findall(r'"([^"]*)"', parts[1] if len(parts) > 1 else '')
            while len(vals) < n and i < len(lines):
                vals += re.findall(r'"([^"]*)"', lines[i]); i += 1
        else:
            vals = [_value(v) for v in (parts[1].split() if len(parts) > 1 else [])]
        out[name] = vals
        if i < len(lines):                                  # the enumeration line
            i += 1
    return out


def read_varian(path):
    folder = path if os.path.isdir(path) else os.path.dirname(path)
    pp = read_procpar(os.path.join(folder, 'procpar'))
    with open(os.path.join(folder, 'fid'), 'rb') as f:
        head = np.frombuffer(f.read(32), '>i4')
        nblocks, ntraces, npts, ebytes, tbytes, bbytes = head[:6]
        status = int(np.frombuffer(head[6:7].tobytes(), '>i2')[1])
        f.seek(32 + 28)                                     # file header + the first block header
        dt = '>f4' if status & 0x8 else ('>i4' if ebytes == 4 else '>i2')
        raw = np.frombuffer(f.read(int(npts) * int(ebytes)), dt).astype(float)
    fid = raw[0::2] + 1j * raw[1::2]
    fid = np.conj(fid)                                      # Varian's sense of rotation is the opposite of Bruker's
    def g(k, d=0.0):
        v = pp.get(k)
        return v[0] if v else d
    sf = float(g('sfrq'))
    sw = float(g('sw'))
    nuc = str(g('tn', 'H1'))
    m = re.match(r'([A-Z][a-z]?)(\d+)', nuc)
    nuc = f'{m.group(2)}{m.group(1)}' if m else '1H'
    acq = dict(SW_h=sw, SFO1=sf, BF1=sf, TD=fid.size * 2, GRPDLY=0, NUC1=nuc)
    import processing
    name = os.path.splitext(os.path.basename(folder.rstrip('\\/')))[0]
    temp = g('temp', None)
    info = dict(title=str(g('samplename', '') or g('comment', '') or name), pulprog=str(g('seqfil', '')),
                solvent=str(g('solvent', '')), temperature=float(temp) if isinstance(temp, (int, float)) else None,
                type=nuc)
    s = Spectrum1D(ppm=np.zeros(0), real=np.zeros(0), name=name, path=folder, nucleus=nuc, sf=sf, params=acq,
                   info=info, fid=fid)
    s.params['_axis'] = dict(centre_hz=0.0, ref_ppm=None)
    rfl, rfp = float(g('rfl', 0) or 0), float(g('rfp', 0) or 0)
    s.params['_varian'] = dict(rfl=rfl, rfp=rfp, sw=sw)
    processing.reprocess(s, dict(processing.DEFAULTS, auto_phase=True))
    return s


def varian_axis(params, si):
    v = params['_varian']
    sw, sf = v['sw'], params['SFO1']
    # Varian: the right edge of the spectrum is at rfp - rfl (Hz) ... (rfl measured from the right edge)
    right_hz = v['rfp'] - v['rfl']
    hz = right_hz + sw - np.arange(si) * sw / si
    return hz / sf


# --------------------------------------------------------------------------------------------- text
def read_text(path):
    rows = []
    with open(path, 'rb') as f:
        text = f.read().decode('utf-8', errors='replace')
    for line in text.splitlines():
        parts = [p for p in re.split(r'[,;\t ]+', line.strip()) if p]
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0].replace(',', '.')), float(parts[1].replace(',', '.'))))
        except ValueError:
            continue
    if len(rows) < 10:
        raise ValueError(f'{os.path.basename(path)}: fewer than 10 rows of two numbers (ppm, intensity)')
    a = np.array(rows)
    order = np.argsort(a[:, 0])[::-1]
    return Spectrum1D(ppm=a[order, 0], real=a[order, 1], name=os.path.splitext(os.path.basename(path))[0], path=path,
                      info=dict(title=os.path.basename(path)), proc=dict(source='file'))


# --------------------------------------------------------------------------------------------- entry points
FILE_FILTER = ('NMR data (acqus fid 1r 2rr *.jdx *.dx *.jcamp procpar *.csv *.txt *.tsv);;'
               'Bruker (acqus fid 1r 2rr);;JCAMP-DX (*.jdx *.dx *.jcamp);;Varian / Agilent (procpar fid);;'
               'Text (*.csv *.txt *.tsv);;All files (*)')


def load(path):
    p = os.path.abspath(path)
    base = os.path.basename(p).lower()
    ext = os.path.splitext(base)[1]
    if ext in ('.jdx', '.dx', '.jcamp'):
        return read_jcamp(p)
    if ext in ('.csv', '.txt', '.tsv') and os.path.isfile(p):
        return read_text(p)
    folder = p if os.path.isdir(p) else os.path.dirname(p)
    if os.path.isfile(os.path.join(folder, 'procpar')):
        return read_varian(folder)
    expt, _proc = _bruker_expt_and_proc(p)
    if expt:
        return read_bruker(p)
    if base == 'acqus':
        return read_bruker(folder)
    raise ValueError(f'{os.path.basename(p)}: not a format this program reads '
                     '(Bruker experiment folder, JCAMP-DX, Varian/Agilent .fid folder, ppm/intensity text)')


def scan(folder, depth=4):
    """The experiments under folder (itself included), Bruker expno folders sorted by number; JCAMP / Varian files too."""
    out = []
    folder = os.path.abspath(folder)

    def walk(d, level):
        if is_bruker_expt(d):
            try:
                out.append(bruker_experiment(d))
            except (OSError, ValueError, KeyError):
                pass
            return
        if os.path.isfile(os.path.join(d, 'procpar')) and os.path.isfile(os.path.join(d, 'fid')):
            n = os.path.basename(d)
            out.append(Experiment(path=d, name=n, expno=n, title=n))
            return
        try:
            entries = sorted(os.scandir(d), key=lambda e: e.name)
        except OSError:
            return
        for e in entries:
            if e.is_file() and os.path.splitext(e.name)[1].lower() in ('.jdx', '.dx', '.jcamp'):
                out.append(Experiment(path=e.path, name=e.name, expno=os.path.splitext(e.name)[0], title=e.name))
        if level >= depth:
            return
        for e in entries:
            if e.is_dir() and e.name.lower() not in ('pdata', '__pycache__', '.git'):
                walk(e.path, level + 1)

    walk(folder, 0)

    def key(e):
        m = re.match(r'(\d+)', e.expno or '')
        return (os.path.dirname(e.path).lower(), int(m.group(1)) if m else 10 ** 9, e.expno)
    return sorted(out, key=key)
