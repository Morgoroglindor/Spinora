"""
molecule.py - a structure pasted from Kekulex (or as SMILES when RDKit is there), numbered, drawn over a spectrum.

    Molecule.from_clipboard(mime_data)    Kekulex's own format ('application/x-structure-editor'), else SMILES text
    mol.numbers                           {atom id: number}: Kekulex atom-map numbers when set, else 1, 2, 3 ... over
                                          the heavy atoms in drawing order
    draw(ax, mol, highlight=..., labels=...)   the structure in an axes (an inset of the spectrum)

The drawing is a plain one (bonds, double / triple bonds, wedges, heteroatom labels with their hydrogens, charges);
Kekulex itself is the place to make figures.
"""
import json
import math

import numpy as np

KEKULEX_MIME = 'application/x-structure-editor'
VALENCE = {'C': 4, 'N': 3, 'O': 2, 'S': 2, 'P': 3, 'B': 3, 'F': 1, 'Cl': 1, 'Br': 1, 'I': 1, 'Si': 4, 'Se': 2, 'H': 1}
COLOURS = {'N': '#2C47C9', 'O': '#D21F1F', 'S': '#B58B00', 'P': '#D9730D', 'F': '#3C9A3C', 'Cl': '#3C9A3C',
           'Br': '#8B2E10', 'I': '#6A1F8A'}


class Molecule:
    def __init__(self, atoms, bonds, numbers=None, raw=None):
        self.atoms = atoms                                  # {id: dict(x, y, el, label, charge, hcount, map)}
        self.bonds = bonds                                  # [dict(a, b, order, stereo)]
        self.numbers = numbers or self.default_numbers()
        self.raw = raw                                      # the Kekulex drawing it came from (None: made here)

    # ---------------------------------------------------------------- reading
    @classmethod
    def from_kekulex(cls, d):
        atoms = {}
        for a in d.get('atoms', []):
            atoms[int(a['id'])] = dict(x=float(a['x']), y=-float(a['y']),      # Kekulex y grows downwards
                                       el=a.get('el', 'C'), label=a.get('label', '') or '',
                                       charge=int(a.get('charge', 0) or 0), hcount=a.get('hcount'),
                                       map=int(a.get('map', 0) or 0), iso=int(a.get('iso', 0) or 0))
        bonds = [dict(a=int(b['a']), b=int(b['b']), order=int(b.get('order', 1) or 1), stereo=b.get('stereo', '') or '')
                 for b in d.get('bonds', []) if int(b['a']) in atoms and int(b['b']) in atoms]
        if not atoms:
            raise ValueError('the clipboard holds no atoms')
        mol = cls(atoms, bonds)
        mol.raw = d                                         # Kekulex's own drawing, written back for editing
        return mol

    @classmethod
    def from_smiles(cls, smiles):
        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem
        except ImportError as e:
            raise ValueError('a SMILES needs RDKit to be drawn; copy the structure from Kekulex instead') from e
        m = Chem.MolFromSmiles(smiles.strip())
        if m is None:
            raise ValueError('not a SMILES')
        AllChem.Compute2DCoords(m)
        conf = m.GetConformer()
        atoms = {a.GetIdx(): dict(x=conf.GetAtomPosition(a.GetIdx()).x, y=conf.GetAtomPosition(a.GetIdx()).y,
                                  el=a.GetSymbol(), label='', charge=a.GetFormalCharge(), hcount=a.GetTotalNumHs(),
                                  map=a.GetAtomMapNum(), iso=0) for a in m.GetAtoms()}
        bonds = [dict(a=b.GetBeginAtomIdx(), b=b.GetEndAtomIdx(),
                      order=3 if b.GetBondTypeAsDouble() == 3 else 2 if b.GetBondTypeAsDouble() in (1.5, 2) and
                      b.GetBondTypeAsDouble() == 2 else 1, stereo='') for b in m.GetBonds()]
        Chem.Kekulize(m, clearAromaticFlags=True)
        for bd, b in zip(bonds, m.GetBonds()):
            bd['order'] = int(round(b.GetBondTypeAsDouble()))
        return cls(atoms, bonds)

    @classmethod
    def from_clipboard(cls, md):
        if md.hasFormat(KEKULEX_MIME):
            return cls.from_kekulex(json.loads(bytes(md.data(KEKULEX_MIME)).decode('utf-8')))
        if md.hasText() and md.text().strip():
            return cls.from_smiles(md.text())
        raise ValueError('the clipboard holds no structure (copy one in Kekulex)')

    # ---------------------------------------------------------------- data
    def to_dict(self):
        return dict(atoms={str(k): v for k, v in self.atoms.items()}, bonds=self.bonds,
                    numbers={str(k): v for k, v in self.numbers.items()}, raw=self.raw)

    @classmethod
    def from_dict(cls, d):
        atoms = {int(k): v for k, v in d['atoms'].items()}
        return cls(atoms, d['bonds'], {int(k): int(v) for k, v in (d.get('numbers') or {}).items()}, d.get('raw'))

    def kekulex_dict(self):
        """The drawing in Kekulex's file format (.sed): its own data when it came from Kekulex."""
        if self.raw:
            return self.raw
        atoms = [dict(id=i, x=a['x'], y=-a['y'], el=a['el'], charge=a.get('charge', 0), label=a.get('label', ''))
                 for i, a in self.atoms.items()]
        bonds = [dict(id=k + 1, a=b['a'], b=b['b'], order=b['order'], stereo=b.get('stereo', ''))
                 for k, b in enumerate(self.bonds)]
        return dict(format='structure-editor', version=2, style={}, atoms=atoms, bonds=bonds)

    def updated_from(self, d):
        """A new Molecule from an edited Kekulex drawing that keeps this one's atom numbers (by atom id); atoms
        drawn anew get the next free numbers."""
        new = Molecule.from_kekulex(d)
        if any(a.get('map') for a in new.atoms.values()):
            return new                                      # numbered in Kekulex (atom map): those win
        nums = {i: n for i, n in self.numbers.items() if i in new.atoms and new.atoms[i]['el'] != 'H'}
        nxt = max(nums.values(), default=0) + 1
        for i in new.heavy():
            if i not in nums:
                nums[i] = nxt
                nxt += 1
        new.numbers = nums
        return new

    def renumber(self, atom_id, number):
        """Give atom_id the number; an atom that had it gets atom_id's old number. Returns {old: new} numbers."""
        old = self.numbers.get(atom_id)
        other = self.atom_by_number(number)
        self.numbers[atom_id] = number
        change = {old: number} if old is not None else {}
        if other is not None and other != atom_id:
            if old is not None:
                self.numbers[other] = old
                change[number] = old
            else:
                del self.numbers[other]
        return change

    def heavy(self):
        return [i for i, a in self.atoms.items() if a['el'] != 'H']

    def default_numbers(self):
        """Kekulex atom-map numbers when the drawing has them; else 1, 2, 3 ... over the heavy atoms."""
        mapped = {i: a['map'] for i, a in self.atoms.items() if a.get('map')}
        if mapped:
            return mapped
        return {i: k + 1 for k, i in enumerate(self.heavy())}

    def degree(self, i):
        return sum(b['order'] for b in self.bonds if i in (b['a'], b['b']))

    def hydrogens(self, i):
        a = self.atoms[i]
        if a.get('hcount') is not None:
            return int(a['hcount'])
        v = VALENCE.get(a['el'])
        if v is None:
            return 0
        c = a.get('charge', 0)
        if a['el'] in ('N', 'P') and c > 0:
            v += c
        elif a['el'] in ('O', 'S') and c > 0:
            v += c
        elif c < 0:
            v += c if a['el'] != 'B' else -c
        return max(0, v - self.degree(i))

    def number_of(self, i):
        return self.numbers.get(i)

    def atom_by_number(self, n):
        for i, k in self.numbers.items():
            if k == n:
                return i
        return None

    def formula(self):
        count = {}
        for i, a in self.atoms.items():
            count[a['el']] = count.get(a['el'], 0) + 1
            h = self.hydrogens(i) if a['el'] != 'H' else 0
            if h:
                count['H'] = count.get('H', 0) + h
        order = ['C', 'H'] + sorted(k for k in count if k not in ('C', 'H'))
        return ''.join(f'{k}{count[k] if count[k] > 1 else ""}' for k in order if k in count)

    def bond_length(self):
        if not self.bonds:
            return 1.0
        ds = [math.hypot(self.atoms[b['a']]['x'] - self.atoms[b['b']]['x'],
                         self.atoms[b['a']]['y'] - self.atoms[b['b']]['y']) for b in self.bonds]
        return float(np.median(ds)) or 1.0


# ------------------------------------------------------------------------------------------- drawing
def draw(ax, mol, ink='black', numbers=True, highlight=None, assigned=None, number_colour='#1F8A8A', fontsize=9.0,
         shifts=None):
    """Draw mol into ax (aspect equal, no axes). highlight: atom ids marked (a disc); assigned: atom ids that have a
    signal (their number drawn bold); shifts: {atom id: text} written beside the atom (e.g. the assigned shift)."""
    ax.clear()
    ax.set_axis_off()
    L = mol.bond_length()
    pos = {i: (a['x'], a['y']) for i, a in mol.atoms.items()}
    shown = {i for i, a in mol.atoms.items() if a['el'] != 'C' or a.get('label') or a.get('charge') or
             not any(i in (b['a'], b['b']) for b in mol.bonds)}
    gap = 0.28 * L

    def trimmed(i, j):
        (x1, y1), (x2, y2) = pos[i], pos[j]
        dx, dy = x2 - x1, y2 - y1
        d = math.hypot(dx, dy) or 1.0
        ux, uy = dx / d, dy / d
        if i in shown:
            x1, y1 = x1 + ux * gap, y1 + uy * gap
        if j in shown:
            x2, y2 = x2 - ux * gap, y2 - uy * gap
        return x1, y1, x2, y2, ux, uy

    centre = np.mean([pos[i] for i in pos], axis=0)
    for b in mol.bonds:
        x1, y1, x2, y2, ux, uy = trimmed(b['a'], b['b'])
        nx, ny = -uy, ux
        if b['stereo'] == 'wedge':
            w = 0.12 * L
            ax.fill([x1, x2 + nx * w, x2 - nx * w], [y1, y2 + ny * w, y2 - ny * w], color=ink, lw=0)
            continue
        if b['stereo'] == 'hash':
            for t in np.linspace(0.1, 1.0, 7):
                w = 0.12 * L * t
                cx, cy = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
                ax.plot([cx - nx * w, cx + nx * w], [cy - ny * w, cy + ny * w], color=ink, lw=0.8)
            continue
        if b['order'] == 1:
            ax.plot([x1, x2], [y1, y2], color=ink, lw=1.1, solid_capstyle='round')
        elif b['order'] == 2:
            # the second line inside a ring (towards the drawing's centre) when the bond is in a ring-like spot
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            side = 1 if (centre[0] - mx) * nx + (centre[1] - my) * ny > 0 else -1
            o = 0.18 * L * side
            ax.plot([x1, x2], [y1, y2], color=ink, lw=1.1)
            sh = 0.12
            ax.plot([x1 + nx * o + ux * sh * L, x2 + nx * o - ux * sh * L],
                    [y1 + ny * o + uy * sh * L, y2 + ny * o - uy * sh * L], color=ink, lw=1.1)
        else:
            for o in (-0.14 * L, 0.0, 0.14 * L):
                ax.plot([x1 + nx * o, x2 + nx * o], [y1 + ny * o, y2 + ny * o], color=ink, lw=1.0)
    for i in highlight or []:
        x, y = pos[i]
        ax.add_patch(__import__('matplotlib.patches', fromlist=['Circle']).Circle((x, y), 0.32 * L, color='#F2B705',
                                                                                  alpha=0.45, zorder=0))
    for i, a in mol.atoms.items():
        x, y = pos[i]
        if i in shown:
            h = mol.hydrogens(i)
            text = a.get('label') or a['el']
            if not a.get('label') and h:
                text += 'H' + (str(h) if h > 1 else '')
            if a.get('charge'):
                c = a['charge']
                text += ('+' if c > 0 else '−') if abs(c) == 1 else f'{abs(c)}{"+" if c > 0 else "-"}'
            ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, color=COLOURS.get(a['el'], ink),
                    zorder=3, bbox=dict(boxstyle='square,pad=0.05', fc='none', ec='none'))
        if numbers and mol.number_of(i) is not None and a['el'] != 'H':
            # the number outside the molecule, away from the drawing's centre
            dx, dy = x - centre[0], y - centre[1]
            d = math.hypot(dx, dy) or 1.0
            ox, oy = dx / d * 0.42 * L, dy / d * 0.42 * L
            bold = assigned is not None and i in assigned
            ax.text(x + ox, y + oy, str(mol.number_of(i)), ha='center', va='center', fontsize=fontsize * 0.72,
                    color=number_colour, fontweight='bold' if bold else 'normal', zorder=4)
        if shifts and i in shifts:
            ax.text(x, y - 0.55 * L, shifts[i], ha='center', va='top', fontsize=fontsize * 0.62, color='#7F6000',
                    zorder=4)
    xs = [p[0] for p in pos.values()]; ys = [p[1] for p in pos.values()]
    pad = 0.8 * L
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect('equal', adjustable='datalim')


def nearest_atom(mol, x, y, max_dist=None):
    """The atom id nearest (x, y) in the molecule's coordinates (None beyond max_dist bond lengths)."""
    L = mol.bond_length()
    best = None
    for i, a in mol.atoms.items():
        d = math.hypot(a['x'] - x, a['y'] - y)
        if best is None or d < best[0]:
            best = (d, i)
    if best is None or (max_dist is not None and best[0] > max_dist * L):
        return None
    return best[1]
