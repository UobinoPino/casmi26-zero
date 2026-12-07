"""The beam of G held to the query's mass: a writing may end only as a structure of that mass.

G writes a SMILES one symbol at a time and is told the mass, but most of what its beam writes has another one: on
Kaggle a third of the writings had the query's mass, and the rest took places of the beam for nothing (casmi26.zero.gen
finish throws them away). Held, the beam reads each writing as it grows, as RDKit will read it at the end:
  - the atoms written so far, each with the hydrogens it carries if the writing stopped there: a bracket atom the
    ones it names, an atom of the organic subset the ones its lowest valence that holds its bonds leaves free (an
    aromatic atom: its lowest valence less its bonds, a bond between two aromatic atoms counting 1.5), as SMILES
    gives them;
  - the open branches, the open rings and a bond symbol that waits for its atom.
Then, at every step:
  - no symbol that the grammar refuses there (a bond with no atom before it, ")" with no branch open, a ring digit
    with no atom), no atom outside the test's elements (C H N O S P F Cl Br I), no isotope, no "." or "*";
  - no symbol that would take the mass above the query's: the heavy atoms written and the hydrogens of the atoms that
    can take no more bonds already weigh what the structure weighs at least;
  - the end only when no branch, ring or bond is open and the structure, with its hydrogens, has the query's mass
    within the ppm of casmi26.zero.gen finish.
The probabilities are G's own (not renormalised over what is left), so the beam's order is the model's. What RDKit
reads at the end still decides (casmi26.zero.gen finish): a writing the grammar here lets through and RDKit refuses
(an aromatic ring that does not kekulise) is thrown away as before.
"""
from __future__ import annotations

import math
import re

import numpy as np

H_MASS = 1.00782503207
MASS = {"C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "S": 31.97207100, "P": 30.97376163, "F": 18.99840322,
        "Cl": 34.96885268, "Br": 78.9183371, "I": 126.904473}
VALENCE = {"C": (4,), "N": (3, 5), "O": (2,), "S": (2, 4, 6), "P": (3, 5), "F": (1,), "Cl": (1,), "Br": (1,), "I": (1,)}
BOND = {"-": 1.0, "/": 1.0, "\\": 1.0, "=": 2.0, "#": 3.0, ":": 1.5}
_BRACKET = re.compile(r"^\[(\d*)([A-Z][a-z]?|[a-z][a-z]?)(@*)(H\d*)?([+-]+\d*)?\]$")
ATOM, BONDSYM, OPEN, CLOSE, RING, NEVER, OTHER = range(7)


def hydrogens(elem: str, arom: bool, bh, b: float) -> int:
    """The hydrogens an atom carries with bonds of total order b: a bracket atom's own (bh), else the free valence."""
    if bh is not None:
        return bh
    vals = VALENCE[elem]
    if arom:
        return max(0, vals[0] - math.ceil(b - 1e-9))
    need = math.ceil(b - 1e-9)
    for v in vals:
        if v >= need:
            return v - need
    return 0


def read_token(tok: str):
    """(kind, value) of one of G's symbols: ATOM (elem, aromatic, bracket hydrogens or None), BONDSYM order, OPEN,
    CLOSE, RING digit, NEVER (never to be written), OTHER (the special symbols)."""
    if tok in ("<pad>", "<bos>", "<eos>"):
        return OTHER, None
    if tok in BOND:
        return BONDSYM, BOND[tok]
    if tok == "(":
        return OPEN, None
    if tok == ")":
        return CLOSE, None
    if tok.isdigit() and len(tok) == 1:
        return RING, tok
    if tok.startswith("%") and tok[1:].isdigit():
        return RING, tok
    if tok.startswith("["):
        m = _BRACKET.match(tok)
        if not m or m.group(1):                                     # not an atom, or an isotope
            return NEVER, None
        sym = m.group(2)
        arom = sym.islower()
        elem = sym.capitalize() if arom else sym
        if elem not in MASS or (arom and elem not in ("C", "N", "O", "S", "P")):
            return NEVER, None
        h = m.group(4)
        bh = 0 if not h else 1 if h == "H" else int(h[1:])
        return ATOM, (elem, arom, bh)
    if tok in MASS or tok in ("c", "n", "o", "s", "p"):
        arom = tok.islower()
        return ATOM, (tok.upper() if arom else tok, arom, None)
    return NEVER, None


class State:
    """A writing as it grows. live: the atoms that may still take bonds (the last one, the roots of open branches,
    the atoms of open rings): index -> [elem, aromatic, bracket hydrogens, bond order so far]."""

    __slots__ = ("atoms", "done_h", "heavy", "hyd", "live", "ok", "pend", "prev", "rings", "stack")

    def __init__(self):
        self.ok, self.atoms, self.heavy, self.hyd, self.done_h = True, 0, 0.0, 0, 0
        self.prev, self.stack, self.rings, self.pend, self.live = None, (), {}, None, {}

    def copy(self) -> State:
        s = State.__new__(State)
        s.ok, s.atoms, s.heavy, s.hyd, s.done_h = self.ok, self.atoms, self.heavy, self.hyd, self.done_h
        s.prev, s.stack, s.rings, s.pend = self.prev, self.stack, dict(self.rings), self.pend
        s.live = {k: list(v) for k, v in self.live.items()}
        return s

    def _bond(self, a: int, b: int, order: float) -> None:
        for x in (a, b):
            info = self.live[x]
            old = hydrogens(info[0], info[1], info[2], info[3])
            info[3] += order
            self.hyd += hydrogens(info[0], info[1], info[2], info[3]) - old

    def _tidy(self) -> None:
        keep = set(self.stack) | {a for a, _ in self.rings.values()}
        if self.prev is not None:
            keep.add(self.prev)
        self.live = {k: v for k, v in self.live.items() if k in keep}
        self.done_h = self.hyd - sum(hydrogens(*v) for v in self.live.values())

    def step(self, kind: int, value) -> State:
        s = self.copy()
        if not s.ok:
            return s
        if kind == ATOM:
            elem, arom, bh = value
            i = s.atoms
            s.live[i] = [elem, arom, bh, 0.0]
            s.hyd += hydrogens(elem, arom, bh, 0.0)
            if s.prev is not None:
                order = s.pend if s.pend is not None else (1.5 if arom and s.live[s.prev][1] else 1.0)
                s._bond(s.prev, i, order)
            elif s.atoms or s.pend is not None:
                s.ok = False
            s.prev, s.pend, s.atoms, s.heavy = i, None, i + 1, s.heavy + MASS[elem]
        elif kind == BONDSYM:
            s.ok = s.prev is not None and s.pend is None
            s.pend = value
        elif kind == OPEN:
            s.ok = s.prev is not None and s.pend is None
            s.stack = s.stack + (s.prev,)
        elif kind == CLOSE:
            s.ok = bool(s.stack) and s.pend is None
            if s.ok:
                s.prev, s.stack = s.stack[-1], s.stack[:-1]
        elif kind == RING:
            if s.prev is None:
                s.ok = False
            elif value in s.rings:
                a, o = s.rings.pop(value)
                if a == s.prev:
                    s.ok = False
                else:
                    order = s.pend if s.pend is not None else o if o is not None else (1.5 if s.live[a][1] and s.live[s.prev][1] else 1.0)
                    s._bond(a, s.prev, order)
            else:
                s.rings[value] = (s.prev, s.pend)
            s.pend = None
        else:
            s.ok = False
        if s.ok:
            s._tidy()
        return s

    def mass(self) -> float:
        return self.heavy + self.hyd * H_MASS

    def closed(self) -> bool:
        return self.ok and self.atoms > 0 and not self.stack and not self.rings and self.pend is None


class Guard:
    """What G's beam may write next for one query of neutral mass `mass`, as masks over its symbols."""

    def __init__(self, tokens: list, mass: float, ppm: float, eos: int, device=None):
        import torch

        self.target, self.tol, self.eos = float(mass), float(ppm) * 1e-6 * float(mass), int(eos)
        self.kinds = [read_token(t) for t in tokens]
        kind = np.array([k for k, _ in self.kinds])
        add = np.array([MASS[v[0]] + (v[2] or 0) * H_MASS if k == ATOM else 0.0 for k, v in self.kinds])
        dev = device
        self.add = torch.tensor(add, dtype=torch.float32, device=dev)
        self.never = torch.tensor(kind == NEVER, device=dev)
        self.bond = torch.tensor(kind == BONDSYM, device=dev)
        self.open = torch.tensor(kind == OPEN, device=dev)
        self.close = torch.tensor(kind == CLOSE, device=dev)
        self.ring = torch.tensor(kind == RING, device=dev)
        self.atom = torch.tensor(kind == ATOM, device=dev)
        self.ring_id = {v: i for i, (k, v) in enumerate(self.kinds) if k == RING}
        self.device = dev

    def start(self) -> list:
        return [State()]

    def ends(self, s: State) -> bool:
        return s.closed() and abs(s.mass() - self.target) <= self.tol

    def mask(self, states: list):
        """(rows, symbols) True where a symbol may not come next."""
        import torch

        dev = self.device
        ok = torch.tensor([s.ok for s in states], device=dev)
        has = torch.tensor([s.prev is not None for s in states], device=dev)
        pend = torch.tensor([s.pend is not None for s in states], device=dev)
        branch = torch.tensor([bool(s.stack) for s in states], device=dev)
        floor = torch.tensor([s.heavy + s.done_h * H_MASS for s in states], dtype=torch.float32, device=dev)
        first = torch.tensor([s.atoms == 0 for s in states], device=dev)
        no = self.never[None, :].expand(len(states), -1).clone()
        no |= ~ok[:, None]
        no |= (floor[:, None] + self.add[None, :]) > (self.target + self.tol)
        no |= self.bond[None, :] & (~has | pend)[:, None]
        no |= self.open[None, :] & (~has | pend)[:, None]
        no |= self.close[None, :] & (~branch | pend)[:, None]
        no |= self.ring[None, :] & ~has[:, None]
        no |= self.atom[None, :] & (~first & ~has)[:, None]
        rows, cols = [], []
        for r, s in enumerate(states):                              # a ring may not close on the atom that opened it
            for d, (a, _) in s.rings.items():
                if a == s.prev and d in self.ring_id:
                    rows.append(r)
                    cols.append(self.ring_id[d])
        if rows:
            no[torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)] = True
        no[:, self.eos] = ~torch.tensor([self.ends(s) for s in states], device=dev)
        return no

    def advance(self, states: list, src: list, toks: list) -> list:
        return [states[r].step(*self.kinds[t]) for r, t in zip(src, toks)]


def formula_mass(smiles: str, tokens_of) -> float | None:
    """The mass the beam's reading gives a whole SMILES (tests: it must be RDKit's); None when it does not close."""
    s = State()
    for tok in tokens_of(smiles) or []:
        s = s.step(*read_token(tok))
    return s.mass() if s.closed() else None
