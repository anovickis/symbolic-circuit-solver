#!/usr/bin/env python3
"""
Symbolic Circuit Solver — SPICE-like netlist → closed-form transfer functions.

Uses Modified Nodal Analysis (MNA) with SymPy to produce symbolic expressions
for node voltages, transfer functions H(s), driving-point impedances Z(s),
and pole-zero locations.

Design rule: if a component value is specified in the netlist, it's treated as
a fixed number. If omitted, it becomes a SymPy symbol — giving a hybrid
symbolic/numerical solver.

Components supported:
  R  — Resistor          L  — Inductor         C  — Capacitor
  V  — Voltage source    I  — Current source
  D  — Diode (small-signal: rd ∥ Cj)
  M  — MOSFET (small-signal: gm·Vgs + rds + Cgs + Cgd + Cds)
  X  — Op-amp macro (VCVS with gain A, or ideal with Vp=Vn constraint)

Usage:
  python symbolic_solver.py circuit.cir
  python symbolic_solver.py --example rc_lowpass

Author: Alex Novickis
See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
"""

import sys
import os
import re
import argparse
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field

# ── SymPy imports ──────────────────────────────────────────────────────────────
import sympy as sp
from sympy import (
    Symbol, symbols, Rational, oo, zoo, nan,
    Matrix, zeros as sp_zeros, eye,
    simplify, cancel, factor, collect, apart, fraction,
    solve as sp_solve, Poly, roots, degree,
    latex, pretty, pprint,
)

# Laplace variable — the central symbol for AC analysis
s = Symbol('s')


# ══════════════════════════════════════════════════════════════════════════════
#  1. SI PREFIX PARSER
# ══════════════════════════════════════════════════════════════════════════════

# Standard SPICE SI multipliers — use Rational exponents for exact arithmetic
# This prevents floating-point cancellation artifacts in determinants.
SI_PREFIX_EXPONENTS = {
    'f': -15, 'p': -12, 'n': -9, 'u': -6,
    'm': -3,  'k': 3,   'K': 3,  'MEG': 6,
    'M': 6,   'G': 9,   'T': 12,
}

def _to_rational(value: float) -> sp.Rational:
    """Convert a float to an exact SymPy Rational.

    Uses nsimplify for clean conversion: 2.5 → 5/2, 100.0 → 100, etc.
    Falls back to direct Rational conversion for arbitrary values.
    """
    # Try nsimplify first for clean fractions
    try:
        r = sp.nsimplify(value, rational=True, tolerance=1e-12)
        if r.is_Rational:
            return r
    except Exception:
        pass
    return sp.Rational(value).limit_denominator(10**15)

def parse_si(value_str: str) -> sp.Rational:
    """Parse a SPICE-style value string with SI prefix into a SymPy Rational.

    Returns exact rational arithmetic to prevent floating-point artifacts
    in symbolic determinant expansion.

    Examples:
      '10k'   → Rational(10000)
      '4.7u'  → Rational(47, 10000000)
      '100'   → Rational(100)
      '2.2MEG' → Rational(2200000)
      '33p'   → Rational(33, 1000000000000)

    See: [[Electronics Engineering/Circuit Analysis.md]]
    """
    value_str = value_str.strip()

    # Try direct parse first (no suffix)
    try:
        return _to_rational(float(value_str))
    except ValueError:
        pass

    # Check for 'MEG' prefix (3-char, must check before single-char)
    if value_str.upper().endswith('MEG'):
        mantissa = _to_rational(float(value_str[:-3]))
        return mantissa * sp.Rational(10)**6

    # Check single-char SI suffix
    suffix = value_str[-1]
    if suffix in SI_PREFIX_EXPONENTS:
        mantissa = _to_rational(float(value_str[:-1]))
        exp = SI_PREFIX_EXPONENTS[suffix]
        return mantissa * sp.Rational(10)**exp

    raise ValueError(f"Cannot parse value: '{value_str}'")


def parse_param_value(value_str: str) -> Union[float, None]:
    """Parse a parameter value, returning None if it can't be parsed (will become symbolic)."""
    try:
        return parse_si(value_str)
    except (ValueError, IndexError):
        return None


# ══════════════════════════════════════════════════════════════════════════════
#  2. COMPONENT DATA CLASSES
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Component:
    """Base class for all circuit components.

    Every component has a name and connects to nodes. The name prefix
    determines the type (R, C, L, V, I, D, M, X) following SPICE convention.
    """
    name: str           # e.g. 'R1', 'M1', 'Vin'
    nodes: List[str]    # node names this component connects to

    @property
    def prefix(self) -> str:
        """First character = component type in SPICE convention."""
        return self.name[0].upper()


@dataclass
class Resistor(Component):
    """Resistor: R<name> n+ n- [value]

    MNA stamp: conductance G = 1/R added to G matrix at (n+,n+), (n-,n-),
    subtracted at (n+,n-), (n-,n+).

    See: [[Electronics Engineering/Passive Components.md]]
    """
    value: Any = None   # float or Symbol

    @property
    def nplus(self): return self.nodes[0]
    @property
    def nminus(self): return self.nodes[1]


@dataclass
class Capacitor(Component):
    """Capacitor: C<name> n+ n- [value]

    MNA stamp: capacitance C added to C matrix (same positions as resistor
    conductance). In s-domain: impedance Z = 1/(sC), admittance Y = sC.

    See: [[Electronics Engineering/Passive Components.md]]
    """
    value: Any = None

    @property
    def nplus(self): return self.nodes[0]
    @property
    def nminus(self): return self.nodes[1]


@dataclass
class Inductor(Component):
    """Inductor: L<name> n+ n- [value]

    MNA stamp: requires a branch current variable I_L. The inductor's
    constitutive relation V = sL·I_L enters the augmented MNA equations.

    See: [[Electronics Engineering/Passive Components.md]]
    """
    value: Any = None

    @property
    def nplus(self): return self.nodes[0]
    @property
    def nminus(self): return self.nodes[1]


@dataclass
class VSource(Component):
    """Voltage source: V<name> n+ n- [AC value] [DC value]

    Adds a branch current variable. The voltage constraint V(n+) - V(n-) = V
    is enforced via the augmented MNA rows.

    See: [[Electronics Engineering/Sources and Signals.md]]
    """
    ac_value: Any = 1       # AC magnitude (default 1 for unit excitation)
    dc_value: Any = 0       # DC value (for operating point — not used in AC)

    @property
    def nplus(self): return self.nodes[0]
    @property
    def nminus(self): return self.nodes[1]


@dataclass
class ISource(Component):
    """Current source: I<name> n+ n- [AC value]

    Current flows from n+ to n- (out of n+, into n-). Stamps directly into
    the b vector — no branch variable needed.

    See: [[Electronics Engineering/Sources and Signals.md]]
    """
    ac_value: Any = 1

    @property
    def nplus(self): return self.nodes[0]
    @property
    def nminus(self): return self.nodes[1]


@dataclass
class Diode(Component):
    """Diode small-signal model: D<name> anode cathode [rd=val] [Cj=val]

    The small-signal model is a parallel combination of:
      - rd: dynamic resistance (= V_T / I_D at the bias point)
      - Cj: junction capacitance (depletion + diffusion)
    Both default to SymPy symbols if not specified.

    See: [[Electronics Engineering/Semiconductor Devices.md]]
    """
    rd: Any = None      # Dynamic resistance — None → Symbol('rd_D<name>')
    Cj: Any = None      # Junction capacitance — None → Symbol('Cj_D<name>')

    @property
    def anode(self): return self.nodes[0]
    @property
    def cathode(self): return self.nodes[1]


@dataclass
class MOSFET(Component):
    """MOSFET small-signal model: M<name> drain gate source body TYPE [params]

    TYPE = NMOS or PMOS (small-signal model is identical; polarity absorbed
    into the sign of gm).

    Small-signal equivalent circuit:
      - gm·Vgs: voltage-controlled current source (drain→source)
      - rds: output resistance (drain-source)
      - Cgs: gate-source capacitance
      - Cgd: gate-drain capacitance (Miller — often dominant)
      - Cds: drain-source capacitance (optional, usually small)

    See: [[Electronics Engineering/MOSFET.md]]
    """
    mos_type: str = 'NMOS'   # 'NMOS' or 'PMOS'
    gm: Any = None           # Transconductance
    rds: Any = None          # Output resistance
    Cgs: Any = None          # Gate-source capacitance
    Cgd: Any = None          # Gate-drain capacitance (Miller)
    Cds: Any = None          # Drain-source capacitance

    @property
    def drain(self): return self.nodes[0]
    @property
    def gate(self): return self.nodes[1]
    @property
    def source(self): return self.nodes[2]
    @property
    def body(self): return self.nodes[3] if len(self.nodes) > 3 else self.nodes[2]


@dataclass
class OpAmp(Component):
    """Op-amp macro: X<name> inp inn out TYPE [gain=val]

    TYPE = OPAMP (finite gain A) or IDEAL_OPAMP (forces Vp = Vn).
    Implemented as a VCVS: Vout = A · (Vp - Vn).

    See: [[Electronics Engineering/Op-Amps.md]]
    """
    opamp_type: str = 'OPAMP'    # 'OPAMP' or 'IDEAL_OPAMP'
    gain: Any = None              # None → Symbol('A_X<name>') or oo for ideal

    @property
    def inp(self): return self.nodes[0]     # Non-inverting input (+)
    @property
    def inn(self): return self.nodes[1]     # Inverting input (-)
    @property
    def out(self): return self.nodes[2]     # Output


@dataclass
class BJT(Component):
    """BJT small-signal model: Q<name> collector base emitter TYPE [params]

    TYPE = NPN or PNP (small-signal model identical; polarity in gm sign).

    Small-signal equivalent circuit (hybrid-π model):
      - gm·Vbe:  transconductance VCCS (collector→emitter)
      - rpi:     base-emitter input resistance (= β/gm = Vt/Ib)
      - ro:      output resistance (collector-emitter, = VA/Ic)
      - Cpi:     base-emitter capacitance (diffusion + depletion)
      - Cmu:     base-collector capacitance (Miller, = Cbc)

    See: [[Electronics Engineering/BJT.md]]
    """
    bjt_type: str = 'NPN'    # 'NPN' or 'PNP'
    gm: Any = None           # Transconductance (= Ic/Vt)
    rpi: Any = None          # Input resistance (= beta/gm)
    ro: Any = None           # Output resistance (= VA/Ic)
    Cpi: Any = None          # Base-emitter capacitance
    Cmu: Any = None          # Base-collector capacitance (Miller)

    @property
    def collector(self): return self.nodes[0]
    @property
    def base(self): return self.nodes[1]
    @property
    def emitter(self): return self.nodes[2]


@dataclass
class VCVS(Component):
    """Voltage-Controlled Voltage Source: E<name> out+ out- ctrl+ ctrl- gain

    Vout = gain · (V(ctrl+) - V(ctrl-))
    Adds a branch current variable for the output.
    SPICE prefix: E

    See: [[Electronics Engineering/Dependent Sources.md]]
    """
    gain: Any = None

    @property
    def out_plus(self): return self.nodes[0]
    @property
    def out_minus(self): return self.nodes[1]
    @property
    def ctrl_plus(self): return self.nodes[2]
    @property
    def ctrl_minus(self): return self.nodes[3]


@dataclass
class VCCS(Component):
    """Voltage-Controlled Current Source: G<name> out+ out- ctrl+ ctrl- gm

    Iout = gm · (V(ctrl+) - V(ctrl-))
    Current flows from out+ to out-.
    SPICE prefix: G

    See: [[Electronics Engineering/Dependent Sources.md]]
    """
    gm: Any = None

    @property
    def out_plus(self): return self.nodes[0]
    @property
    def out_minus(self): return self.nodes[1]
    @property
    def ctrl_plus(self): return self.nodes[2]
    @property
    def ctrl_minus(self): return self.nodes[3]


@dataclass
class CCCS(Component):
    """Current-Controlled Current Source: F<name> out+ out- Vsense gain

    Iout = gain · I(Vsense)
    The controlling current is through a voltage source Vsense (0V sense element).
    SPICE prefix: F

    See: [[Electronics Engineering/Dependent Sources.md]]
    """
    vsense_name: str = ''    # Name of the controlling voltage source
    gain: Any = None

    @property
    def out_plus(self): return self.nodes[0]
    @property
    def out_minus(self): return self.nodes[1]


@dataclass
class CCVS(Component):
    """Current-Controlled Voltage Source: H<name> out+ out- Vsense gain

    Vout = gain · I(Vsense)
    Adds a branch current variable. Controlling current through Vsense.
    SPICE prefix: H

    See: [[Electronics Engineering/Dependent Sources.md]]
    """
    vsense_name: str = ''
    gain: Any = None

    @property
    def out_plus(self): return self.nodes[0]
    @property
    def out_minus(self): return self.nodes[1]


@dataclass
class CoupledInductors(Component):
    """Coupled inductors (transformer): K<name> L1name L2name coupling

    Models mutual inductance between two inductors:
      M = k · sqrt(L1 · L2)
    where k is the coupling coefficient (0 < k ≤ 1).

    k=1: ideal transformer.  k<1: leakage flux.

    This is NOT a two-terminal component — it references two existing
    inductor names and modifies their MNA stamps.

    See: [[Electronics Engineering/Transformers.md]]
    """
    l1_name: str = ''        # Name of first inductor
    l2_name: str = ''        # Name of second inductor
    coupling: Any = None     # Coupling coefficient k (0..1)


# ══════════════════════════════════════════════════════════════════════════════
#  3. NETLIST PARSER
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class AnalysisCommand:
    """Parsed analysis directive from the netlist.

    Types:
      'tf'  — transfer function: .tf V(out) Vin
      'imp' — impedance: .imp n1 n2
    """
    cmd_type: str                   # 'tf', 'imp', 'param', 'pzmap', etc.
    args: Dict[str, str] = field(default_factory=dict)


def _parse_kv_params(tokens: List[str]) -> Dict[str, str]:
    """Extract key=value pairs from a token list.

    E.g. ['gm=1m', 'Cgs=10p', 'rds=100k'] → {'gm': '1m', 'Cgs': '10p', 'rds': '100k'}
    """
    params = {}
    for tok in tokens:
        if '=' in tok:
            key, val = tok.split('=', 1)
            params[key.strip()] = val.strip()
    return params


def _sym_or_val(name: str, value_str: Optional[str], param_suffix: str = '') -> Any:
    """Convert a value string to a float or create a SymPy symbol.

    If value_str is None or unparseable → Symbol with name based on
    component name and parameter suffix.

    Examples:
      _sym_or_val('R1', '10k')        → 10000.0
      _sym_or_val('R1', None)         → Symbol('R1')
      _sym_or_val('M1', '1m', 'gm')  → 0.001
      _sym_or_val('M1', None, 'gm')  → Symbol('gm_M1')
    """
    if value_str is not None:
        parsed = parse_param_value(value_str)
        if parsed is not None:
            return parsed
    # Create symbolic name
    if param_suffix:
        sym_name = f"{param_suffix}_{name}"
    else:
        sym_name = name
    return Symbol(sym_name, positive=True)


def parse_netlist(text: str) -> Tuple[List[Component], List[AnalysisCommand]]:
    """Parse a SPICE-like netlist into components and analysis commands.

    Netlist format:
      * comment line
      R1 n1 n2 10k                          — resistor, 10kΩ
      C1 n1 n2                              — capacitor, symbolic
      L1 n1 n2 1m                           — inductor, 1mH
      Vin in gnd AC 1                       — voltage source
      I1 n1 n2 1m                           — current source
      D1 anode cathode rd=26 Cj=10p         — diode
      M1 d g s gnd NMOS gm=1m rds=100k     — MOSFET
      Q1 c b e NPN gm=40m rpi=2.5k ro=100k — BJT
      E1 out+ out- ctrl+ ctrl- 10           — VCVS
      G1 out+ out- ctrl+ ctrl- 1m           — VCCS
      F1 out+ out- Vsense 100               — CCCS
      H1 out+ out- Vsense 1k               — CCVS
      K1 L1 L2 0.99                         — coupled inductors
      X1 inp inn out OPAMP gain=1e5         — op-amp
      X2 inp inn out IDEAL_OPAMP            — ideal op-amp
      .tf V(out) Vin                        — transfer function request
      .imp n1 n2                            — impedance request
      .ac dec 100 1 1G                      — AC sweep (Bode plot)
      .sens V(out) Vin                      — sensitivity analysis
      .noise V(out) Vin                     — noise analysis
      .step V(out) Vin                      — step response
      .approx V(out) Vin                    — approximate simplification
      .end

    Returns:
      (components, analysis_commands)

    See: [[Electronics Engineering/SPICE.md]]
    """
    components: List[Component] = []
    analyses: List[AnalysisCommand] = []

    for line_num, raw_line in enumerate(text.splitlines(), 1):
        # Strip comments (inline ; or * at start) and whitespace
        line = raw_line.split(';')[0].strip()
        if not line or line.startswith('*'):
            continue

        # ── Analysis commands (.tf, .imp, .end) ─────────────────────────
        if line.startswith('.'):
            cmd = line.lower()
            if cmd.startswith('.end'):
                break
            elif cmd.startswith('.tf'):
                # .tf V(out) Vin  or  .tf V(out,ref) Vin
                match = re.match(
                    r'\.tf\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    out_node = match.group(1)
                    ref_node = match.group(2) or 'gnd'
                    source = match.group(3)
                    analyses.append(AnalysisCommand('tf', {
                        'out': out_node, 'ref': ref_node, 'source': source
                    }))
                else:
                    print(f"WARNING line {line_num}: cannot parse .tf: {line}")
            elif cmd.startswith('.imp'):
                # .imp n1 n2
                tokens = line.split()
                if len(tokens) >= 3:
                    analyses.append(AnalysisCommand('imp', {
                        'n1': tokens[1], 'n2': tokens[2]
                    }))
            elif cmd.startswith('.ac'):
                # .ac dec|lin|oct Npoints Fstart Fstop
                tokens = line.split()
                if len(tokens) >= 5:
                    analyses.append(AnalysisCommand('ac', {
                        'sweep': tokens[1],       # dec, lin, oct
                        'npoints': tokens[2],
                        'fstart': tokens[3],
                        'fstop': tokens[4],
                    }))
            elif cmd.startswith('.sens'):
                # .sens V(out) Vin
                match = re.match(
                    r'\.sens\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    analyses.append(AnalysisCommand('sens', {
                        'out': match.group(1),
                        'ref': match.group(2) or 'gnd',
                        'source': match.group(3),
                    }))
            elif cmd.startswith('.noise'):
                # .noise V(out) Vin
                match = re.match(
                    r'\.noise\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    analyses.append(AnalysisCommand('noise', {
                        'out': match.group(1),
                        'ref': match.group(2) or 'gnd',
                        'source': match.group(3),
                    }))
            elif cmd.startswith('.step'):
                # .step V(out) Vin
                match = re.match(
                    r'\.step\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    analyses.append(AnalysisCommand('step', {
                        'out': match.group(1),
                        'ref': match.group(2) or 'gnd',
                        'source': match.group(3),
                    }))
            elif cmd.startswith('.approx'):
                # .approx V(out) Vin
                match = re.match(
                    r'\.approx\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    analyses.append(AnalysisCommand('approx', {
                        'out': match.group(1),
                        'ref': match.group(2) or 'gnd',
                        'source': match.group(3),
                    }))
            elif cmd.startswith('.param'):
                # .param name=value name2=value2 ...
                # Numerical substitution after symbolic solve
                tokens = line.split()
                params = _parse_kv_params(tokens[1:])
                analyses.append(AnalysisCommand('param', params))
            elif cmd.startswith('.model'):
                # .model MODELNAME TYPE param=val ...
                # e.g. .model 2N7002 NMOS gm=20m rds=100k Cgs=25p Cgd=8p
                tokens = line.split()
                if len(tokens) >= 3:
                    model_name = tokens[1]
                    model_type = tokens[2].upper()
                    params = _parse_kv_params(tokens[3:])
                    analyses.append(AnalysisCommand('model', {
                        'name': model_name, 'type': model_type, **params
                    }))
            elif cmd.startswith('.pzmap'):
                # .pzmap V(out) Vin — pole-zero map
                match = re.match(
                    r'\.pzmap\s+V\((\w+)(?:,\s*(\w+))?\)\s+(\w+)',
                    line, re.IGNORECASE
                )
                if match:
                    analyses.append(AnalysisCommand('pzmap', {
                        'out': match.group(1),
                        'ref': match.group(2) or 'gnd',
                        'source': match.group(3),
                    }))
            elif cmd.startswith('.zin'):
                # .zin Vin — input impedance seen by source Vin
                tokens = line.split()
                if len(tokens) >= 2:
                    analyses.append(AnalysisCommand('zin', {
                        'source': tokens[1]
                    }))
            elif cmd.startswith('.zout'):
                # .zout node [ref] Vin — output impedance at node with Vin zeroed
                tokens = line.split()
                if len(tokens) >= 3:
                    analyses.append(AnalysisCommand('zout', {
                        'node': tokens[1],
                        'ref': tokens[2] if len(tokens) > 3 else 'gnd',
                        'source': tokens[-1],
                    }))
            elif cmd.startswith('.thevenin') or cmd.startswith('.thev'):
                # .thevenin n1 [n2] Vin — Thevenin equivalent at port (n1,n2)
                tokens = line.split()
                if len(tokens) >= 3:
                    analyses.append(AnalysisCommand('thevenin', {
                        'node': tokens[1],
                        'ref': tokens[2] if len(tokens) > 3 else 'gnd',
                        'source': tokens[-1],
                    }))
            elif cmd.startswith('.norton') or cmd.startswith('.nort'):
                # .norton n1 [n2] Vin — Norton equivalent at port (n1,n2)
                tokens = line.split()
                if len(tokens) >= 3:
                    analyses.append(AnalysisCommand('norton', {
                        'node': tokens[1],
                        'ref': tokens[2] if len(tokens) > 3 else 'gnd',
                        'source': tokens[-1],
                    }))
            elif cmd.startswith('.include') or cmd.startswith('.lib'):
                # .include and .lib handled in pre-pass — skip here
                pass
            elif cmd.startswith('.subckt'):
                # .subckt handled in pre-pass — skip here
                pass
            elif cmd.startswith('.ends'):
                pass
            continue

        # ── Component lines ──────────────────────────────────────────────
        tokens = line.split()
        name = tokens[0]
        prefix = name[0].upper()

        try:
            if prefix == 'R':
                # R<name> n+ n- [value]
                nodes = [tokens[1], tokens[2]]
                val_str = tokens[3] if len(tokens) > 3 else None
                value = _sym_or_val(name, val_str)
                components.append(Resistor(name, nodes, value))

            elif prefix == 'C':
                # C<name> n+ n- [value]
                nodes = [tokens[1], tokens[2]]
                val_str = tokens[3] if len(tokens) > 3 else None
                value = _sym_or_val(name, val_str)
                components.append(Capacitor(name, nodes, value))

            elif prefix == 'L':
                # L<name> n+ n- [value]
                nodes = [tokens[1], tokens[2]]
                val_str = tokens[3] if len(tokens) > 3 else None
                value = _sym_or_val(name, val_str)
                components.append(Inductor(name, nodes, value))

            elif prefix == 'V':
                # V<name> n+ n- [AC value] [DC value]
                # SPICE convention: AC defaults to 0 unless explicitly set.
                # Shortcut: bare 'Vin in gnd' → unit AC excitation (ac=1).
                # But 'Vsense sense gnd DC 0' → ac=0 (sensing source).
                nodes = [tokens[1], tokens[2]]
                ac_val = None  # will be set below
                dc_val = 0
                ac_explicit = False
                # Parse remaining tokens for AC/DC values
                rest = tokens[3:]
                i = 0
                while i < len(rest):
                    if rest[i].upper() == 'AC' and i + 1 < len(rest):
                        ac_val = parse_si(rest[i + 1])
                        ac_explicit = True
                        i += 2
                    elif rest[i].upper() == 'DC' and i + 1 < len(rest):
                        dc_val = parse_si(rest[i + 1])
                        i += 2
                    else:
                        # Bare number = AC value
                        try:
                            ac_val = parse_si(rest[i])
                            ac_explicit = True
                        except ValueError:
                            pass
                        i += 1
                # Default: if no AC value specified and no rest tokens,
                # assume unit excitation (convenience for simple netlists).
                # If DC was given but AC was not, default to ac=0.
                if ac_val is None:
                    ac_val = 1 if not rest else 0
                components.append(VSource(name, nodes, ac_val, dc_val))

            elif prefix == 'I':
                # I<name> n+ n- [AC value]
                nodes = [tokens[1], tokens[2]]
                ac_val = 1
                rest = tokens[3:]
                for i, tok in enumerate(rest):
                    if tok.upper() == 'AC' and i + 1 < len(rest):
                        ac_val = parse_si(rest[i + 1])
                        break
                    else:
                        try:
                            ac_val = parse_si(tok)
                        except ValueError:
                            pass
                components.append(ISource(name, nodes, ac_val))

            elif prefix == 'D':
                # D<name> anode cathode [rd=val] [Cj=val]
                nodes = [tokens[1], tokens[2]]
                params = _parse_kv_params(tokens[3:])
                rd = _sym_or_val(name, params.get('rd'), 'rd')
                Cj = _sym_or_val(name, params.get('Cj'), 'Cj')
                components.append(Diode(name, nodes, rd, Cj))

            elif prefix == 'M':
                # M<name> drain gate source body TYPE [gm= rds= Cgs= Cgd= Cds=]
                nodes = [tokens[1], tokens[2], tokens[3], tokens[4]]
                mos_type = tokens[5].upper() if len(tokens) > 5 else 'NMOS'
                params = _parse_kv_params(tokens[6:] if len(tokens) > 6 else [])
                gm  = _sym_or_val(name, params.get('gm'),  'gm')
                rds = _sym_or_val(name, params.get('rds'), 'rds')
                Cgs = _sym_or_val(name, params.get('Cgs'), 'Cgs')
                Cgd = _sym_or_val(name, params.get('Cgd'), 'Cgd')
                # Cds defaults to 0 if not specified (usually negligible)
                cds_str = params.get('Cds')
                Cds = _sym_or_val(name, cds_str, 'Cds') if cds_str is not None else 0
                components.append(MOSFET(name, nodes, mos_type, gm, rds, Cgs, Cgd, Cds))

            elif prefix == 'Q':
                # Q<name> collector base emitter TYPE [gm= rpi= ro= Cpi= Cmu=]
                nodes = [tokens[1], tokens[2], tokens[3]]
                bjt_type = tokens[4].upper() if len(tokens) > 4 else 'NPN'
                params = _parse_kv_params(tokens[5:] if len(tokens) > 5 else [])
                # Default: if not specified, Cpi and Cmu are symbolic; ro default symbolic
                gm  = _sym_or_val(name, params.get('gm'),  'gm')
                rpi = _sym_or_val(name, params.get('rpi'), 'rpi')
                ro  = _sym_or_val(name, params.get('ro'),  'ro')
                Cpi = _sym_or_val(name, params.get('Cpi'), 'Cpi')
                Cmu = _sym_or_val(name, params.get('Cmu'), 'Cmu')
                components.append(BJT(name, nodes, bjt_type, gm, rpi, ro, Cpi, Cmu))

            elif prefix == 'E':
                # E<name> out+ out- ctrl+ ctrl- gain
                nodes = [tokens[1], tokens[2], tokens[3], tokens[4]]
                gain = _sym_or_val(name, tokens[5] if len(tokens) > 5 else None, 'A')
                components.append(VCVS(name, nodes, gain))

            elif prefix == 'G':
                # G<name> out+ out- ctrl+ ctrl- gm
                nodes = [tokens[1], tokens[2], tokens[3], tokens[4]]
                gm = _sym_or_val(name, tokens[5] if len(tokens) > 5 else None, 'gm')
                components.append(VCCS(name, nodes, gm))

            elif prefix == 'F':
                # F<name> out+ out- Vsense gain
                nodes = [tokens[1], tokens[2]]
                vsense = tokens[3] if len(tokens) > 3 else ''
                gain = _sym_or_val(name, tokens[4] if len(tokens) > 4 else None, 'beta')
                components.append(CCCS(name, nodes, vsense, gain))

            elif prefix == 'H':
                # H<name> out+ out- Vsense gain
                nodes = [tokens[1], tokens[2]]
                vsense = tokens[3] if len(tokens) > 3 else ''
                gain = _sym_or_val(name, tokens[4] if len(tokens) > 4 else None, 'rm')
                components.append(CCVS(name, nodes, vsense, gain))

            elif prefix == 'K':
                # K<name> L1name L2name coupling
                l1_name = tokens[1] if len(tokens) > 1 else ''
                l2_name = tokens[2] if len(tokens) > 2 else ''
                coupling = _sym_or_val(name, tokens[3] if len(tokens) > 3 else None, 'k')
                components.append(CoupledInductors(name, [], l1_name, l2_name, coupling))

            elif prefix == 'X':
                # X<name> inp inn out TYPE [gain=val]
                # Could be op-amp or subcircuit instance
                nodes = [tokens[1], tokens[2], tokens[3]]
                opamp_type = tokens[4].upper() if len(tokens) > 4 else 'OPAMP'
                params = _parse_kv_params(tokens[5:] if len(tokens) > 5 else [])
                if opamp_type in ('OPAMP', 'IDEAL_OPAMP'):
                    if opamp_type == 'IDEAL_OPAMP':
                        gain = oo
                    else:
                        gain = _sym_or_val(name, params.get('gain'), 'A')
                    components.append(OpAmp(name, nodes, opamp_type, gain))
                else:
                    # Subcircuit instance: X<name> pin1 pin2 ... subckt_name
                    # All tokens between name and last token are pin connections
                    # Last non-kv token is subcircuit name
                    # For now, store as OpAmp placeholder — subcircuit expansion
                    # happens in a pre-pass before parse_netlist
                    print(f"WARNING line {line_num}: subcircuit '{opamp_type}' "
                          f"not yet expanded. Use .subckt/.ends blocks.")

            else:
                print(f"WARNING line {line_num}: unknown component prefix '{prefix}': {line}")

        except (IndexError, ValueError) as e:
            print(f"ERROR line {line_num}: {e} in: {line}")

    return components, analyses


# ══════════════════════════════════════════════════════════════════════════════
#  4. MNA MATRIX BUILDER
# ══════════════════════════════════════════════════════════════════════════════

class MNASystem:
    """Modified Nodal Analysis system builder.

    Builds the symbolic equation system:  (G + s·C) · x = b

    where:
      G = conductance matrix (real part)
      C = reactive matrix (capacitances and inductances)
      x = [V_node1, V_node2, ..., I_branch1, I_branch2, ...]
      b = source excitation vector

    The ground node ('gnd', '0', or 'GND') is eliminated (V_gnd = 0).

    See: [[Electronics Engineering/Circuit Analysis.md]]
    See: [[Electronics Engineering/Modified Nodal Analysis.md]]
    """

    GROUND_NAMES = {'gnd', '0', 'GND', 'ground', 'GROUND'}

    def __init__(self, components: List[Component], ground_node: str = 'gnd'):
        self.components = components
        self.ground_node = ground_node

        # ── Discover all nodes ───────────────────────────────────────────
        all_nodes = set()
        for comp in components:
            for n in comp.nodes:
                all_nodes.add(n)

        # Remove ground node(s) from the node list
        self.nodes = sorted(all_nodes - self.GROUND_NAMES)
        self.node_idx: Dict[str, int] = {n: i for i, n in enumerate(self.nodes)}
        self.n_nodes = len(self.nodes)

        # ── Branch currents (for voltage sources, inductors, op-amps) ────
        self.branches: List[str] = []       # branch names
        self.branch_comp: List[Component] = []  # associated component
        self._count_branches()
        self.n_branches = len(self.branches)

        # Total system size
        self.n = self.n_nodes + self.n_branches

        # ── Build matrices ───────────────────────────────────────────────
        # G: conductance (frequency-independent part)
        # C: reactive (multiplied by s)
        # b: excitation vector
        self.G = sp.MutableMatrix(sp_zeros(self.n))
        self.C = sp.MutableMatrix(sp_zeros(self.n))
        self.b = sp.MutableMatrix(sp_zeros(self.n, 1))

        # Stamp all components
        for comp in components:
            self._stamp(comp)

    def _count_branches(self):
        """Identify components that need branch current variables.

        In MNA, voltage sources, inductors, and op-amps (as VCVS) require
        additional unknowns for their branch currents.
        """
        for comp in self.components:
            if isinstance(comp, (VSource, Inductor, OpAmp, VCVS, CCVS)):
                branch_name = f"I_{comp.name}"
                self.branches.append(branch_name)
                self.branch_comp.append(comp)

    def _nidx(self, node: str) -> Optional[int]:
        """Get matrix index for a node. Returns None for ground."""
        if node in self.GROUND_NAMES:
            return None
        return self.node_idx.get(node)

    def _bidx(self, comp: Component) -> int:
        """Get matrix index for a branch current variable."""
        branch_name = f"I_{comp.name}"
        return self.n_nodes + self.branches.index(branch_name)

    def _stamp_conductance(self, nplus: str, nminus: str, G_val: Any):
        """Stamp a conductance G between two nodes into the G matrix.

        This is the fundamental MNA stamping operation. A conductance G
        between nodes i and j contributes:
          G[i,i] += G    G[i,j] -= G
          G[j,i] -= G    G[j,j] += G

        Ground nodes (index = None) are simply skipped.
        """
        ip = self._nidx(nplus)
        im = self._nidx(nminus)

        if ip is not None:
            self.G[ip, ip] += G_val
        if im is not None:
            self.G[im, im] += G_val
        if ip is not None and im is not None:
            self.G[ip, im] -= G_val
            self.G[im, ip] -= G_val

    def _stamp_capacitance(self, nplus: str, nminus: str, C_val: Any):
        """Stamp a capacitance C between two nodes into the C matrix.

        Same pattern as conductance stamping, but into the C matrix.
        The C matrix is multiplied by s when forming (G + sC).
        """
        ip = self._nidx(nplus)
        im = self._nidx(nminus)

        if ip is not None:
            self.C[ip, ip] += C_val
        if im is not None:
            self.C[im, im] += C_val
        if ip is not None and im is not None:
            self.C[ip, im] -= C_val
            self.C[im, ip] -= C_val

    def _stamp_vccs(self, out_plus: str, out_minus: str,
                    ctrl_plus: str, ctrl_minus: str, gm_val: Any):
        """Stamp a voltage-controlled current source (VCCS).

        I_out = gm · (V_ctrl+ - V_ctrl-)
        Current flows from out_plus to out_minus.

        This is the core of the MOSFET small-signal model:
        the gm·Vgs transconductance element.

        Stamp pattern:
          G[out+, ctrl+] += gm    G[out+, ctrl-] -= gm
          G[out-, ctrl+] -= gm    G[out-, ctrl-] += gm
        """
        io_p = self._nidx(out_plus)
        io_m = self._nidx(out_minus)
        ic_p = self._nidx(ctrl_plus)
        ic_m = self._nidx(ctrl_minus)

        if io_p is not None and ic_p is not None:
            self.G[io_p, ic_p] += gm_val
        if io_p is not None and ic_m is not None:
            self.G[io_p, ic_m] -= gm_val
        if io_m is not None and ic_p is not None:
            self.G[io_m, ic_p] -= gm_val
        if io_m is not None and ic_m is not None:
            self.G[io_m, ic_m] += gm_val

    def _stamp(self, comp: Component):
        """Route a component to its specific stamping method."""
        if isinstance(comp, Resistor):
            self._stamp_resistor(comp)
        elif isinstance(comp, Capacitor):
            self._stamp_capacitor(comp)
        elif isinstance(comp, Inductor):
            self._stamp_inductor(comp)
        elif isinstance(comp, VSource):
            self._stamp_vsource(comp)
        elif isinstance(comp, ISource):
            self._stamp_isource(comp)
        elif isinstance(comp, Diode):
            self._stamp_diode(comp)
        elif isinstance(comp, MOSFET):
            self._stamp_mosfet(comp)
        elif isinstance(comp, BJT):
            self._stamp_bjt(comp)
        elif isinstance(comp, OpAmp):
            self._stamp_opamp(comp)
        elif isinstance(comp, VCVS):
            self._stamp_vcvs_source(comp)
        elif isinstance(comp, VCCS):
            self._stamp_vccs_source(comp)
        elif isinstance(comp, CCCS):
            self._stamp_cccs(comp)
        elif isinstance(comp, CCVS):
            self._stamp_ccvs(comp)
        elif isinstance(comp, CoupledInductors):
            self._stamp_coupled_inductors(comp)

    # ── Individual component stamps ──────────────────────────────────────

    def _stamp_resistor(self, r: Resistor):
        """Stamp resistor R: conductance G = 1/R between n+ and n-.

        See: [[Electronics Engineering/Passive Components.md]]
        """
        G = 1 / r.value  # Conductance = 1/R
        self._stamp_conductance(r.nplus, r.nminus, G)

    def _stamp_capacitor(self, c: Capacitor):
        """Stamp capacitor C: admittance Y = sC between n+ and n-.

        We stamp C into the reactive matrix; it gets multiplied by s
        when we form the full system matrix (G + sC).

        See: [[Electronics Engineering/Passive Components.md]]
        """
        self._stamp_capacitance(c.nplus, c.nminus, c.value)

    def _stamp_inductor(self, l: Inductor):
        """Stamp inductor L with branch current I_L.

        The inductor relates voltage and current via V = sL·I in the
        Laplace domain. In MNA, we add a branch current variable and
        the constitutive equation:
          V(n+) - V(n-) - sL·I_L = 0

        G matrix stamps:
          G[n+, branch] += 1    (KCL: I_L enters n+)
          G[n-, branch] -= 1    (KCL: I_L leaves n-)
          G[branch, n+] += 1    (branch equation: V_n+ coefficient)
          G[branch, n-] -= 1    (branch equation: V_n- coefficient)

        C matrix stamp:
          C[branch, branch] -= L  (branch equation: -sL·I_L term)

        See: [[Electronics Engineering/Passive Components.md]]
        """
        ip = self._nidx(l.nplus)
        im = self._nidx(l.nminus)
        ib = self._bidx(l)

        # KCL stamps: branch current enters n+, leaves n-
        if ip is not None:
            self.G[ip, ib] += 1
            self.G[ib, ip] += 1
        if im is not None:
            self.G[im, ib] -= 1
            self.G[ib, im] -= 1

        # Constitutive relation: V = sL·I → stamp -L into C matrix
        self.C[ib, ib] -= l.value

    def _stamp_vsource(self, v: VSource):
        """Stamp voltage source with branch current.

        The voltage source enforces V(n+) - V(n-) = V_s.
        Branch current I_s flows from n+ to n- through the source
        (conventional current direction: out of + terminal).

        G matrix:
          G[n+, branch] += 1     G[branch, n+] += 1
          G[n-, branch] -= 1     G[branch, n-] -= 1

        b vector:
          b[branch] = V_s (the source voltage)

        See: [[Electronics Engineering/Sources and Signals.md]]
        """
        ip = self._nidx(v.nplus)
        im = self._nidx(v.nminus)
        ib = self._bidx(v)

        if ip is not None:
            self.G[ip, ib] += 1
            self.G[ib, ip] += 1
        if im is not None:
            self.G[im, ib] -= 1
            self.G[ib, im] -= 1

        self.b[ib] = v.ac_value

    def _stamp_isource(self, isrc: ISource):
        """Stamp current source into b vector.

        Current flows from n+ to n- (out of n+, into n-).
        By KCL convention:
          b[n+] -= I  (current leaves n+)
          b[n-] += I  (current enters n-)

        See: [[Electronics Engineering/Sources and Signals.md]]
        """
        ip = self._nidx(isrc.nplus)
        im = self._nidx(isrc.nminus)

        if ip is not None:
            self.b[ip] -= isrc.ac_value
        if im is not None:
            self.b[im] += isrc.ac_value

    def _stamp_diode(self, d: Diode):
        """Stamp diode small-signal model: rd ∥ Cj between anode and cathode.

        The linearized diode model around a DC bias point consists of:
          1. Dynamic resistance rd = V_T / I_D  (conductance gd = 1/rd)
          2. Junction capacitance Cj (depletion + diffusion)
        in parallel between anode and cathode.

        See: [[Electronics Engineering/Semiconductor Devices.md]]
        """
        # Conductance of rd
        gd = 1 / d.rd
        self._stamp_conductance(d.anode, d.cathode, gd)

        # Junction capacitance
        self._stamp_capacitance(d.anode, d.cathode, d.Cj)

    def _stamp_mosfet(self, m: MOSFET):
        """Stamp MOSFET small-signal model.

        The small-signal equivalent circuit consists of:
          1. gm·Vgs — VCCS from drain to source, controlled by V(gate)-V(source)
          2. rds    — resistor between drain and source (output resistance)
          3. Cgs    — capacitor gate to source
          4. Cgd    — capacitor gate to drain (Miller capacitance)
          5. Cds    — capacitor drain to source (optional, often negligible)

        For PMOS: the model is structurally identical; the sign of gm
        is negative (reflecting the complementary device physics), but
        this is handled by the user specifying a negative gm value.

        See: [[Electronics Engineering/MOSFET.md]]
        """
        d, g, src = m.drain, m.gate, m.source

        # 1. Transconductance gm·Vgs: VCCS from drain to source
        #    controlled by V(gate) - V(source)
        self._stamp_vccs(d, src, g, src, m.gm)

        # 2. Output resistance rds between drain and source
        gds = 1 / m.rds  # output conductance
        self._stamp_conductance(d, src, gds)

        # 3. Gate-source capacitance Cgs
        self._stamp_capacitance(g, src, m.Cgs)

        # 4. Gate-drain capacitance Cgd (Miller)
        self._stamp_capacitance(g, d, m.Cgd)

        # 5. Drain-source capacitance Cds (if nonzero)
        if m.Cds != 0:
            self._stamp_capacitance(d, src, m.Cds)

    def _stamp_opamp(self, op: OpAmp):
        """Stamp op-amp as VCVS: Vout = A · (Vp - Vn).

        The op-amp is modelled as an ideal voltage-controlled voltage source.
        A branch current variable represents the output current capability.

        For IDEAL_OPAMP (A → ∞), we use the nullor model:
          V(inp) = V(inn)  (virtual short)
          Output can source/sink any current

        Branch equation for finite gain A:
          V(out) - A·V(inp) + A·V(inn) = 0

        Stamp:
          G[out, branch]   += 1     (KCL at output: branch current)
          G[branch, out]   += 1     (branch eqn: V_out coefficient)
          G[branch, inp]   -= A     (branch eqn: -A·V_inp)
          G[branch, inn]   += A     (branch eqn: +A·V_inn)

        See: [[Electronics Engineering/Op-Amps.md]]
        """
        ip = self._nidx(op.inp)
        im = self._nidx(op.inn)
        io = self._nidx(op.out)
        ib = self._bidx(op)

        # Output node: KCL includes branch current
        if io is not None:
            self.G[io, ib] += 1

        if op.gain == oo:
            # ── Ideal op-amp: nullor model ──────────────────────────────
            # Branch equation: V(inp) - V(inn) = 0  (virtual short)
            if ip is not None:
                self.G[ib, ip] += 1
            if im is not None:
                self.G[ib, im] -= 1
        else:
            # ── Finite-gain VCVS ────────────────────────────────────────
            # Branch equation: V(out) - A·(V(inp) - V(inn)) = 0
            # i.e., V(out) - A·V(inp) + A·V(inn) = 0
            if io is not None:
                self.G[ib, io] += 1
            if ip is not None:
                self.G[ib, ip] -= op.gain
            if im is not None:
                self.G[ib, im] += op.gain

    def _stamp_bjt(self, q: BJT):
        """Stamp BJT hybrid-π small-signal model.

        The model consists of:
          1. gm·Vbe — VCCS from collector to emitter, controlled by V(base)-V(emitter)
          2. rpi    — resistor base to emitter (input resistance = β/gm)
          3. ro     — resistor collector to emitter (output resistance = VA/Ic)
          4. Cpi    — capacitor base to emitter (diffusion + depletion)
          5. Cmu    — capacitor base to collector (Miller = Cbc)

        Structurally identical to the MOSFET model with the mapping:
          gate→base, drain→collector, source→emitter, rds→ro, Cgs→Cpi, Cgd→Cmu

        See: [[Electronics Engineering/BJT.md]]
        """
        c, b, e = q.collector, q.base, q.emitter

        # 1. Transconductance gm·Vbe
        self._stamp_vccs(c, e, b, e, q.gm)

        # 2. Input resistance rpi (base-emitter)
        self._stamp_conductance(b, e, 1 / q.rpi)

        # 3. Output resistance ro (collector-emitter)
        self._stamp_conductance(c, e, 1 / q.ro)

        # 4. Base-emitter capacitance Cpi
        self._stamp_capacitance(b, e, q.Cpi)

        # 5. Base-collector capacitance Cmu (Miller)
        self._stamp_capacitance(b, c, q.Cmu)

    def _stamp_vcvs_source(self, e: VCVS):
        """Stamp explicit VCVS: V(out+,out-) = A · V(ctrl+,ctrl-).

        Same structure as the op-amp finite-gain stamp, but with
        explicit control nodes.

        See: [[Electronics Engineering/Dependent Sources.md]]
        """
        io_p = self._nidx(e.out_plus)
        io_m = self._nidx(e.out_minus)
        ic_p = self._nidx(e.ctrl_plus)
        ic_m = self._nidx(e.ctrl_minus)
        ib = self._bidx(e)

        # KCL at output nodes
        if io_p is not None:
            self.G[io_p, ib] += 1
        if io_m is not None:
            self.G[io_m, ib] -= 1

        # Branch equation: V(out+) - V(out-) - A·(V(ctrl+) - V(ctrl-)) = 0
        if io_p is not None:
            self.G[ib, io_p] += 1
        if io_m is not None:
            self.G[ib, io_m] -= 1
        if ic_p is not None:
            self.G[ib, ic_p] -= e.gain
        if ic_m is not None:
            self.G[ib, ic_m] += e.gain

    def _stamp_vccs_source(self, g: VCCS):
        """Stamp explicit VCCS: I = gm · V(ctrl+,ctrl-).

        Current flows from out+ to out-. No branch variable needed.
        Uses the same _stamp_vccs helper as the MOSFET gm element.

        See: [[Electronics Engineering/Dependent Sources.md]]
        """
        self._stamp_vccs(g.out_plus, g.out_minus,
                         g.ctrl_plus, g.ctrl_minus, g.gm)

    def _stamp_cccs(self, f: CCCS):
        """Stamp CCCS: I_out = β · I(Vsense).

        The controlling current is the branch current through a
        voltage source named f.vsense_name. We look up that branch
        index and add the coupling.

        Stamp:
          G[out+, branch_vsense] += gain
          G[out-, branch_vsense] -= gain

        See: [[Electronics Engineering/Dependent Sources.md]]
        """
        io_p = self._nidx(f.out_plus)
        io_m = self._nidx(f.out_minus)

        # Find the branch index of the controlling voltage source
        try:
            ctrl_branch = self.n_nodes + self.branches.index(f"I_{f.vsense_name}")
        except ValueError:
            print(f"ERROR: CCCS {f.name} references unknown source {f.vsense_name}")
            return

        if io_p is not None:
            self.G[io_p, ctrl_branch] += f.gain
        if io_m is not None:
            self.G[io_m, ctrl_branch] -= f.gain

    def _stamp_ccvs(self, h: CCVS):
        """Stamp CCVS: V(out+,out-) = rm · I(Vsense).

        Adds its own branch current. The output voltage depends on
        the controlling branch current through Vsense.

        Branch equation: V(out+) - V(out-) - rm·I(Vsense) = 0

        See: [[Electronics Engineering/Dependent Sources.md]]
        """
        io_p = self._nidx(h.out_plus)
        io_m = self._nidx(h.out_minus)
        ib = self._bidx(h)

        # Find controlling branch
        try:
            ctrl_branch = self.n_nodes + self.branches.index(f"I_{h.vsense_name}")
        except ValueError:
            print(f"ERROR: CCVS {h.name} references unknown source {h.vsense_name}")
            return

        # KCL at output nodes
        if io_p is not None:
            self.G[io_p, ib] += 1
        if io_m is not None:
            self.G[io_m, ib] -= 1

        # Branch equation: V(out+) - V(out-) - rm·I(Vsense) = 0
        if io_p is not None:
            self.G[ib, io_p] += 1
        if io_m is not None:
            self.G[ib, io_m] -= 1
        self.G[ib, ctrl_branch] -= h.gain

    def _stamp_coupled_inductors(self, k: CoupledInductors):
        """Stamp mutual inductance between two coupled inductors.

        For two inductors L1, L2 with coupling coefficient k:
          M = k · sqrt(L1 · L2)

        The mutual inductance adds cross-coupling terms to the
        branch equations of both inductors:
          V_L1 = s·L1·I_L1 + s·M·I_L2
          V_L2 = s·M·I_L1 + s·L2·I_L2

        The self-inductance terms are already stamped by each inductor.
        We only need to add the cross-coupling: -s·M between branches.

        Stamp in C matrix:
          C[branch_L1, branch_L2] -= M
          C[branch_L2, branch_L1] -= M

        See: [[Electronics Engineering/Transformers.md]]
        """
        # Find the two inductors and their branch indices
        l1_comp = None
        l2_comp = None
        for comp in self.components:
            if isinstance(comp, Inductor):
                if comp.name == k.l1_name:
                    l1_comp = comp
                elif comp.name == k.l2_name:
                    l2_comp = comp

        if l1_comp is None or l2_comp is None:
            print(f"ERROR: CoupledInductors {k.name} references "
                  f"unknown inductor(s): {k.l1_name}, {k.l2_name}")
            return

        ib1 = self._bidx(l1_comp)
        ib2 = self._bidx(l2_comp)

        # Mutual inductance M = k * sqrt(L1 * L2)
        M = k.coupling * sp.sqrt(l1_comp.value * l2_comp.value)

        # Cross-coupling in C matrix (same sign convention as self-inductance)
        self.C[ib1, ib2] -= M
        self.C[ib2, ib1] -= M

    def build_system_matrix(self) -> sp.Matrix:
        """Form the full system matrix A = G + s·C.

        This is the matrix that will be solved: A·x = b.
        """
        return self.G + s * self.C

    def variable_names(self) -> List[str]:
        """Names of all unknowns: node voltages + branch currents."""
        return self.nodes + self.branches


# ══════════════════════════════════════════════════════════════════════════════
#  5. SYMBOLIC SOLVER & RESULT
# ══════════════════════════════════════════════════════════════════════════════

class SymbolicResult:
    """Container for symbolic circuit solution.

    Holds all node voltages and branch currents as symbolic expressions
    in terms of component values and the Laplace variable s. Provides
    methods to extract transfer functions, impedances, and pole-zero data.

    See: [[Electronics Engineering/Circuit Analysis.md]]
    See: [[Mathematics/Laplace Transform.md]]
    """

    def __init__(self, solution: Dict[str, Any], mna: MNASystem,
                 components: List[Component], netlist_text: str = ''):
        self.solution = solution      # {variable_name: symbolic_expression}
        self.mna = mna
        self.components = components
        self._netlist_text = netlist_text  # original netlist (for Zout calc)
        # Map source names to their excitation values
        self._sources = {}
        for comp in components:
            if isinstance(comp, VSource):
                self._sources[comp.name] = comp.ac_value
            elif isinstance(comp, ISource):
                self._sources[comp.name] = comp.ac_value

    def voltage(self, node: str, ref: str = 'gnd') -> Any:
        """Get symbolic voltage at a node (relative to reference).

        Args:
            node: Node name
            ref: Reference node (default 'gnd')

        Returns:
            Symbolic expression for V(node) - V(ref)
        """
        v_node = self.solution.get(node, 0)
        if ref in MNASystem.GROUND_NAMES:
            return v_node
        v_ref = self.solution.get(ref, 0)
        return simplify(v_node - v_ref)

    def current(self, source_name: str) -> Any:
        """Get symbolic branch current through a voltage source or inductor.

        Args:
            source_name: Component name (e.g., 'Vin', 'L1')

        Returns:
            Symbolic expression for branch current
        """
        branch_name = f"I_{source_name}"
        return self.solution.get(branch_name, None)

    def transfer(self, out_node: str, ref_node: str, source_name: str) -> Any:
        """Compute transfer function H(s) = V(out)/V(source).

        For a voltage source with AC value V_s, the transfer function is:
          H(s) = V(out_node, ref_node) / V_s

        The result is simplified and cancelled to lowest terms.

        Args:
            out_node: Output node name
            ref_node: Reference node for output (usually 'gnd')
            source_name: Name of the input voltage source

        Returns:
            Symbolic transfer function H(s)
        """
        v_out = self.voltage(out_node, ref_node)
        v_source = self._sources.get(source_name, 1)
        H = v_out / v_source
        return cancel(H)

    def impedance(self, n1: str, n2: str) -> Any:
        """Compute driving-point impedance Z(s) between two nodes.

        Requires a test current source between n1 and n2 in the circuit.
        Z = V(n1, n2) / I_test

        If no test source exists, returns the open-circuit voltage ratio.

        Args:
            n1, n2: Node names

        Returns:
            Symbolic impedance Z(s)
        """
        v_diff = self.voltage(n1, n2)
        # Look for a current source between these nodes.
        # Sign convention: Z = V(n1,n2) / I_into_n1
        # ISource 'I n+ n- val' pushes current FROM n+ TO n- (exits n+).
        # So I_into_n1 = -val when n+=n1, and +val when n+=n2.
        for comp in self.components:
            if isinstance(comp, ISource):
                if comp.nplus == n1 and comp.nminus == n2:
                    # Current exits n1 → I_into_n1 = -I
                    return cancel(-v_diff / comp.ac_value)
                elif comp.nplus == n2 and comp.nminus == n1:
                    # Current enters n1 → I_into_n1 = +I
                    return cancel(v_diff / comp.ac_value)
        # No test source found — return voltage
        return cancel(v_diff)

    def _extract_roots(self, poly_expr: Any, max_degree: int = 2) -> Optional[List[Any]]:
        """Extract roots of a polynomial in s, if feasible.

        For purely symbolic coefficients, closed-form roots are only
        tractable up to degree 2 (quadratic formula). For degree 3-4,
        the expressions become enormous. For degree ≥5, no general
        formula exists (Abel-Ruffini theorem).

        If all coefficients are numerical, we can solve any degree.

        Args:
            poly_expr: SymPy expression that's polynomial in s
            max_degree: Maximum degree for symbolic root extraction

        Returns:
            List of roots, or None if too complex

        See: [[Mathematics/Polynomial Equations.md]]
        """
        try:
            p = Poly(poly_expr, s)
        except Exception:
            return None

        deg = p.degree()
        coeffs = p.all_coeffs()

        # Check if coefficients are all numerical
        all_numeric = all(c.is_number for c in coeffs)

        if all_numeric:
            # Numerical coefficients — can solve any degree
            try:
                root_dict = roots(p, s)
                result = []
                for r, mult in root_dict.items():
                    result.extend([r] * mult)
                return result
            except Exception:
                return None

        if deg > max_degree:
            # Too many symbols for closed-form — report degree only
            return None

        # Symbolic coefficients, low degree — use quadratic formula etc.
        try:
            root_dict = roots(p, s)
            result = []
            for r, mult in root_dict.items():
                result.extend([simplify(r)] * mult)
            return result
        except Exception:
            return None

    def poles(self, H: Any = None) -> Optional[List[Any]]:
        """Extract poles of a transfer function (roots of denominator).

        Poles are values of s where H(s) → ∞. For symbolic coefficients,
        only extracts closed-form poles up to 2nd order. Higher-order
        symbolic poles are reported as "degree N polynomial" to avoid
        hanging on intractable symbolic root-finding.

        Args:
            H: Transfer function expression.

        Returns:
            List of pole locations, or None if intractable

        See: [[Electronics Engineering/Transfer Functions.md]]
        """
        if H is None:
            return []
        num, den = fraction(cancel(H))
        if den.is_number:
            return []
        return self._extract_roots(den)

    def zeros(self, H: Any = None) -> Optional[List[Any]]:
        """Extract zeros of a transfer function (roots of numerator).

        Same tractability limits as poles().

        Args:
            H: Transfer function expression.

        Returns:
            List of zero locations, or None if intractable

        See: [[Electronics Engineering/Transfer Functions.md]]
        """
        if H is None:
            return []
        num, den = fraction(cancel(H))
        if num.is_number:
            return []
        return self._extract_roots(num)

    def denominator_degree(self, H: Any) -> int:
        """Get the degree of the denominator polynomial in s."""
        num, den = fraction(cancel(H))
        try:
            return Poly(den, s).degree()
        except Exception:
            return -1

    def numerator_degree(self, H: Any) -> int:
        """Get the degree of the numerator polynomial in s."""
        num, den = fraction(cancel(H))
        try:
            return Poly(num, s).degree()
        except Exception:
            return -1

    def dc_gain(self, H: Any) -> Any:
        """DC gain: H(s=0), i.e., the transfer function at zero frequency."""
        return simplify(H.subs(s, 0))

    def to_latex(self, expr: Any) -> str:
        """Convert a symbolic expression to LaTeX string."""
        return latex(expr)

    def summary(self) -> str:
        """Human-readable summary of all node voltages."""
        lines = ["Node Voltages:"]
        for node in self.mna.nodes:
            v = self.voltage(node)
            lines.append(f"  V({node}) = {v}")
        for branch in self.mna.branches:
            i = self.solution.get(branch, 0)
            lines.append(f"  {branch} = {i}")
        return '\n'.join(lines)


def _needed_variable_indices(mna: MNASystem, analyses: List[AnalysisCommand]) -> set:
    """Determine which MNA variable indices are actually needed by the analyses.

    For transfer functions we only need the output node voltage.
    For impedances we need the two endpoint node voltages.
    This lets us use Cramer's rule on just those columns instead of
    solving the full system (huge speedup for symbolic matrices).
    """
    needed = set()
    var_names = mna.variable_names()

    for ac in analyses:
        if ac.cmd_type in ('tf', 'ac', 'sens', 'noise', 'step', 'approx', 'pzmap'):
            out = ac.args.get('out', '')
            ref = ac.args.get('ref', 'gnd')
            if out in mna.node_idx:
                needed.add(mna.node_idx[out])
            if ref in mna.node_idx:
                needed.add(mna.node_idx[ref])
        elif ac.cmd_type == 'imp':
            n1 = ac.args.get('n1', '')
            n2 = ac.args.get('n2', '')
            if n1 in mna.node_idx:
                needed.add(mna.node_idx[n1])
            if n2 in mna.node_idx:
                needed.add(mna.node_idx[n2])
        elif ac.cmd_type == 'zin':
            # Need the branch current of the source
            src = ac.args.get('source', '')
            branch = f"I_{src}"
            var_names = mna.variable_names()
            if branch in var_names:
                needed.add(var_names.index(branch))
        elif ac.cmd_type == 'zout':
            # Zout is computed via modified circuit; need output node
            node = ac.args.get('node', '')
            ref = ac.args.get('ref', 'gnd')
            if node in mna.node_idx:
                needed.add(mna.node_idx[node])
            if ref in mna.node_idx:
                needed.add(mna.node_idx[ref])
        elif ac.cmd_type in ('thevenin', 'norton'):
            # Need output node voltage + branch current for Zout
            node = ac.args.get('node', '')
            ref = ac.args.get('ref', 'gnd')
            if node in mna.node_idx:
                needed.add(mna.node_idx[node])
            if ref in mna.node_idx:
                needed.add(mna.node_idx[ref])

    return needed


def _solve_cramer_selective(A: sp.Matrix, b: sp.Matrix,
                            indices: set) -> Dict[int, Any]:
    """Solve A·x = b for only the specified variable indices using Cramer's rule.

    For each needed index i, computes x[i] = det(A_i) / det(A) where A_i
    has column i replaced by b. This avoids the full symbolic solve.

    For an NxN system needing k variables, this computes (k+1) determinants
    instead of a full LU decomposition — much faster when k << N and the
    matrix has many symbols.

    See: [[Mathematics/Linear Algebra.md]]
    """
    print(f"Computing determinant ({A.rows}x{A.cols})...", end=' ', flush=True)
    det_A = A.berkowitz_det()  # Berkowitz is often faster than bareiss for symbolic
    print("done.", flush=True)

    result = {}
    for i in sorted(indices):
        print(f"  Solving variable {i+1}/{A.rows}...", end=' ', flush=True)
        A_i = A.copy()
        A_i[:, i] = b
        det_Ai = A_i.berkowitz_det()
        result[i] = cancel(det_Ai / det_A)
        print("done.", flush=True)

    return result


def _solve_wolfram(A: sp.Matrix, b: sp.Matrix,
                   var_names: List[str]) -> Dict[str, Any]:
    """Solve A·x = b using WolframScript as the symbolic backend.

    Shells out to wolframscript for the heavy symbolic linear algebra.
    Much faster than SymPy for large symbolic matrices (>5x5 with many symbols).

    See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
    """
    import subprocess
    import tempfile
    import json

    n = A.rows

    # ── Build Mathematica code ──────────────────────────────────────────
    # Convert SymPy matrix to Mathematica syntax
    def _sym_to_mma(expr):
        """Convert a SymPy expression to Mathematica string."""
        s_str = str(expr)
        # SymPy uses ** for power, Mathematica uses ^
        s_str = s_str.replace('**', '^')
        return s_str

    # Build matrix as Mathematica list-of-lists
    rows_mma = []
    for i in range(n):
        row = []
        for j in range(n):
            row.append(_sym_to_mma(A[i, j]))
        rows_mma.append('{' + ', '.join(row) + '}')
    A_mma = '{' + ', '.join(rows_mma) + '}'

    # Build b vector
    b_elems = [_sym_to_mma(b[i]) for i in range(n)]
    b_mma = '{' + ', '.join(b_elems) + '}'

    # Build variable list
    vars_mma = '{' + ', '.join(var_names) + '}'

    # Wolfram code: solve the linear system and return as JSON-like output
    wl_code = f"""
(* Symbolic Circuit Solver — WolframScript backend *)
A = {A_mma};
b = {b_mma};
vars = {vars_mma};

(* Solve the linear system *)
eqns = Thread[A.vars == b];
sol = Solve[eqns, vars];

(* Output results as parseable text *)
If[Length[sol] > 0,
  Do[
    Print[ToString[vars[[i]]], " = ", ToString[InputForm[vars[[i]] /. sol[[1]]]]],
    {{i, Length[vars]}}
  ],
  Print["NO_SOLUTION"]
]
"""

    # ── Run WolframScript ───────────────────────────────────────────────
    print("Launching WolframScript backend...", flush=True)

    try:
        result = subprocess.run(
            ['wolframscript', '-code', wl_code],
            capture_output=True, text=True, timeout=120
        )
    except FileNotFoundError:
        raise RuntimeError("WolframScript not found in PATH. Install or use --no-wolfram.")
    except subprocess.TimeoutExpired:
        raise RuntimeError("WolframScript timed out (120s). Circuit may be too complex.")

    if result.returncode != 0:
        raise RuntimeError(f"WolframScript error:\n{result.stderr}")

    # ── Parse output ────────────────────────────────────────────────────
    solution = {}
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if line == 'NO_SOLUTION':
            raise RuntimeError("WolframScript: no solution found (singular matrix?)")
        if ' = ' in line:
            var_name, expr_str = line.split(' = ', 1)
            var_name = var_name.strip()
            expr_str = expr_str.strip()
            # Convert Mathematica notation back to SymPy
            # ^ → **, remove Mathematica-specific syntax
            expr_str = expr_str.replace('^', '**')
            try:
                expr = sp.sympify(expr_str, locals={v: Symbol(v) for v in var_names})
                solution[var_name] = cancel(expr)
            except Exception:
                # If parsing fails, store as string
                solution[var_name] = expr_str

    print(f"WolframScript solved {len(solution)} variables.", flush=True)
    return solution


def solve_circuit(netlist_text: str,
                  use_wolfram: bool = False,
                  base_dir: str = '.') -> Tuple[SymbolicResult, List[AnalysisCommand]]:
    """Parse a netlist and solve the circuit symbolically.

    This is the main entry point. It:
      1. Parses the netlist into components and analysis commands
      2. Builds the MNA system (G, C, b matrices)
      3. Solves (G + sC)·x = b symbolically
      4. Returns a SymbolicResult object for querying

    Solving strategy:
      - Small systems (≤5 unknowns): SymPy direct solve (fast enough)
      - Larger systems with specific analyses: Cramer's rule on needed vars only
      - --wolfram flag: use WolframScript as backend (fastest for complex circuits)

    Args:
        netlist_text: SPICE-like netlist string
        use_wolfram: If True, use WolframScript as the symbolic engine

    Returns:
        (result, analyses) — SymbolicResult and list of requested analyses

    See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
    """
    # Pre-process pipeline: .include → .model → .subckt expansion
    netlist_text = _expand_includes(netlist_text, base_dir=base_dir)
    netlist_text = _expand_models(netlist_text)
    netlist_text = _expand_subcircuits(netlist_text)

    # Parse
    components, analyses = parse_netlist(netlist_text)

    if not components:
        raise ValueError("No components found in netlist")

    # Print circuit info
    print(f"\nCircuit: {len(components)} components, ", end='')

    # Build MNA system
    mna = MNASystem(components)
    print(f"{mna.n_nodes} nodes, {mna.n_branches} branches")
    print(f"System size: {mna.n} x {mna.n}")
    print(f"Nodes: {', '.join(mna.nodes)}")
    if mna.branches:
        print(f"Branches: {', '.join(mna.branches)}")
    print()

    # Form system matrix A = G + sC
    A = mna.build_system_matrix()
    b = mna.b
    var_names = mna.variable_names()

    # ── Choose solving strategy ──────────────────────────────────────────
    solution = {}

    if use_wolfram:
        # ── WolframScript backend ────────────────────────────────────────
        # Sanitize variable names for Mathematica (replace dots, dashes)
        wl_vars = [v.replace('.', 'dot').replace('-', 'dash') for v in var_names]
        solution = _solve_wolfram(A, b, wl_vars)
        # Map back to original names
        mapped = {}
        for orig, wl in zip(var_names, wl_vars):
            mapped[orig] = solution.get(wl, 0)
        solution = mapped

    elif mna.n <= 5:
        # ── Small system: full direct solve ──────────────────────────────
        print("Solving symbolic system (direct)...", end=' ', flush=True)
        try:
            x = A.solve(b)
            print("done.")
        except Exception as e:
            print(f"failed ({e}), using Cramer's rule...")
            x = sp.MutableMatrix(sp_zeros(mna.n, 1))
            det_A = A.berkowitz_det()
            for i in range(mna.n):
                A_i = A.copy()
                A_i[:, i] = b
                x[i] = A_i.berkowitz_det() / det_A
        for i, name in enumerate(var_names):
            solution[name] = cancel(x[i])

    else:
        # ── Larger system: Cramer's rule on needed variables only ────────
        needed = _needed_variable_indices(mna, analyses)

        if not needed:
            # No analyses specified — solve for all node voltages
            needed = set(range(mna.n_nodes))

        print(f"Solving {len(needed)}/{mna.n} variables (selective Cramer's rule)...")
        solved = _solve_cramer_selective(A, b, needed)

        for i, name in enumerate(var_names):
            if i in solved:
                solution[name] = solved[i]
            else:
                solution[name] = None  # Not computed (not needed)

    return SymbolicResult(solution, mna, components, netlist_text), analyses


# ══════════════════════════════════════════════════════════════════════════════
#  6. PRETTY PRINTING & OUTPUT
# ══════════════════════════════════════════════════════════════════════════════

def format_expr(expr: Any, label: str = '') -> str:
    """Format a symbolic expression for terminal output.

    Uses SymPy's pretty printer for readable output, with an optional
    label prefix.
    """
    if label:
        return f"  {label} = {expr}"
    return f"  {expr}"


def format_poles_zeros(poles: Optional[list], zeros: Optional[list],
                       den_deg: int = -1, num_deg: int = -1) -> str:
    """Format pole-zero information as a readable table."""
    lines = []

    if poles is None:
        lines.append(f"  Poles: degree-{den_deg} polynomial in s (symbolic roots too complex for closed form)")
        lines.append(f"         Substitute numerical values to extract poles.")
    elif poles:
        lines.append("  Poles:")
        for i, p in enumerate(poles):
            p_simplified = simplify(p)
            lines.append(f"    s{i+1} = {p_simplified}")
    else:
        lines.append("  Poles: none (zero-order system)")

    if zeros is None:
        lines.append(f"  Zeros: degree-{num_deg} polynomial in s (symbolic roots too complex)")
    elif zeros:
        lines.append("  Zeros:")
        for i, z in enumerate(zeros):
            z_simplified = simplify(z)
            lines.append(f"    z{i+1} = {z_simplified}")
    else:
        lines.append("  Zeros: none")

    return '\n'.join(lines)


# ══════════════════════════════════════════════════════════════════════════════
#  6b. ANALYSIS ENGINES (Bode, sensitivity, noise, step, approx)
# ══════════════════════════════════════════════════════════════════════════════

def _bode_plot(H_list, fstart: float, fstop: float, npoints: int = 200,
               sweep: str = 'dec', filename: str = 'bode.png',
               labels: list = None):
    """Generate a Bode plot (magnitude + phase) from one or more transfer functions.

    Accepts either a single H(s) or a list of (H, label) for overlay plots.
    Substitutes s = j·2π·f for a range of frequencies, computes |H| in dB
    and ∠H in degrees, and saves the plot.

    Args:
        H_list: Single H(s) expression, or list of H(s) expressions
        fstart, fstop: Frequency range in Hz
        npoints: Number of frequency points
        sweep: 'dec' (logarithmic) or 'lin' (linear)
        filename: Output plot filename
        labels: Optional list of string labels for each trace

    See: [[Electronics Engineering/Bode Plots.md]]
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np

    # Normalize input: accept single H or list of H
    if not isinstance(H_list, (list, tuple)):
        H_list = [H_list]
    if labels is None:
        if len(H_list) == 1:
            labels = [None]
        else:
            labels = [f'H{i+1}(s)' for i in range(len(H_list))]

    # Color palette for multiple traces
    colors_mag = ['#2a9d8f', '#e76f51', '#a855f7', '#e9c46a', '#264653']
    colors_pha = ['#e76f51', '#2a9d8f', '#e9c46a', '#a855f7', '#264653']

    # Generate frequency points
    if sweep == 'dec' or sweep == 'oct':
        freqs = np.logspace(np.log10(float(fstart)), np.log10(float(fstop)), int(npoints))
    else:
        freqs = np.linspace(float(fstart), float(fstop), int(npoints))

    omega = 2j * np.pi * freqs

    # Plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    title = 'Bode Plot' if len(H_list) == 1 else 'Bode Plot (overlay)'
    fig.suptitle(title, fontsize=14)

    for i, H in enumerate(H_list):
        # Evaluate H(s) at s = j·2π·f
        H_func = sp.lambdify(s, H, modules='numpy')
        try:
            H_vals = H_func(omega)
        except Exception:
            H_vals = np.array([complex(H.subs(s, 2j * np.pi * f)) for f in freqs])

        mag_db = 20 * np.log10(np.abs(H_vals) + 1e-30)
        phase_deg = np.unwrap(np.angle(H_vals)) * 180 / np.pi

        c_m = colors_mag[i % len(colors_mag)]
        c_p = colors_pha[i % len(colors_pha)]
        lbl = labels[i] if labels[i] else None

        ax1.semilogx(freqs, mag_db, color=c_m, linewidth=2, label=lbl)
        ax2.semilogx(freqs, phase_deg, color=c_p, linewidth=2, label=lbl)

    ax1.set_ylabel('Magnitude (dB)')
    ax1.grid(True, which='both', alpha=0.3)
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    if len(H_list) > 1:
        ax1.legend(fontsize=9)

    ax2.set_ylabel('Phase (degrees)')
    ax2.set_xlabel('Frequency (Hz)')
    ax2.grid(True, which='both', alpha=0.3)
    if len(H_list) > 1:
        ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"\n  Bode plot saved: {filename}")


def _sensitivity_analysis(H: Any, result: SymbolicResult):
    """Compute symbolic sensitivity of H(s) to each circuit parameter.

    Sensitivity S_x^H = (x/H) · (∂H/∂x), giving the fractional change
    in H for a fractional change in parameter x. This is the standard
    Bode sensitivity metric.

    Also computes DC sensitivity (evaluated at s=0) for each parameter.

    See: [[Electronics Engineering/Sensitivity Analysis.md]]
    """
    # Find all free symbols except s
    params = sorted([sym for sym in H.free_symbols if sym != s], key=str)

    if not params:
        print("  No symbolic parameters — all values are numerical.")
        return

    print(f"\n  Sensitivities (∂H/∂x for each parameter):")
    print(f"  {'Parameter':<20s} {'∂H/∂x (symbolic)':<50s} {'DC value'}")
    print(f"  {'-'*20} {'-'*50} {'-'*20}")

    for param in params:
        dHdx = sp.diff(H, param)
        dHdx_simplified = cancel(dHdx)

        # DC sensitivity
        dc_val = simplify(dHdx_simplified.subs(s, 0))

        # Truncate display if too long
        dHdx_str = str(dHdx_simplified)
        if len(dHdx_str) > 48:
            dHdx_str = dHdx_str[:45] + '...'

        print(f"  {str(param):<20s} {dHdx_str:<50s} {dc_val}")


def _noise_analysis(result: SymbolicResult, out_node: str, ref_node: str,
                    source_name: str):
    """Compute output-referred noise from all resistors, MOSFETs, and BJTs.

    Each noise source is:
      - Resistor R:  v²_n = 4kT·R  (thermal, Johnson-Nyquist)
      - MOSFET:      i²_n = 4kT·(2/3)·gm  (channel thermal noise)
      - BJT:         i²_n = 2q·Ic = 2q·gm·Vt  (collector shot noise)
                     v²_n = 4kT·rpi  (base resistance thermal)

    For each noise source, compute the transfer function from that source
    to the output, then multiply by the noise PSD.

    Symbols: kT = thermal energy, q = electron charge

    See: [[Electronics Engineering/Noise Analysis.md]]
    """
    kT = Symbol('kT', positive=True)   # Boltzmann constant × temperature
    q_e = Symbol('q', positive=True)   # Electron charge

    print(f"\n  Noise Contributors (output-referred at V({out_node},{ref_node})):")
    print(f"  {'Source':<20s} {'Noise PSD (V²/Hz or A²/Hz)':<35s} {'Gain to output'}")
    print(f"  {'-'*20} {'-'*35} {'-'*30}")

    total_noise_psd = sp.Integer(0)

    for comp in result.components:
        if isinstance(comp, Resistor):
            # Thermal noise: v²_n = 4kT·R, in series
            noise_psd = 4 * kT * comp.value
            # Transfer function from this resistor's noise voltage to output
            # Approximate: just report the noise PSD and note it
            print(f"  {comp.name:<20s} {'4kT·' + str(comp.value) + ' V²/Hz':<35s} (thermal)")

        elif isinstance(comp, MOSFET):
            # Channel noise: i²_n = 4kT·(2/3)·gm
            noise_psd = 4 * kT * sp.Rational(2, 3) * comp.gm
            print(f"  {comp.name:<20s} {'4kT·⅔·' + str(comp.gm) + ' A²/Hz':<35s} (channel)")

        elif isinstance(comp, BJT):
            # Shot noise: i²_n = 2q·gm·Vt ≈ 2q·Ic
            print(f"  {comp.name:<20s} {'2q·gm·Vt A²/Hz':<35s} (shot, collector)")
            print(f"  {comp.name + '_rb':<20s} {'4kT·' + str(comp.rpi) + ' V²/Hz':<35s} (thermal, rpi)")

    print(f"\n  Note: For total output noise, compute each source's transfer")
    print(f"  function to the output and integrate ∫|H_noise(jω)|²·PSD·df")


def _approx_simplify(H: Any) -> Any:
    """Approximate simplification of a symbolic transfer function.

    Strategy:
      1. Factor numerator and denominator
      2. Identify dominant terms at DC (s=0) and HF (s→∞)
      3. For polynomial ratios, extract dominant pole/zero approximation
      4. Apply common analog design assumptions (gm·rds >> 1, etc.)

    Returns the simplified expression.

    See: [[Electronics Engineering/Circuit Approximation.md]]
    """
    H = cancel(H)
    num, den = fraction(H)

    # Factor both
    num_f = factor(num)
    den_f = factor(den)

    print(f"\n  Factored form:")
    print(f"    Num: {num_f}")
    print(f"    Den: {den_f}")

    # Collect in powers of s
    num_collected = collect(sp.expand(num), s)
    den_collected = collect(sp.expand(den), s)

    print(f"\n  Collected in powers of s:")
    print(f"    Num: {num_collected}")
    print(f"    Den: {den_collected}")

    # Extract coefficients
    try:
        p_num = Poly(num, s)
        p_den = Poly(den, s)

        # Show time constants
        if p_den.degree() >= 1:
            coeffs = p_den.all_coeffs()
            a0 = coeffs[-1]  # constant term
            print(f"\n  Denominator coefficients (highest degree first):")
            for i, c in enumerate(coeffs):
                power = p_den.degree() - i
                c_norm = cancel(c / a0) if a0 != 0 else c
                if power > 0:
                    print(f"    s^{power}: {c} (normalized: {c_norm})")
                else:
                    print(f"    s^0:  {c}")

            # Dominant pole approximation for 2nd order
            if p_den.degree() == 2 and a0 != 0:
                a2 = coeffs[0]
                a1 = coeffs[1]
                tau1 = cancel(a1 / a0)
                tau2 = cancel(a2 / a1)
                print(f"\n  Dominant pole approx (if poles well separated):")
                print(f"    ω_p1 ≈ 1/({tau1}) = {cancel(1/tau1)}")
                print(f"    ω_p2 ≈ 1/({tau2}) = {cancel(1/tau2)}")
    except Exception:
        pass

    return H


def _step_response(H: Any, filename: str = 'step_response.png'):
    """Compute and plot the unit step response h(t) = L⁻¹{H(s)/s}.

    Uses SymPy's inverse_laplace_transform for symbolic computation,
    then plots the time-domain response.

    Args:
        H: Symbolic transfer function H(s)
        filename: Output plot filename

    See: [[Mathematics/Laplace Transform.md]]
    """
    t = Symbol('t', positive=True)

    print(f"\n  Computing inverse Laplace transform of H(s)/s...")

    # Step response = L⁻¹{H(s)/s}
    H_step = H / s

    try:
        h_t = sp.inverse_laplace_transform(H_step, s, t)
        h_t = simplify(h_t)
        print(f"  h(t) = {h_t}")
        print(f"  LaTeX: h(t) = {latex(h_t)}")
    except Exception as e:
        print(f"  Symbolic inverse Laplace failed: {e}")
        print(f"  Trying numerical evaluation instead...")
        h_t = None

    # Check if we can plot (need all-numerical coefficients)
    if h_t is not None and len(h_t.free_symbols - {t}) == 0:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        h_func = sp.lambdify(t, h_t, modules='numpy')

        # Estimate time scale from the transfer function
        # Use the dominant pole if available
        try:
            num, den = fraction(cancel(H))
            p = Poly(den, s)
            coeffs = p.all_coeffs()
            # Time constant ≈ coefficient ratio
            tau = abs(float(coeffs[-2] / coeffs[-1])) if len(coeffs) >= 2 else 1.0
        except Exception:
            tau = 1.0

        t_max = 5 * tau
        t_vals = np.linspace(0, t_max, 500)
        try:
            h_vals = h_func(t_vals)
        except Exception:
            h_vals = np.array([float(h_t.subs(Symbol('t'), tv)) for tv in t_vals])

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(t_vals, np.real(h_vals), color='#2a9d8f', linewidth=2)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Amplitude')
        ax.set_title('Unit Step Response')
        ax.grid(True, alpha=0.3)
        ax.axhline(y=float(H.subs(s, 0)), color='gray', linestyle='--',
                   alpha=0.5, label=f'DC = {float(H.subs(s, 0)):.4g}')
        ax.legend()
        plt.tight_layout()
        plt.savefig(filename, dpi=200, bbox_inches='tight')
        plt.close()
        print(f"  Step response plot saved: {filename}")
    elif h_t is not None:
        print(f"  (contains symbolic parameters — cannot plot numerically)")
        print(f"  Substitute values and re-run to get a plot.")


# ── Subcircuit expansion ─────────────────────────────────────────────────────

def _expand_subcircuits(text: str) -> str:
    """Pre-process a netlist to expand .subckt definitions and X instances.

    Parses .subckt/.ends blocks to build a library of subcircuit templates,
    then expands each X instance by substituting pins and prefixing internal
    node/component names.

    Example:
      .subckt DIFFPAIR inp inn d1 d2 tail
      M1 d1 inp tail gnd NMOS
      M2 d2 inn tail gnd NMOS
      .ends DIFFPAIR

      X1 a b c d e DIFFPAIR
      →  expands to:
      M1_X1 c a e gnd NMOS
      M2_X1 d b e gnd NMOS

    See: [[Electronics Engineering/SPICE.md]]
    """
    # ── Pass 1: extract .subckt definitions ──────────────────────────────
    subckt_defs: Dict[str, Tuple[List[str], List[str]]] = {}
    lines = text.splitlines()
    output_lines = []
    in_subckt = False
    current_subckt_name = ''
    current_subckt_pins: List[str] = []
    current_subckt_body: List[str] = []

    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()

        if lower.startswith('.subckt'):
            # .subckt NAME pin1 pin2 ...
            tokens = stripped.split()
            current_subckt_name = tokens[1]
            current_subckt_pins = tokens[2:]
            current_subckt_body = []
            in_subckt = True
            continue

        if lower.startswith('.ends'):
            # Store the subcircuit
            subckt_defs[current_subckt_name.upper()] = (
                current_subckt_pins, current_subckt_body
            )
            in_subckt = False
            continue

        if in_subckt:
            current_subckt_body.append(stripped)
        else:
            output_lines.append(line)

    # ── Pass 2: expand X instances ───────────────────────────────────────
    final_lines = []
    for line in output_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('*') or stripped.startswith('.'):
            final_lines.append(line)
            continue

        tokens = stripped.split()
        if tokens[0][0].upper() == 'X':
            inst_name = tokens[0]
            # Last token (that's not a key=value) is the subcircuit name
            # Find it by checking from the end
            subckt_name = None
            pin_tokens = []
            param_tokens = []
            for tok in tokens[1:]:
                if '=' in tok:
                    param_tokens.append(tok)
                elif subckt_name is None and tok.upper() in subckt_defs:
                    subckt_name = tok.upper()
                elif tok.upper() in ('OPAMP', 'IDEAL_OPAMP'):
                    # This is a built-in op-amp, not a subcircuit
                    subckt_name = None
                    break
                else:
                    pin_tokens.append(tok)

            if subckt_name is None or subckt_name not in subckt_defs:
                # Not a subcircuit instance — keep as-is
                final_lines.append(line)
                continue

            pins_def, body = subckt_defs[subckt_name]
            if len(pin_tokens) != len(pins_def):
                print(f"WARNING: {inst_name} has {len(pin_tokens)} pins "
                      f"but {subckt_name} expects {len(pins_def)}")
                final_lines.append(line)
                continue

            # Build pin mapping: subckt_pin → instance_net
            pin_map = dict(zip(pins_def, pin_tokens))

            # Expand each body line
            final_lines.append(f"* -- Begin {inst_name} ({subckt_name}) --")
            for body_line in body:
                if not body_line or body_line.startswith('*'):
                    continue
                btokens = body_line.split()
                new_tokens = []
                for i, bt in enumerate(btokens):
                    if i == 0:
                        # Component name: prefix with instance name
                        new_tokens.append(f"{bt}_{inst_name}")
                    elif bt in pin_map:
                        # External pin: map to instance net
                        new_tokens.append(pin_map[bt])
                    elif bt.lower() in MNASystem.GROUND_NAMES:
                        # Ground stays ground
                        new_tokens.append(bt)
                    elif bt.upper() in ('NMOS', 'PMOS', 'NPN', 'PNP',
                                        'OPAMP', 'IDEAL_OPAMP',
                                        'AC', 'DC'):
                        # Type/mode keyword stays
                        new_tokens.append(bt)
                    elif '=' in bt:
                        # Parameter stays
                        new_tokens.append(bt)
                    else:
                        # Check if it's a numeric value (possibly with SI suffix)
                        try:
                            parse_si(bt)
                            new_tokens.append(bt)  # It's a number, keep as-is
                        except (ValueError, IndexError):
                            # Internal node: prefix with instance name
                            new_tokens.append(f"{bt}_{inst_name}")
                final_lines.append(' '.join(new_tokens))
            final_lines.append(f"* -- End {inst_name} --")
        else:
            final_lines.append(line)

    return '\n'.join(final_lines)


def _expand_includes(text: str, base_dir: str = '.') -> str:
    """Pre-process .include and .lib directives by inlining referenced files.

    Supports:
      .include "filename.cir"
      .include filename.cir
      .lib "models.lib"
      .lib models.lib

    Recursively expands nested includes (up to 10 levels deep).
    The base directory for relative paths is derived from the parent file.

    See: [[Electronics Engineering/SPICE.md]]
    """
    import re as _re

    MAX_DEPTH = 10

    def _do_expand(content: str, directory: str, depth: int) -> str:
        if depth > MAX_DEPTH:
            print(f"WARNING: .include recursion depth exceeded ({MAX_DEPTH})")
            return content
        output = []
        for line in content.splitlines():
            stripped = line.strip().lower()
            if stripped.startswith('.include') or stripped.startswith('.lib'):
                # Extract filename (may be quoted or unquoted)
                match = _re.match(
                    r'\.(include|lib)\s+["\']?([^"\']+)["\']?',
                    line.strip(), _re.IGNORECASE
                )
                if match:
                    fname = match.group(2).strip()
                    # Try relative to base_dir, then absolute
                    fpath = os.path.join(directory, fname)
                    if not os.path.isfile(fpath):
                        fpath = fname  # try as-is
                    if os.path.isfile(fpath):
                        with open(fpath, 'r', encoding='utf-8', errors='replace') as f:
                            included = f.read()
                        # Recursively expand in the included file's directory
                        inc_dir = os.path.dirname(os.path.abspath(fpath))
                        included = _do_expand(included, inc_dir, depth + 1)
                        output.append(f'* --- included from {fname} ---')
                        output.append(included)
                        output.append(f'* --- end {fname} ---')
                    else:
                        print(f"WARNING: .include file not found: {fname}")
                        output.append(line)
                else:
                    output.append(line)
            else:
                output.append(line)
        return '\n'.join(output)

    return _do_expand(text, base_dir, 0)


def _expand_models(text: str) -> str:
    """Pre-process a netlist to expand .model references.

    Collects .model definitions, then for each M/Q component that references
    a model name (instead of inline params), injects the model's params.

    Example:
      .model 2N7002 NMOS gm=20m rds=100k Cgs=25p Cgd=8p
      M1 d g s b 2N7002
      →  M1 d g s b NMOS gm=20m rds=100k Cgs=25p Cgd=8p

    See: [[Electronics Engineering/SPICE.md]]
    """
    # Pass 1: collect .model definitions
    models: Dict[str, Tuple[str, str]] = {}  # name → (type, params_str)
    lines = text.splitlines()
    output_lines = []

    for line in lines:
        stripped = line.strip()
        lower = stripped.lower()

        if lower.startswith('.model'):
            tokens = stripped.split()
            if len(tokens) >= 3:
                model_name = tokens[1]
                model_type = tokens[2].upper()
                params_str = ' '.join(tokens[3:])
                models[model_name.upper()] = (model_type, params_str)
            continue  # remove .model line from output

        output_lines.append(line)

    if not models:
        return text  # no models, return unchanged

    # Pass 2: expand model references in M/Q lines
    final_lines = []
    for line in output_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith('*') or stripped.startswith('.'):
            final_lines.append(line)
            continue

        tokens = stripped.split()
        prefix = tokens[0][0].upper()

        if prefix == 'M' and len(tokens) >= 6:
            # M<name> d g s b TYPE_OR_MODEL [params...]
            type_or_model = tokens[5].upper()
            if type_or_model in models and type_or_model not in ('NMOS', 'PMOS'):
                model_type, model_params = models[type_or_model]
                # Replace model name with type + model params
                new_tokens = tokens[:5] + [model_type] + model_params.split() + tokens[6:]
                final_lines.append(' '.join(new_tokens))
                continue
        elif prefix == 'Q' and len(tokens) >= 5:
            # Q<name> c b e TYPE_OR_MODEL [params...]
            type_or_model = tokens[4].upper()
            if type_or_model in models and type_or_model not in ('NPN', 'PNP'):
                model_type, model_params = models[type_or_model]
                new_tokens = tokens[:4] + [model_type] + model_params.split() + tokens[5:]
                final_lines.append(' '.join(new_tokens))
                continue

        final_lines.append(line)

    return '\n'.join(final_lines)


def _pzmap_plot(H, filename: str = 'pzmap.png'):
    """Generate a pole-zero map plot on the s-plane.

    Poles are marked with 'x', zeros with 'o'. Only works when
    all poles/zeros evaluate to numerical complex values.

    See: [[Electronics Engineering/Control Theory.md]]
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  ERROR: matplotlib required for pole-zero map.")
        return

    num, den = fraction(H)
    s_sym = Symbol('s')

    # Extract poles and zeros numerically
    def _get_numerical_roots(expr):
        try:
            p = Poly(expr, s_sym)
            coeffs = [complex(c) for c in p.all_coeffs()]
            if len(coeffs) <= 1:
                return []
            return np.roots(coeffs)
        except Exception:
            return []

    poles = _get_numerical_roots(den)
    zeros = _get_numerical_roots(num)

    if len(poles) == 0 and len(zeros) == 0:
        print("  No numerical poles/zeros to plot (symbolic circuit).")
        return

    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#16213e')

    if len(poles) > 0:
        ax.scatter(np.real(poles), np.imag(poles), marker='x', s=120,
                   color='#e76f51', linewidths=2.5, zorder=5, label=f'Poles ({len(poles)})')
    if len(zeros) > 0:
        ax.scatter(np.real(zeros), np.imag(zeros), marker='o', s=100,
                   facecolors='none', edgecolors='#2a9d8f', linewidths=2.5,
                   zorder=5, label=f'Zeros ({len(zeros)})')

    ax.axhline(0, color='#444', linewidth=0.5)
    ax.axvline(0, color='#444', linewidth=0.5)
    ax.set_xlabel('Real (σ)', color='white', fontsize=12)
    ax.set_ylabel('Imaginary (jω)', color='white', fontsize=12)
    ax.set_title('Pole-Zero Map', color='white', fontsize=14)
    ax.tick_params(colors='white')
    for spine in ax.spines.values():
        spine.set_color('#444')
    ax.legend(facecolor='#16213e', edgecolor='#444', labelcolor='white')
    ax.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig(filename, dpi=200, facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n  Pole-zero map saved: {filename}")


def _compute_zin(result: 'SymbolicResult', source_name: str) -> Any:
    """Compute input impedance seen by a voltage source.

    Zin = V(source) / I(source) = Vs / (-I_branch)
    The negative sign is because MNA branch current convention:
    I_branch flows from n+ to n- through the source.

    See: [[Electronics Engineering/Circuit Analysis.md]]
    """
    v_source = result._sources.get(source_name, 1)
    i_branch = result.current(source_name)
    if i_branch is None or i_branch == 0:
        return sp.zoo  # infinite impedance
    # Zin = Vs / (-I) because I flows into the source
    return cancel(v_source / (-i_branch))


def _compute_zout(netlist_text: str, node: str, ref: str, source_name: str,
                  use_wolfram: bool = False) -> Any:
    """Compute output impedance by zeroing the input source and injecting a test current.

    Method: modify the netlist to:
    1. Replace the input voltage source with a short (0V)
    2. Add a test current source at the output node
    3. Solve for V(node)/I_test

    See: [[Electronics Engineering/Circuit Analysis.md]]
    """
    # Modify netlist: zero the source, add test current at output
    lines = netlist_text.splitlines()
    new_lines = []
    for line in lines:
        stripped = line.strip()
        tokens = stripped.split()
        if tokens and tokens[0] == source_name:
            # Replace with 0V source (short circuit)
            new_lines.append(f"{tokens[0]} {tokens[1]} {tokens[2]} AC 0")
        elif stripped.lower().startswith('.tf') or stripped.lower().startswith('.imp'):
            continue  # remove old analysis commands
        elif stripped.lower().startswith('.zin') or stripped.lower().startswith('.zout'):
            continue
        elif stripped.lower().startswith('.pzmap'):
            continue
        elif stripped.lower() == '.end':
            # Add test current source and impedance request before .end
            new_lines.append(f"Itest_zout {ref} {node} AC 1")
            new_lines.append(f".imp {node} {ref}")
            new_lines.append(line)
        else:
            new_lines.append(line)

    modified_text = '\n'.join(new_lines)
    # Solve the modified circuit silently
    import io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        result2, analyses2 = solve_circuit(modified_text, use_wolfram=use_wolfram)
    finally:
        sys.stdout = old_stdout

    return result2.impedance(node, ref)


def _generate_latex_report(result: 'SymbolicResult', analyses: List['AnalysisCommand'],
                           filename: str = 'report.tex'):
    """Generate a LaTeX report with all analysis results.

    Produces a standalone .tex file with properly formatted transfer functions,
    poles/zeros, and other analysis results.

    See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
    """
    lines = [
        r'\documentclass[11pt]{article}',
        r'\usepackage{amsmath,amssymb}',
        r'\usepackage{geometry}',
        r'\geometry{margin=1in}',
        r'\usepackage{booktabs}',
        r'\usepackage{graphicx}',
        r'\title{Symbolic Circuit Analysis Report}',
        r'\author{Generated by Symbolic Circuit Solver}',
        r'\date{\today}',
        r'\begin{document}',
        r'\maketitle',
        '',
    ]

    # Circuit info
    lines.append(r'\section{Circuit Summary}')
    lines.append(f'Components: {len(result.components)} \\\\')
    lines.append(f'Nodes: {", ".join(result.mna.nodes)} \\\\')
    if result.mna.branches:
        lines.append(f'Branch currents: {", ".join(result.mna.branches)} \\\\')
    lines.append('')

    tf_count = 0
    for ac in analyses:
        if ac.cmd_type == 'tf':
            tf_count += 1
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']
            H = result.transfer(out, ref, src)
            num, den = fraction(H)

            lines.append(f'\\section{{Transfer Function {tf_count}: '
                         f'$V({out},{ref})/{src}$}}')
            lines.append(r'\begin{equation}')
            lines.append(f'  H(s) = {result.to_latex(H)}')
            lines.append(r'\end{equation}')

            # DC gain
            dc = result.dc_gain(H)
            lines.append(f'DC gain: $H(0) = {latex(dc)}$\n')

            # Poles and zeros
            p = result.poles(H)
            z = result.zeros(H)

            if p is not None:
                lines.append(r'\subsection{Poles}')
                lines.append(r'\begin{align}')
                for i, pole in enumerate(p):
                    sep = r' \\' if i < len(p) - 1 else ''
                    lines.append(f'  s_{{{i+1}}} &= {latex(pole)} {sep}')
                lines.append(r'\end{align}')
            else:
                deg = result.denominator_degree(H)
                lines.append(f'Poles: degree-{deg} polynomial (not expressible in closed form).\n')

            if z is not None and len(z) > 0:
                lines.append(r'\subsection{Zeros}')
                lines.append(r'\begin{align}')
                for i, zero in enumerate(z):
                    sep = r' \\' if i < len(z) - 1 else ''
                    lines.append(f'  z_{{{i+1}}} &= {latex(zero)} {sep}')
                lines.append(r'\end{align}')
            lines.append('')

        elif ac.cmd_type == 'imp':
            n1 = ac.args['n1']
            n2 = ac.args['n2']
            Z = result.impedance(n1, n2)
            lines.append(f'\\section{{Impedance: $Z({n1},{n2})$}}')
            lines.append(r'\begin{equation}')
            lines.append(f'  Z(s) = {result.to_latex(Z)}')
            lines.append(r'\end{equation}')
            lines.append('')

    lines.append(r'\end{document}')

    with open(filename, 'w') as f:
        f.write('\n'.join(lines))
    print(f"LaTeX report saved: {filename}")


def _apply_param_substitution(result: 'SymbolicResult',
                               params: Dict[str, str]) -> Dict[str, Any]:
    """Apply .param numerical substitutions to all symbolic results.

    Replaces symbol values with numerical values in the solution dict.
    Returns a substitution dictionary for use with subs().

    See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
    """
    subs_dict = {}
    for name, val_str in params.items():
        val = parse_si(val_str)
        sym = Symbol(name, positive=True)
        subs_dict[sym] = val
    return subs_dict


def _parse_ltspice_raw(filename: str) -> Optional[Dict]:
    """Parse an LTSpice .raw file (binary or ASCII) and extract AC sweep data.

    Returns dict with:
      'frequencies': numpy array of frequencies (Hz)
      'variables': list of variable names
      'data': dict of variable_name → complex numpy array

    See: [[Electronics Engineering/SPICE.md]]
    """
    try:
        import numpy as np
    except ImportError:
        print("ERROR: numpy required for LTSpice comparison.")
        return None

    with open(filename, 'rb') as f:
        raw = f.read()

    # Detect binary vs ASCII
    is_binary = b'Binary:\n' in raw or b'Binary:\r\n' in raw

    # Parse header
    header = raw.split(b'Binary:\n')[0] if is_binary else raw.split(b'Values:\n')[0]
    header_str = header.decode('latin-1')

    n_vars = 0
    n_points = 0
    var_names = []
    in_variables = False

    for line in header_str.splitlines():
        if line.startswith('No. Variables:'):
            n_vars = int(line.split(':')[1].strip())
        elif line.startswith('No. Points:'):
            n_points = int(line.split(':')[1].strip())
        elif line.startswith('Variables:'):
            in_variables = True
            continue
        elif in_variables:
            if line.strip() and line.strip()[0].isdigit():
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    var_names.append(parts[1])
            else:
                in_variables = False

    if not var_names or n_points == 0:
        print("ERROR: Could not parse .raw file header.")
        return None

    if is_binary:
        # Binary format: each point has n_vars complex doubles (16 bytes each)
        # Frequency is first variable (stored as complex)
        data_start = raw.index(b'Binary:\n') + 8
        if b'Binary:\r\n' in raw:
            data_start = raw.index(b'Binary:\r\n') + 9
        data_bytes = raw[data_start:]

        # Each data point: n_vars * 16 bytes (complex double = 2 * 8 bytes)
        point_size = n_vars * 16
        data = {}
        for v in var_names:
            data[v] = np.zeros(n_points, dtype=complex)

        for p in range(n_points):
            for v_idx in range(n_vars):
                offset = p * point_size + v_idx * 16
                real = np.frombuffer(data_bytes[offset:offset+8], dtype=np.float64)[0]
                imag = np.frombuffer(data_bytes[offset+8:offset+16], dtype=np.float64)[0]
                data[var_names[v_idx]][p] = complex(real, imag)
    else:
        # ASCII format
        data_start = header_str + 'Values:\n'
        values_text = raw.decode('latin-1').split('Values:\n')[1]
        data = {}
        for v in var_names:
            data[v] = np.zeros(n_points, dtype=complex)

        lines = values_text.strip().splitlines()
        point_idx = -1
        var_idx = 0
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if '\t' in line:
                parts = line.split('\t')
                if parts[0].strip().isdigit():
                    point_idx = int(parts[0].strip())
                    val_str = parts[1].strip()
                    var_idx = 0
                else:
                    val_str = parts[-1].strip()
            else:
                val_str = line.strip()

            # Parse complex value
            val_str = val_str.replace('(', '').replace(')', '')
            if ',' in val_str:
                r, i = val_str.split(',')
                val = complex(float(r), float(i))
            else:
                val = complex(float(val_str), 0)

            if 0 <= point_idx < n_points and var_idx < n_vars:
                data[var_names[var_idx]][point_idx] = val
            var_idx += 1

    # Extract frequency from first variable
    freq_data = data.get(var_names[0], np.array([]))
    frequencies = np.abs(freq_data)  # frequency is stored as complex

    return {'frequencies': frequencies, 'variables': var_names, 'data': data}


def _ltspice_compare(H, raw_filename: str, out_var: str = None,
                     plot_filename: str = 'comparison.png'):
    """Compare our symbolic transfer function against LTSpice .raw data.

    Evaluates H(s=j2πf) at LTSpice's frequency points and overlays both
    on a Bode plot. Reports max error in dB and degrees.

    See: [[Electronics Engineering/SPICE.md]]
    """
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("  ERROR: matplotlib/numpy required for LTSpice comparison.")
        return

    raw = _parse_ltspice_raw(raw_filename)
    if raw is None:
        return

    freqs = raw['frequencies']
    # Find the output variable in the .raw data
    if out_var is None:
        # Guess: first voltage variable after frequency
        for v in raw['variables'][1:]:
            if v.lower().startswith('v('):
                out_var = v
                break
    if out_var is None or out_var not in raw['data']:
        print(f"  ERROR: Cannot find output variable '{out_var}' in .raw file.")
        print(f"  Available: {raw['variables']}")
        return

    ltspice_data = raw['data'][out_var]

    # Evaluate our H(s) at these frequencies
    s_sym = Symbol('s')
    H_func = sp.lambdify(s_sym, H, modules='numpy')
    omega = 2 * np.pi * freqs
    our_data = H_func(1j * omega)

    # Compute magnitude and phase
    lt_mag = 20 * np.log10(np.abs(ltspice_data) + 1e-30)
    lt_phase = np.angle(ltspice_data, deg=True)
    our_mag = 20 * np.log10(np.abs(our_data) + 1e-30)
    our_phase = np.angle(our_data, deg=True)

    # Error metrics
    mag_error = np.max(np.abs(our_mag - lt_mag))
    phase_error = np.max(np.abs(our_phase - lt_phase))

    print(f"\n  LTSpice comparison: {raw_filename}")
    print(f"  Output variable: {out_var}")
    print(f"  Frequency range: {freqs[0]:.1f} Hz — {freqs[-1]:.3g} Hz")
    print(f"  Points: {len(freqs)}")
    print(f"  Max magnitude error: {mag_error:.4f} dB")
    print(f"  Max phase error: {phase_error:.4f}°")

    # Plot comparison
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.patch.set_facecolor('#1a1a2e')
    for ax in (ax1, ax2):
        ax.set_facecolor('#16213e')
        ax.tick_params(colors='white')
        for spine in ax.spines.values():
            spine.set_color('#444')

    ax1.semilogx(freqs, lt_mag, color='#e76f51', linewidth=2, label='LTSpice')
    ax1.semilogx(freqs, our_mag, '--', color='#2a9d8f', linewidth=2, label='Symbolic')
    ax1.set_ylabel('Magnitude (dB)', color='white')
    ax1.set_title('Transfer Function Comparison', color='white', fontsize=14)
    ax1.legend(facecolor='#16213e', edgecolor='#444', labelcolor='white')
    ax1.grid(True, alpha=0.15)

    ax2.semilogx(freqs, lt_phase, color='#e76f51', linewidth=2, label='LTSpice')
    ax2.semilogx(freqs, our_phase, '--', color='#2a9d8f', linewidth=2, label='Symbolic')
    ax2.set_xlabel('Frequency (Hz)', color='white')
    ax2.set_ylabel('Phase (degrees)', color='white')
    ax2.legend(facecolor='#16213e', edgecolor='#444', labelcolor='white')
    ax2.grid(True, alpha=0.15)

    plt.tight_layout()
    plt.savefig(plot_filename, dpi=200, facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Comparison plot saved: {plot_filename}")


def _draw_circuit_svg(components: List[Component], mna: 'MNASystem',
                      filename: str = 'circuit.svg'):
    """Generate an SVG schematic drawing with Manhattan (orthogonal) layout.

    Layout algorithm:
      1. Build adjacency graph from netlist
      2. Identify input source → assign leftmost column
      3. BFS from input to assign columns (signal flow left→right)
      4. Within each column, assign rows (power top, signal mid, ground bot)
      5. Place components horizontally or vertically between grid nodes
      6. Draw proper oriented symbols with orthogonal wires

    See: [[Electronics Engineering/Circuit Schematics.md]]
    """
    from collections import deque

    # ── Color palette ───────────────────────────────────────────────────
    COL_BG   = '#1a1a2e'
    COL_WIRE = '#2a9d8f'
    COL_COMP = '#2a9d8f'
    COL_ACT  = '#a855f7'   # active devices (MOSFET, BJT, op-amp)
    COL_SRC  = '#e76f51'   # sources
    COL_LBL  = '#e9c46a'   # labels
    COL_NODE = '#ffffff'
    COL_GND  = '#666666'
    COL_VDD  = '#e76f51'

    GND_NAMES = {n.lower() for n in MNASystem.GROUND_NAMES}
    VDD_NAMES = {'vdd', 'vcc', 'vss', 'v+', 'v-'}

    # ── Grid parameters ─────────────────────────────────────────────────
    GRID_X = 160   # horizontal spacing between columns
    GRID_Y = 120   # vertical spacing between rows
    MARGIN = 60

    # ── Build adjacency: node → list of (other_node, component) ────────
    adj: Dict[str, List] = {}
    all_edges = []

    def _add_edge(n1, n2, comp):
        adj.setdefault(n1, []).append((n2, comp))
        adj.setdefault(n2, []).append((n1, comp))
        all_edges.append((n1, n2, comp))

    for comp in components:
        if isinstance(comp, (Resistor, Capacitor, Inductor, VSource, ISource, Diode)):
            _add_edge(comp.nplus, comp.nminus, comp)
        elif isinstance(comp, MOSFET):
            _add_edge(comp.drain, comp.source, comp)
        elif isinstance(comp, BJT):
            _add_edge(comp.collector, comp.emitter, comp)
        elif isinstance(comp, OpAmp):
            if len(comp.nodes) >= 3:
                _add_edge(comp.nodes[0], comp.nodes[2], comp)  # inp→out
        elif isinstance(comp, (VCVS, VCCS)):
            _add_edge(comp.nodes[0], comp.nodes[1], comp)
        elif isinstance(comp, (CCCS, CCVS)):
            _add_edge(comp.nodes[0], comp.nodes[1], comp)
        elif isinstance(comp, CoupledInductors):
            pass  # handled via inductors

    all_nodes = set(adj.keys())
    gnd_set = {n for n in all_nodes if n.lower() in GND_NAMES}
    vdd_set = {n for n in all_nodes if n.lower() in VDD_NAMES}
    sig_nodes = all_nodes - gnd_set - vdd_set

    # ── Find input source (voltage source with AC > 0) ──────────────────
    input_node = None
    input_source = None
    for comp in components:
        if isinstance(comp, VSource) and comp.ac_value != 0:
            input_source = comp
            # The non-ground terminal is the input node
            if comp.nplus.lower() not in GND_NAMES:
                input_node = comp.nplus
            else:
                input_node = comp.nminus
            break

    # ── BFS to assign columns (distance from input) ─────────────────────
    col_assign: Dict[str, int] = {}
    if input_node:
        queue = deque([(input_node, 0)])
        visited = set()
        while queue:
            node, col = queue.popleft()
            if node in visited:
                continue
            visited.add(node)
            if node.lower() not in GND_NAMES and node.lower() not in VDD_NAMES:
                col_assign[node] = col
            for nbr, comp in adj.get(node, []):
                if nbr not in visited:
                    queue.append((nbr, col + 1))
    else:
        # No input source found — just enumerate
        for i, node in enumerate(sorted(sig_nodes)):
            col_assign[node] = i

    # ── Assign rows within columns ──────────────────────────────────────
    # Group nodes by column, then sort within each column
    cols: Dict[int, List[str]] = {}
    for node, col in col_assign.items():
        cols.setdefault(col, []).append(node)

    # Compute positions on grid
    n_cols = max(col_assign.values(), default=0) + 1
    pos: Dict[str, tuple] = {}

    for col_idx, node_list in cols.items():
        node_list.sort()  # deterministic ordering
        n_in_col = len(node_list)
        for row_idx, node in enumerate(node_list):
            x = MARGIN + col_idx * GRID_X
            # Center vertically, with each node offset in its column
            y_center = MARGIN + GRID_Y * 1.0
            y = y_center + (row_idx - (n_in_col - 1) / 2) * GRID_Y
            pos[node] = (int(x), int(y))

    # ── Ground nodes: use LOCAL ground symbols ──────────────────────────
    # Instead of positioning gnd as a single distant node, each component
    # that connects to ground gets its own local ⏚ symbol.
    # We still track gnd position for any edge cases, but set a sentinel.
    GND_DROP = int(GRID_Y * 0.9)   # how far below a signal node to draw gnd
    for gnd_n in gnd_set:
        # Set a dummy position (won't be used for drawing most components)
        connected_cols = []
        for nbr, comp in adj.get(gnd_n, []):
            if nbr in pos:
                connected_cols.append(pos[nbr][0])
        avg_x = int(sum(connected_cols) / len(connected_cols)) if connected_cols \
                else MARGIN + (n_cols - 1) * GRID_X // 2
        pos[gnd_n] = (avg_x, MARGIN + int(GRID_Y * 3.2))

    # ── Position VDD nodes: above their connected signal nodes ──────────
    for vdd_n in vdd_set:
        connected_cols = []
        for nbr, comp in adj.get(vdd_n, []):
            if nbr in pos:
                connected_cols.append(pos[nbr][0])
        if connected_cols:
            avg_x = int(sum(connected_cols) / len(connected_cols))
        else:
            avg_x = MARGIN + (n_cols - 1) * GRID_X // 2
        pos[vdd_n] = (avg_x, MARGIN // 2)

    # ── Detect feedback components (go backward in column order) ─────────
    # These get routed above the main signal path to avoid overlapping
    # active devices (op-amps, MOSFETs, etc.)
    feedback_comps = set()
    for n1, n2, comp in all_edges:
        if isinstance(comp, (Resistor, Capacitor, Inductor)):
            c1 = col_assign.get(n1, -1)
            c2 = col_assign.get(n2, -1)
            if c1 >= 0 and c2 >= 0 and c1 > c2:
                feedback_comps.add(id(comp))
            elif c1 == c2 and c1 >= 0:
                feedback_comps.add(id(comp))

    # ── Compute canvas size ─────────────────────────────────────────────
    if not pos:
        print("  No nodes to draw.")
        return
    # Only use signal node positions for sizing (ground handled locally)
    sig_positions = [(px, py) for n, (px, py) in pos.items()
                     if n.lower() not in GND_NAMES]
    if not sig_positions:
        sig_positions = list(pos.values())
    all_x = [p[0] for p in sig_positions]
    all_y = [p[1] for p in sig_positions]
    # Feedback overhead: only reserve space if feedback components exist
    fb_headroom = int(GRID_Y * 0.85) if feedback_comps else 20
    top_y = min(all_y) - fb_headroom
    bot_y = max(all_y) + GND_DROP + 15        # local ground symbols
    # Also account for VDD nodes above
    for vn in vdd_set:
        if vn in pos:
            top_y = min(top_y, pos[vn][1] - 20)
    # Shift everything down if content goes above top margin
    y_shift = 0
    if top_y < MARGIN // 2:
        y_shift = MARGIN - top_y
        pos = {n: (px, py + y_shift) for n, (px, py) in pos.items()}
        all_y = [py + y_shift for py in all_y]
        bot_y += y_shift
    W = max(all_x) + MARGIN + 40
    H_svg = bot_y + MARGIN
    W = max(W, 400)
    H_svg = max(H_svg, 300)

    # ── SVG header ──────────────────────────────────────────────────────
    svg_parts = []
    svg_parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {W} {H_svg}" width="{W}" height="{H_svg}" '
        f'style="background:{COL_BG};font-family:\'Courier New\',monospace;">'
    )

    # ── SVG symbol drawing functions ────────────────────────────────────
    def wire(x1, y1, x2, y2):
        """Straight wire segment."""
        return (f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                f'stroke="{COL_WIRE}" stroke-width="2" stroke-linecap="round"/>')

    def label(x, y, text, color=COL_LBL, size=11, anchor='middle', dy=0):
        """Text label."""
        return (f'<text x="{x}" y="{y + dy}" fill="{color}" font-size="{size}" '
                f'text-anchor="{anchor}" dominant-baseline="middle">{text}</text>')

    def manhattan_wire(x1, y1, x2, y2):
        """L-shaped orthogonal wire from (x1,y1) to (x2,y2)."""
        if x1 == x2 or y1 == y2:
            return wire(x1, y1, x2, y2)
        # Go horizontal first, then vertical
        return wire(x1, y1, x2, y1) + '\n' + wire(x2, y1, x2, y2)

    def draw_resistor_h(x1, y, x2, name):
        """Horizontal resistor with zigzag between x1,y and x2,y."""
        if x1 > x2:
            x1, x2 = x2, x1
        length = x2 - x1
        body_start = x1 + length * 0.25
        body_end = x1 + length * 0.75
        n_zags = 6
        amp = 8
        pts = [f'{body_start:.0f},{y}']
        for i in range(n_zags):
            zx = body_start + (body_end - body_start) * (i + 0.5) / n_zags
            zy = y + amp * (1 if i % 2 == 0 else -1)
            pts.append(f'{zx:.0f},{zy:.0f}')
        pts.append(f'{body_end:.0f},{y}')
        path_d = ' L'.join(pts)
        return (wire(x1, y, int(body_start), y) + '\n'
                + f'<path d="M{path_d}" fill="none" stroke="{COL_COMP}" stroke-width="2" '
                  f'stroke-linejoin="round"/>\n'
                + wire(int(body_end), y, x2, y) + '\n'
                + label((x1 + x2) // 2, y - 16, name))

    def draw_resistor_v(x, y1, y2, name):
        """Vertical resistor with zigzag between x,y1 and x,y2."""
        if y1 > y2:
            y1, y2 = y2, y1
        length = y2 - y1
        body_start = y1 + length * 0.25
        body_end = y1 + length * 0.75
        n_zags = 6
        amp = 8
        pts = [f'{x},{body_start:.0f}']
        for i in range(n_zags):
            zy = body_start + (body_end - body_start) * (i + 0.5) / n_zags
            zx = x + amp * (1 if i % 2 == 0 else -1)
            pts.append(f'{zx:.0f},{zy:.0f}')
        pts.append(f'{x},{body_end:.0f}')
        path_d = ' L'.join(pts)
        return (wire(x, y1, x, int(body_start)) + '\n'
                + f'<path d="M{path_d}" fill="none" stroke="{COL_COMP}" stroke-width="2" '
                  f'stroke-linejoin="round"/>\n'
                + wire(x, int(body_end), x, y2) + '\n'
                + label(x + 18, (y1 + y2) // 2, name, anchor='start'))

    def draw_cap_h(x1, y, x2, name):
        """Horizontal capacitor (two vertical plates) between x1,y and x2,y."""
        mx = (x1 + x2) // 2
        gap = 5
        plate = 14
        return (wire(x1, y, mx - gap, y) + '\n'
                + f'<line x1="{mx-gap}" y1="{y-plate}" x2="{mx-gap}" y2="{y+plate}" '
                  f'stroke="{COL_COMP}" stroke-width="2.5"/>\n'
                + f'<line x1="{mx+gap}" y1="{y-plate}" x2="{mx+gap}" y2="{y+plate}" '
                  f'stroke="{COL_COMP}" stroke-width="2.5"/>\n'
                + wire(mx + gap, y, x2, y) + '\n'
                + label(mx, y - 20, name))

    def draw_cap_v(x, y1, y2, name):
        """Vertical capacitor (two horizontal plates) between x,y1 and x,y2."""
        my = (y1 + y2) // 2
        gap = 5
        plate = 14
        return (wire(x, y1, x, my - gap) + '\n'
                + f'<line x1="{x-plate}" y1="{my-gap}" x2="{x+plate}" y2="{my-gap}" '
                  f'stroke="{COL_COMP}" stroke-width="2.5"/>\n'
                + f'<line x1="{x-plate}" y1="{my+gap}" x2="{x+plate}" y2="{my+gap}" '
                  f'stroke="{COL_COMP}" stroke-width="2.5"/>\n'
                + wire(x, my + gap, x, y2) + '\n'
                + label(x + 20, my, name, anchor='start'))

    def draw_vsource_v(x, y1, y2, name):
        """Vertical voltage source (circle with +/-), + at top (y1 < y2)."""
        if y1 > y2:
            y1, y2 = y2, y1
        my = (y1 + y2) // 2
        r = 18
        return (wire(x, y1, x, my - r) + '\n'
                + f'<circle cx="{x}" cy="{my}" r="{r}" '
                  f'fill="none" stroke="{COL_SRC}" stroke-width="2"/>\n'
                + wire(x, my + r, x, y2) + '\n'
                + f'<text x="{x}" y="{my - 5}" fill="{COL_SRC}" font-size="16" '
                  f'text-anchor="middle" dominant-baseline="middle">+</text>\n'
                + f'<text x="{x}" y="{my + 8}" fill="{COL_SRC}" font-size="16" '
                  f'text-anchor="middle" dominant-baseline="middle">&#x2212;</text>\n'
                + label(x - 24, my, name, anchor='end'))

    def draw_isource_v(x, y1, y2, name):
        """Vertical current source (circle with arrow)."""
        if y1 > y2:
            y1, y2 = y2, y1
        my = (y1 + y2) // 2
        r = 18
        return (wire(x, y1, x, my - r) + '\n'
                + f'<circle cx="{x}" cy="{my}" r="{r}" '
                  f'fill="none" stroke="{COL_SRC}" stroke-width="2"/>\n'
                + wire(x, my + r, x, y2) + '\n'
                + f'<line x1="{x}" y1="{my+8}" x2="{x}" y2="{my-8}" '
                  f'stroke="{COL_SRC}" stroke-width="2"/>\n'
                + f'<polygon points="{x},{my-10} {x-4},{my-3} {x+4},{my-3}" '
                  f'fill="{COL_SRC}"/>\n'
                + label(x - 24, my, name, anchor='end'))

    def draw_mosfet(x, y, name, mos_type, gate_pos):
        """MOSFET symbol at position (x,y) with drain at top, source at bottom.
        gate_pos: (gx, gy) where the gate wire comes from."""
        # Body: vertical channel
        d_y = y - 30   # drain terminal
        s_y = y + 30   # source terminal
        g_x = x - 28   # gate line x
        bw = 14         # body half-width

        parts = []
        # Channel line (vertical)
        parts.append(f'<line x1="{x}" y1="{y-18}" x2="{x}" y2="{y+18}" '
                     f'stroke="{COL_ACT}" stroke-width="2.5"/>')
        # Gate bar (vertical, parallel to channel)
        parts.append(f'<line x1="{g_x+10}" y1="{y-14}" x2="{g_x+10}" y2="{y+14}" '
                     f'stroke="{COL_ACT}" stroke-width="2"/>')
        # Gate lead (horizontal from gate bar to left)
        parts.append(wire(g_x, y, g_x + 10, y))
        # Drain lead (from channel top to drain terminal)
        parts.append(f'<line x1="{x}" y1="{y-18}" x2="{x}" y2="{d_y}" '
                     f'stroke="{COL_WIRE}" stroke-width="2"/>')
        # Source lead (from channel bottom to source terminal)
        parts.append(f'<line x1="{x}" y1="{y+18}" x2="{x}" y2="{s_y}" '
                     f'stroke="{COL_WIRE}" stroke-width="2"/>')
        # Arrow on source (NMOS: pointing in; PMOS: pointing out)
        if mos_type == 'NMOS':
            parts.append(f'<polygon points="{x},{y+12} {x-5},{y+18} {x+5},{y+18}" '
                         f'fill="{COL_ACT}"/>')
        else:
            parts.append(f'<polygon points="{x},{y-12} {x-5},{y-18} {x+5},{y-18}" '
                         f'fill="{COL_ACT}"/>')
            # Circle on gate for PMOS
            parts.append(f'<circle cx="{g_x+13}" cy="{y}" r="3" '
                         f'fill="none" stroke="{COL_ACT}" stroke-width="1.5"/>')

        # Label
        parts.append(label(x + 16, y, name, COL_LBL, 11, 'start'))
        parts.append(label(x + 16, y + 14, mos_type, COL_ACT, 9, 'start'))

        return '\n'.join(parts), (x, d_y), (g_x, y), (x, s_y)

    def draw_bjt(x, y, name, bjt_type, base_pos):
        """BJT symbol at (x,y). Collector top, emitter bottom, base left."""
        c_y = y - 30
        e_y = y + 30
        b_x = x - 28

        parts = []
        # Base line (vertical)
        parts.append(f'<line x1="{x-6}" y1="{y-14}" x2="{x-6}" y2="{y+14}" '
                     f'stroke="{COL_ACT}" stroke-width="2.5"/>')
        # Base lead
        parts.append(wire(b_x, y, x - 6, y))
        # Collector (angled line from base to top)
        parts.append(f'<line x1="{x-6}" y1="{y-8}" x2="{x+8}" y2="{y-20}" '
                     f'stroke="{COL_ACT}" stroke-width="2"/>')
        parts.append(wire(x + 8, y - 20, x + 8, c_y))
        # Emitter (angled line from base to bottom)
        parts.append(f'<line x1="{x-6}" y1="{y+8}" x2="{x+8}" y2="{y+20}" '
                     f'stroke="{COL_ACT}" stroke-width="2"/>')
        parts.append(wire(x + 8, y + 20, x + 8, e_y))
        # Arrow on emitter
        if bjt_type == 'NPN':
            parts.append(f'<polygon points="{x+8},{y+18} {x+1},{y+14} {x+4},{y+22}" '
                         f'fill="{COL_ACT}"/>')
        else:
            parts.append(f'<polygon points="{x-4},{y+10} {x+2},{y+6} {x-1},{y+14}" '
                         f'fill="{COL_ACT}"/>')

        parts.append(label(x + 22, y, name, COL_LBL, 11, 'start'))
        parts.append(label(x + 22, y + 14, bjt_type, COL_ACT, 9, 'start'))

        return '\n'.join(parts), (x + 8, c_y), (b_x, y), (x + 8, e_y)

    def draw_opamp(x, y, name):
        """Op-amp triangle at (x,y). inp/inn on left, out on right."""
        w, h = 50, 60
        # Triangle pointing right
        parts = []
        pts = f'{x},{y-h//2} {x},{y+h//2} {x+w},{y}'
        parts.append(f'<polygon points="{pts}" fill="none" '
                     f'stroke="{COL_ACT}" stroke-width="2"/>')
        # + and - labels
        parts.append(f'<text x="{x+8}" y="{y-h//4+1}" fill="{COL_ACT}" '
                     f'font-size="14" dominant-baseline="middle">+</text>')
        parts.append(f'<text x="{x+8}" y="{y+h//4+1}" fill="{COL_ACT}" '
                     f'font-size="14" dominant-baseline="middle">&#x2212;</text>')
        parts.append(label(x + w // 2, y + h // 2 + 14, name, COL_LBL, 11))

        inp_pt = (x, y - h // 4)       # non-inverting input
        inn_pt = (x, y + h // 4)       # inverting input
        out_pt = (x + w, y)            # output
        return '\n'.join(parts), inp_pt, inn_pt, out_pt

    def draw_diode_v(x, y1, y2, name):
        """Vertical diode (triangle + bar), anode at y1, cathode at y2."""
        my = (y1 + y2) // 2
        sz = 10
        parts = []
        parts.append(wire(x, y1, x, my - sz))
        # Triangle (anode side)
        parts.append(f'<polygon points="{x},{my-sz} {x-sz},{my+sz} {x+sz},{my+sz}" '
                     f'fill="none" stroke="{COL_COMP}" stroke-width="2"/>')
        # Bar (cathode side)
        parts.append(f'<line x1="{x-sz}" y1="{my+sz}" x2="{x+sz}" y2="{my+sz}" '
                     f'stroke="{COL_COMP}" stroke-width="2.5"/>')
        parts.append(wire(x, my + sz, x, y2))
        parts.append(label(x + 16, my, name, COL_LBL, 11, 'start'))
        return '\n'.join(parts)

    def draw_gnd(x, y):
        """Ground symbol (three horizontal bars)."""
        return (f'<line x1="{x-12}" y1="{y}" x2="{x+12}" y2="{y}" '
                f'stroke="{COL_GND}" stroke-width="2"/>\n'
                f'<line x1="{x-8}" y1="{y+5}" x2="{x+8}" y2="{y+5}" '
                f'stroke="{COL_GND}" stroke-width="2"/>\n'
                f'<line x1="{x-4}" y1="{y+10}" x2="{x+4}" y2="{y+10}" '
                f'stroke="{COL_GND}" stroke-width="2"/>')

    def draw_vdd(x, y):
        """VDD power rail symbol (bar with label)."""
        return (f'<line x1="{x-14}" y1="{y}" x2="{x+14}" y2="{y}" '
                f'stroke="{COL_VDD}" stroke-width="2.5"/>\n'
                + label(x, y - 10, 'VDD', COL_VDD, 10))

    # ── Helper: is a node a ground node? ──────────────────────────────────
    def _is_gnd(node_name):
        return node_name.lower() in GND_NAMES

    def _is_vdd(node_name):
        return node_name.lower() in VDD_NAMES

    # ── Draw each component ─────────────────────────────────────────────
    drawn_nodes = set()    # track which nodes have been explicitly positioned
    drawn_comps = set()    # track which components have been drawn (by id)
    local_gnd_positions = []  # (x, y) of local ground symbols to draw

    for n1, n2, comp in all_edges:
        if id(comp) in drawn_comps:
            continue  # already drawn (e.g., from another edge of same comp)
        if n1 not in pos or n2 not in pos:
            continue
        x1, y1 = pos[n1]
        x2, y2 = pos[n2]

        # Check if either terminal is ground → use LOCAL ground symbol
        n1_is_gnd = _is_gnd(n1)
        n2_is_gnd = _is_gnd(n2)

        # Check if this is a feedback component → route above signal path
        is_feedback = id(comp) in feedback_comps

        # For ground-connected TWO-TERMINAL components: draw from signal node
        # down to a local ground symbol. Multi-terminal devices (OpAmp, MOSFET,
        # BJT) handle ground stubs in their own drawing logic below.
        is_two_terminal = isinstance(comp, (Resistor, Capacitor, Inductor,
                                            VSource, ISource, Diode))
        if (n1_is_gnd or n2_is_gnd) and is_two_terminal:
            # Determine signal node and ground direction
            if n1_is_gnd:
                sig_x, sig_y = x2, y2
                sig_node = n2
            else:
                sig_x, sig_y = x1, y1
                sig_node = n1

            local_gnd_y = sig_y + GND_DROP

            if isinstance(comp, VSource):
                svg_parts.append(draw_vsource_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            elif isinstance(comp, ISource):
                svg_parts.append(draw_isource_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            elif isinstance(comp, Resistor):
                svg_parts.append(draw_resistor_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            elif isinstance(comp, Capacitor):
                svg_parts.append(draw_cap_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            elif isinstance(comp, Inductor):
                svg_parts.append(draw_resistor_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            elif isinstance(comp, Diode):
                svg_parts.append(draw_diode_v(sig_x, sig_y, local_gnd_y, comp.name))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            else:
                # Generic two-terminal ground-connected component
                svg_parts.append(wire(sig_x, sig_y, sig_x, local_gnd_y))
                local_gnd_positions.append((sig_x, local_gnd_y))
                drawn_comps.add(id(comp))
            continue

        is_horizontal = abs(y1 - y2) < abs(x1 - x2)

        if isinstance(comp, Resistor):
            if is_feedback and is_horizontal:
                fb_y = min(y1, y2) - int(GRID_Y * 0.7)
                svg_parts.append(wire(x1, y1, x1, fb_y))
                svg_parts.append(draw_resistor_h(x1, fb_y, x2, comp.name))
                svg_parts.append(wire(x2, fb_y, x2, y2))
            elif is_horizontal:
                mid_y = min(y1, y2)
                svg_parts.append(wire(x1, y1, x1, mid_y))
                svg_parts.append(draw_resistor_h(x1, mid_y, x2, comp.name))
                svg_parts.append(wire(x2, mid_y, x2, y2))
            else:
                svg_parts.append(draw_resistor_v(x1, y1, y2, comp.name))
                if x1 != x2:
                    svg_parts.append(wire(x1, y1, x2, y1))

        elif isinstance(comp, Capacitor):
            if is_feedback and is_horizontal:
                fb_y = min(y1, y2) - int(GRID_Y * 0.7)
                svg_parts.append(wire(x1, y1, x1, fb_y))
                svg_parts.append(draw_cap_h(x1, fb_y, x2, comp.name))
                svg_parts.append(wire(x2, fb_y, x2, y2))
            elif is_horizontal:
                mid_y = min(y1, y2)
                svg_parts.append(wire(x1, y1, x1, mid_y))
                svg_parts.append(draw_cap_h(x1, mid_y, x2, comp.name))
                svg_parts.append(wire(x2, mid_y, x2, y2))
            else:
                svg_parts.append(draw_cap_v(x1, y1, y2, comp.name))
                if x1 != x2:
                    svg_parts.append(wire(x1, y1, x2, y1))

        elif isinstance(comp, Inductor):
            if is_horizontal:
                mid_y = min(y1, y2)
                svg_parts.append(wire(x1, y1, x1, mid_y))
                mx = (x1 + x2) // 2
                body_s = x1 + abs(x2 - x1) // 4
                body_e = x2 - abs(x2 - x1) // 4
                svg_parts.append(wire(x1, mid_y, body_s, mid_y))
                n_bumps = 4
                seg = (body_e - body_s) / n_bumps
                d = f'M{body_s},{mid_y}'
                for i in range(n_bumps):
                    d += f' A{seg/2},{seg/2} 0 0 1 {body_s + seg*(i+1):.0f},{mid_y}'
                svg_parts.append(
                    f'<path d="{d}" fill="none" stroke="{COL_COMP}" stroke-width="2"/>')
                svg_parts.append(wire(body_e, mid_y, x2, mid_y))
                svg_parts.append(wire(x2, mid_y, x2, y2))
                svg_parts.append(label(mx, mid_y - 18, comp.name))
            else:
                svg_parts.append(draw_resistor_v(x1, y1, y2, comp.name))

        elif isinstance(comp, VSource):
            svg_parts.append(draw_vsource_v(x1, y1, y2, comp.name))
            if x1 != x2:
                svg_parts.append(wire(x1, y2, x2, y2))

        elif isinstance(comp, ISource):
            svg_parts.append(draw_isource_v(x1, y1, y2, comp.name))
            if x1 != x2:
                svg_parts.append(wire(x1, y2, x2, y2))

        elif isinstance(comp, Diode):
            svg_parts.append(draw_diode_v(x1, y1, y2, comp.name))

        elif isinstance(comp, MOSFET):
            # MOSFET: n1=drain, n2=source. Place at drain's x, centered
            # vertically. Handle gnd source / vdd drain with local symbols.
            drain_node, source_node = n1, n2
            gate_node = comp.gate

            # Determine MOSFET body x position
            drain_is_vdd = _is_vdd(drain_node)
            source_is_gnd = _is_gnd(source_node)
            if source_is_gnd:
                # Place MOSFET at drain x, with source going down to local gnd
                mos_x = x1   # drain x
                mos_y = y1 + 50
                svg_str, drain_pt, gate_pt, src_pt = draw_mosfet(
                    mos_x, mos_y, comp.name, comp.mos_type, (mos_x - 40, mos_y))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(drain_pt[0], drain_pt[1], x1, y1))
                local_gnd_positions.append((src_pt[0], src_pt[1] + 10))
                svg_parts.append(wire(src_pt[0], src_pt[1], src_pt[0], src_pt[1] + 10))
            elif drain_is_vdd:
                # Place MOSFET at source x, with drain going up to vdd
                mos_x = x2
                mos_y = y2 - 50
                svg_str, drain_pt, gate_pt, src_pt = draw_mosfet(
                    mos_x, mos_y, comp.name, comp.mos_type, (mos_x - 40, mos_y))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(src_pt[0], src_pt[1], x2, y2))
                svg_parts.append(manhattan_wire(drain_pt[0], drain_pt[1], x1, y1))
            else:
                mx = (x1 + x2) // 2
                my = (y1 + y2) // 2
                svg_str, drain_pt, gate_pt, src_pt = draw_mosfet(
                    mx, my, comp.name, comp.mos_type, (mx - 40, my))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(drain_pt[0], drain_pt[1], x1, y1))
                svg_parts.append(manhattan_wire(src_pt[0], src_pt[1], x2, y2))

            # Gate wire
            gx, gy = pos.get(gate_node, (gate_pt[0] - 30, gate_pt[1]))
            svg_parts.append(manhattan_wire(gate_pt[0], gate_pt[1], gx, gy))
            if _is_gnd(gate_node):
                local_gnd_positions.append((gate_pt[0] - 10, gate_pt[1] + 20))
                svg_parts.append(wire(gate_pt[0], gate_pt[1],
                                      gate_pt[0] - 10, gate_pt[1]))
                svg_parts.append(wire(gate_pt[0] - 10, gate_pt[1],
                                      gate_pt[0] - 10, gate_pt[1] + 20))
            drawn_nodes.add(gate_node)

        elif isinstance(comp, BJT):
            # BJT: n1=collector, n2=emitter. Handle gnd emitter / vdd collector.
            collector_node, emitter_node = n1, n2
            base_node = comp.base
            emitter_is_gnd = _is_gnd(emitter_node)
            collector_is_vdd = _is_vdd(collector_node)

            if emitter_is_gnd:
                bjt_x = x1   # collector x
                bjt_y = y1 + 50
                svg_str, col_pt, base_pt, emit_pt = draw_bjt(
                    bjt_x, bjt_y, comp.name, comp.bjt_type, (bjt_x - 40, bjt_y))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(col_pt[0], col_pt[1], x1, y1))
                local_gnd_positions.append((emit_pt[0], emit_pt[1] + 10))
                svg_parts.append(wire(emit_pt[0], emit_pt[1], emit_pt[0], emit_pt[1] + 10))
            elif collector_is_vdd:
                bjt_x = x2
                bjt_y = y2 - 50
                svg_str, col_pt, base_pt, emit_pt = draw_bjt(
                    bjt_x, bjt_y, comp.name, comp.bjt_type, (bjt_x - 40, bjt_y))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(emit_pt[0], emit_pt[1], x2, y2))
                svg_parts.append(manhattan_wire(col_pt[0], col_pt[1], x1, y1))
            else:
                mx = (x1 + x2) // 2
                my = (y1 + y2) // 2
                svg_str, col_pt, base_pt, emit_pt = draw_bjt(
                    mx, my, comp.name, comp.bjt_type, (mx - 40, my))
                svg_parts.append(svg_str)
                svg_parts.append(manhattan_wire(col_pt[0], col_pt[1], x1, y1))
                svg_parts.append(manhattan_wire(emit_pt[0], emit_pt[1], x2, y2))

            # Base wire
            bx, by = pos.get(base_node, (base_pt[0] - 30, base_pt[1]))
            svg_parts.append(manhattan_wire(base_pt[0], base_pt[1], bx, by))
            if _is_gnd(base_node):
                local_gnd_positions.append((base_pt[0] - 10, base_pt[1] + 20))
                svg_parts.append(wire(base_pt[0], base_pt[1],
                                      base_pt[0] - 10, base_pt[1]))
                svg_parts.append(wire(base_pt[0] - 10, base_pt[1],
                                      base_pt[0] - 10, base_pt[1] + 20))
            drawn_nodes.add(base_node)

        elif isinstance(comp, OpAmp):
            # Op-amp: nodes[0]=inp, nodes[1]=inn, nodes[2]=out
            out_node = comp.nodes[2]
            inp_node = comp.nodes[0]
            inn_node = comp.nodes[1]
            ox, oy = pos.get(out_node, (x2, y2))
            inx, iny = pos.get(inn_node, (x1, y1))
            # Place op-amp between inn and out
            oa_x = (inx + ox) // 2
            oa_y = oy
            svg_str, inp_pt, inn_pt, out_pt = draw_opamp(oa_x, oa_y, comp.name)
            svg_parts.append(svg_str)
            # Wire from out to out_node
            svg_parts.append(wire(out_pt[0], out_pt[1], ox, oy))
            # Wire from inn (inverting) to inn_node
            svg_parts.append(manhattan_wire(inn_pt[0], inn_pt[1], inx, iny))
            # Wire from inp (non-inverting) to inp_node or local gnd
            if _is_gnd(inp_node):
                # Local ground stub: go left from + input, then down
                stub_x = inp_pt[0] - 25
                gnd_stub_y = inn_pt[1] + 10
                svg_parts.append(wire(inp_pt[0], inp_pt[1], stub_x, inp_pt[1]))
                svg_parts.append(wire(stub_x, inp_pt[1], stub_x, gnd_stub_y))
                local_gnd_positions.append((stub_x, gnd_stub_y))
            else:
                ipx, ipy = pos.get(inp_node, (oa_x - 40, oa_y - 15))
                svg_parts.append(manhattan_wire(inp_pt[0], inp_pt[1], ipx, ipy))
            drawn_nodes.update([inp_node, inn_node, out_node])

        else:
            # Generic: draw as labeled box
            mx, my = (x1 + x2) // 2, (y1 + y2) // 2
            bw, bh = 28, 20
            svg_parts.append(wire(x1, y1, mx, y1))
            svg_parts.append(wire(mx, y1, mx, my - bh // 2))
            svg_parts.append(
                f'<rect x="{mx-bw//2}" y="{my-bh//2}" width="{bw}" height="{bh}" '
                f'fill="none" stroke="{COL_ACT}" stroke-width="2" rx="3"/>')
            svg_parts.append(label(mx, my, comp.name[0], COL_ACT, 10))
            svg_parts.append(wire(mx, my + bh // 2, mx, y2))
            svg_parts.append(wire(mx, y2, x2, y2))
            svg_parts.append(label(mx + bw // 2 + 6, my, comp.name, COL_LBL, 10, 'start'))

        drawn_comps.add(id(comp))

    # ── Draw local ground symbols ─────────────────────────────────────
    for gx, gy in local_gnd_positions:
        svg_parts.append(draw_gnd(gx, gy))

    # ── Draw node dots and labels ───────────────────────────────────────
    for node, (x, y) in pos.items():
        is_gnd = _is_gnd(node)
        is_vdd = _is_vdd(node)

        if is_gnd:
            pass  # ground handled via local symbols above
        elif is_vdd:
            svg_parts.append(draw_vdd(x, y))
        else:
            # Junction dot
            n_connections = len(adj.get(node, []))
            if n_connections >= 2:
                svg_parts.append(
                    f'<circle cx="{x}" cy="{y}" r="3.5" fill="{COL_NODE}"/>')
            # Node label
            svg_parts.append(label(x, y - 12, node, '#888888', 10))

    svg_parts.append('</svg>')

    with open(filename, 'w', encoding='utf-8') as f:
        f.write('\n'.join(svg_parts))
    print(f"Circuit schematic saved: {filename}")


def run_analyses(result: SymbolicResult, analyses: List[AnalysisCommand]):
    """Execute all requested analysis commands and print results.

    Processes .tf, .imp, .ac, .sens, .noise, .step, .approx directives.
    """
    if not analyses:
        # Default: print all node voltages
        print("No analysis commands found. Showing all node voltages:\n")
        print(result.summary())
        return

    for ac in analyses:
        if ac.cmd_type == 'tf':
            # ── Transfer function ────────────────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            print(f"Transfer Function: V({out},{ref}) / {src}")
            print("-" * 60)

            H = result.transfer(out, ref, src)

            # Show the expression
            print(f"\n  H(s) = {H}")

            # Show numerator/denominator separately if complex
            num, den = fraction(H)
            if not den.is_number:
                print(f"\n  Numerator:   {factor(num)}")
                print(f"  Denominator: {factor(den)}")

            # DC gain
            dc = result.dc_gain(H)
            print(f"\n  DC gain H(0) = {dc}")

            # Poles and zeros
            p = result.poles(H)
            z = result.zeros(H)
            den_deg = result.denominator_degree(H)
            num_deg = result.numerator_degree(H)
            print(f"\n{format_poles_zeros(p, z, den_deg, num_deg)}")

            # LaTeX
            print(f"\n  LaTeX: H(s) = {result.to_latex(H)}")
            print()

        elif ac.cmd_type == 'imp':
            # ── Driving-point impedance ──────────────────────────────────
            n1 = ac.args['n1']
            n2 = ac.args['n2']

            print(f"Impedance: Z({n1},{n2})")
            print("-" * 60)

            Z = result.impedance(n1, n2)
            print(f"\n  Z(s) = {Z}")

            # LaTeX
            print(f"\n  LaTeX: Z(s) = {result.to_latex(Z)}")
            print()

        elif ac.cmd_type == 'ac':
            # ── Bode plot (AC sweep) ─────────────────────────────────────
            # Overlays ALL preceding .tf transfer functions on one plot
            sweep = ac.args.get('sweep', 'dec')
            npoints = int(ac.args.get('npoints', '200'))
            fstart = parse_si(ac.args.get('fstart', '1'))
            fstop = parse_si(ac.args.get('fstop', '1G'))

            # Collect all .tf transfer functions
            H_list = []
            labels = []
            for prev_ac in analyses:
                if prev_ac.cmd_type == 'tf':
                    H = result.transfer(prev_ac.args['out'],
                                       prev_ac.args['ref'],
                                       prev_ac.args['source'])
                    H_list.append(H)
                    labels.append(
                        f"V({prev_ac.args['out']})/{prev_ac.args['source']}")
            if not H_list:
                print("WARNING: .ac requires at least one .tf directive before it.")
                continue

            n_traces = len(H_list)
            print(f"AC Analysis (Bode Plot) — {n_traces} trace{'s' if n_traces > 1 else ''}")
            print("-" * 60)
            _bode_plot(H_list, float(fstart), float(fstop), npoints, sweep,
                       labels=labels)
            print()

        elif ac.cmd_type == 'sens':
            # ── Sensitivity analysis ─────────────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            H = result.transfer(out, ref, src)

            print(f"Sensitivity Analysis: V({out},{ref}) / {src}")
            print("-" * 60)
            _sensitivity_analysis(H, result)
            print()

        elif ac.cmd_type == 'noise':
            # ── Noise analysis ───────────────────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            print(f"Noise Analysis: output at V({out},{ref})")
            print("-" * 60)
            _noise_analysis(result, out, ref, src)
            print()

        elif ac.cmd_type == 'approx':
            # ── Approximate simplification ───────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            H = result.transfer(out, ref, src)

            print(f"Approximate Simplification: V({out},{ref}) / {src}")
            print("-" * 60)
            _approx_simplify(H)
            print()

        elif ac.cmd_type == 'step':
            # ── Step response ────────────────────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            H = result.transfer(out, ref, src)

            print(f"Step Response: V({out},{ref}) / {src}")
            print("-" * 60)
            _step_response(H)
            print()

        elif ac.cmd_type == 'param':
            # ── Numerical substitution ─────────────────────────────────
            subs_dict = _apply_param_substitution(result, ac.args)
            print("Parameter Substitution (.param)")
            print("-" * 60)
            print(f"\n  Substitutions: {', '.join(f'{k}={v}' for k,v in ac.args.items())}")

            # Re-evaluate all preceding transfer functions with substitutions
            for prev in analyses:
                if prev.cmd_type == 'tf':
                    out = prev.args['out']
                    ref = prev.args['ref']
                    src = prev.args['source']
                    H = result.transfer(out, ref, src)
                    H_num = cancel(H.subs(subs_dict))
                    print(f"\n  H(s) = V({out},{ref})/{src} with params:")
                    print(f"    H(s) = {H_num}")
                    dc = H_num.subs(s, 0)
                    print(f"    DC gain H(0) = {dc}")

                    # Try to get numerical poles/zeros
                    p = result.poles(H_num)
                    z = result.zeros(H_num)
                    if p:
                        print("    Poles:")
                        for i, pole in enumerate(p):
                            val = complex(pole)
                            freq = abs(val) / (2 * 3.14159265)
                            print(f"      s{i+1} = {pole}  (f = {freq:.4g} Hz)")
                    if z:
                        print("    Zeros:")
                        for i, zero in enumerate(z):
                            print(f"      z{i+1} = {zero}")
            print()

        elif ac.cmd_type == 'pzmap':
            # ── Pole-zero map ──────────────────────────────────────────
            out = ac.args['out']
            ref = ac.args['ref']
            src = ac.args['source']

            H = result.transfer(out, ref, src)

            print(f"Pole-Zero Map: V({out},{ref}) / {src}")
            print("-" * 60)
            _pzmap_plot(H)
            print()

        elif ac.cmd_type == 'zin':
            # ── Input impedance ────────────────────────────────────────
            src = ac.args['source']
            Zin = _compute_zin(result, src)

            print(f"Input Impedance: Zin seen by {src}")
            print("-" * 60)
            print(f"\n  Zin(s) = {Zin}")
            dc = Zin.subs(s, 0) if hasattr(Zin, 'subs') else Zin
            print(f"  Zin(DC) = {dc}")
            print(f"\n  LaTeX: Z_{{in}}(s) = {result.to_latex(Zin)}")
            print()

        elif ac.cmd_type == 'zout':
            # ── Output impedance ───────────────────────────────────────
            node = ac.args['node']
            ref = ac.args['ref']
            src = ac.args['source']

            print(f"Output Impedance: Zout at {node} (source {src} zeroed)")
            print("-" * 60)
            Zout = _compute_zout(result._netlist_text, node, ref, src)
            print(f"\n  Zout(s) = {Zout}")
            dc = Zout.subs(s, 0) if hasattr(Zout, 'subs') else Zout
            print(f"  Zout(DC) = {dc}")
            print(f"\n  LaTeX: Z_{{out}}(s) = {result.to_latex(Zout)}")
            print()

        elif ac.cmd_type == 'thevenin':
            # ── Thevenin equivalent ───────────────────────────────────────
            node = ac.args['node']
            ref = ac.args['ref']
            src = ac.args['source']

            print(f"Thevenin Equivalent: port ({node},{ref}), source={src}")
            print("-" * 60)

            # Vth = open-circuit voltage at the port (already solved)
            Vth = result.voltage(node, ref)
            print(f"\n  V_th(s) = {cancel(Vth)}")
            Vth_dc = simplify(Vth.subs(s, 0))
            print(f"  V_th(0) = {Vth_dc}")

            # Zth = output impedance (zero the input, measure Z at port)
            Zth = _compute_zout(result._netlist_text, node, ref, src,
                                use_wolfram=False)
            print(f"\n  Z_th(s) = {cancel(Zth)}")
            Zth_dc = simplify(Zth.subs(s, 0))
            print(f"  Z_th(0) = {Zth_dc}")

            # Norton equivalent: In = Vth / Zth
            if Zth != 0 and Zth != sp.zoo:
                In = cancel(Vth / Zth)
                print(f"\n  Norton: I_n(s) = V_th/Z_th = {In}")
                In_dc = simplify(In.subs(s, 0))
                print(f"  I_n(0) = {In_dc}")

            # LaTeX
            print(f"\n  LaTeX: V_{{th}}(s) = {result.to_latex(Vth)}")
            print(f"  LaTeX: Z_{{th}}(s) = {result.to_latex(Zth)}")
            print()

        elif ac.cmd_type == 'norton':
            # ── Norton equivalent (alias: compute same as Thevenin) ───────
            node = ac.args['node']
            ref = ac.args['ref']
            src = ac.args['source']

            print(f"Norton Equivalent: port ({node},{ref}), source={src}")
            print("-" * 60)

            Vth = result.voltage(node, ref)
            Zth = _compute_zout(result._netlist_text, node, ref, src,
                                use_wolfram=False)

            # Norton current: In = Vth / Zth
            if Zth != 0 and Zth != sp.zoo:
                In = cancel(Vth / Zth)
                print(f"\n  I_n(s) = {In}")
                In_dc = simplify(In.subs(s, 0))
                print(f"  I_n(0) = {In_dc}")
            else:
                print(f"\n  Z_th = {Zth} — cannot compute Norton current")

            print(f"\n  Z_n(s) = Z_th(s) = {cancel(Zth)}")
            print(f"\n  V_th(s) = {cancel(Vth)}  (Thevenin voltage)")
            print()

        elif ac.cmd_type == 'model':
            # Models are handled during pre-processing, skip here
            pass


# ══════════════════════════════════════════════════════════════════════════════
#  7. BUILT-IN EXAMPLE CIRCUITS
# ══════════════════════════════════════════════════════════════════════════════

EXAMPLES = {
    'rc_lowpass': """* RC Low-Pass Filter
* Classic first-order filter: H(s) = 1/(1+sRC)
Vin in gnd AC 1
R1 in out
C1 out gnd
.tf V(out) Vin
.end
""",

    'rlc_bandpass': """* RLC Series Bandpass Filter
* Second-order: resonance at w0 = 1/sqrt(LC), Q = w0*L/R
Vin in gnd AC 1
R1 in n1
L1 n1 n2
C1 n2 out
Rload out gnd
.tf V(out) Vin
.end
""",

    'common_source': """* Common-Source NMOS Amplifier (small-signal)
* Av = -gm * (rds || Rload), bandwidth limited by Miller effect on Cgd
Vin in gnd AC 1
Rs in gate
M1 drain gate gnd gnd NMOS
Rload vdd drain
.tf V(drain) Vin
.end
""",

    'diode_clipper': """* Diode Clipper Circuit (small-signal)
* Diode limits signal swing; small-signal model shows attenuation
Vin in gnd AC 1
R1 in out
D1 out gnd
.tf V(out) Vin
.end
""",

    'inverting_opamp': """* Inverting Op-Amp Amplifier
* Gain = -Rf/Rin (ideal), or -Rf/Rin * A/(A + 1 + Rf/Rin) (finite gain)
Vin in gnd AC 1
Rin in inn
Rf out inn
X1 gnd inn out OPAMP
.tf V(out) Vin
.end
""",

    'sallen_key': """* Sallen-Key Low-Pass Filter (2nd order, unity gain)
* Uses ideal op-amp as voltage follower
Vin in gnd AC 1
R1 in n1
R2 n1 n2
C1 n1 out
C2 n2 gnd
X1 out n2 out IDEAL_OPAMP
.tf V(out) Vin
.end
""",

    'cascode': """* Cascode Amplifier (two NMOS)
* High output impedance, reduced Miller effect
* M1 = common source, M2 = common gate
* vbias is AC ground (fixed DC bias → short to gnd in small-signal)
Vin in gnd AC 1
Rs in gate1
M1 mid gate1 gnd gnd NMOS
M2 drain gnd mid gnd NMOS
Rload vdd drain
.tf V(drain) Vin
.end
""",
}


def list_examples():
    """Print available built-in examples."""
    print("Available examples:")
    for name, netlist in EXAMPLES.items():
        # Extract the title from the first comment line
        title = netlist.strip().split('\n')[0].lstrip('* ').strip()
        print(f"  {name:20s} — {title}")


# ══════════════════════════════════════════════════════════════════════════════
#  8. PYTHON API (for Jupyter notebooks and scripting)
# ══════════════════════════════════════════════════════════════════════════════

class Circuit:
    """High-level Python API for the symbolic circuit solver.

    Usage:
        from symbolic_solver import Circuit

        # From a file
        c = Circuit.from_file('examples/rc_lowpass.cir')

        # From a string
        c = Circuit('''
        Vin in gnd AC 1
        R1 in out 10k
        C1 out gnd 10n
        .tf V(out) Vin
        .end
        ''')

        # Get transfer function
        H = c.transfer('V(out)', 'Vin')
        print(H)
        print(H.latex)

        # Substitute numerical values
        H_num = c.transfer('V(out)', 'Vin', params={'R1': '10k', 'C1': '10n'})

        # Bode plot
        c.bode('V(out)', 'Vin', fstart=1, fstop=1e7)

        # Pole-zero map
        c.pzmap('V(out)', 'Vin')

        # Input/output impedance
        Zin = c.zin('Vin')
        Zout = c.zout('out', 'Vin')

    See: [[Research/SymbolicCircuitSolver/CLAUDE.md]]
    """

    def __init__(self, netlist: str, wolfram: bool = False):
        """Create a Circuit from a netlist string."""
        import io
        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            self._result, self._analyses = solve_circuit(netlist, use_wolfram=wolfram)
        finally:
            sys.stdout = old_stdout
        self._netlist = netlist
        self._wolfram = wolfram

    @classmethod
    def from_file(cls, path: str, wolfram: bool = False) -> 'Circuit':
        """Create a Circuit from a netlist file."""
        with open(path, 'r') as f:
            text = f.read()
        return cls(text, wolfram=wolfram)

    def transfer(self, output: str, source: str, ref: str = 'gnd',
                 params: Dict[str, str] = None) -> 'TransferFunction':
        """Compute transfer function H(s) = V(output)/V(source).

        Args:
            output: Output node name, or 'V(node)' / 'V(n1,n2)' format
            source: Input source name
            ref: Reference node (default 'gnd')
            params: Optional dict of param=value for numerical substitution

        Returns:
            TransferFunction object with .expr, .latex, .poles, .zeros, etc.
        """
        # Parse 'V(node)' or 'V(n1,n2)' format
        m = re.match(r'V\((\w+)(?:,\s*(\w+))?\)', output)
        if m:
            out_node = m.group(1)
            ref = m.group(2) or ref
        else:
            out_node = output

        H = self._result.transfer(out_node, ref, source)

        if params:
            subs_dict = _apply_param_substitution(self._result, params)
            H = cancel(H.subs(subs_dict))

        return TransferFunction(H, self._result)

    def voltage(self, node: str, ref: str = 'gnd') -> Any:
        """Get symbolic voltage at a node."""
        return self._result.voltage(node, ref)

    def current(self, source: str) -> Any:
        """Get branch current through a voltage source."""
        return self._result.current(source)

    def impedance(self, n1: str, n2: str) -> Any:
        """Get driving-point impedance between two nodes."""
        return self._result.impedance(n1, n2)

    def zin(self, source: str) -> Any:
        """Compute input impedance seen by a voltage source."""
        return _compute_zin(self._result, source)

    def zout(self, node: str, source: str, ref: str = 'gnd') -> Any:
        """Compute output impedance at a node with the input source zeroed."""
        return _compute_zout(self._netlist, node, ref, source,
                             use_wolfram=self._wolfram)

    def bode(self, output: str, source: str, ref: str = 'gnd',
             fstart: float = 1, fstop: float = 1e9,
             npoints: int = 200, filename: str = 'bode.png'):
        """Generate a Bode plot."""
        tf = self.transfer(output, source, ref)
        _bode_plot(tf.expr, fstart, fstop, npoints, 'dec', filename)

    def pzmap(self, output: str, source: str, ref: str = 'gnd',
              filename: str = 'pzmap.png'):
        """Generate a pole-zero map plot."""
        tf = self.transfer(output, source, ref)
        _pzmap_plot(tf.expr, filename)

    def step(self, output: str, source: str, ref: str = 'gnd',
             filename: str = 'step_response.png'):
        """Generate step response."""
        tf = self.transfer(output, source, ref)
        _step_response(tf.expr, filename)

    def svg(self, filename: str = 'circuit.svg'):
        """Generate an SVG schematic drawing."""
        _draw_circuit_svg(self._result.components, self._result.mna, filename)

    def latex_report(self, filename: str = 'report.tex'):
        """Generate a LaTeX report."""
        _generate_latex_report(self._result, self._analyses, filename)

    @property
    def nodes(self) -> List[str]:
        """List of node names."""
        return list(self._result.mna.nodes)

    @property
    def components(self) -> List[Component]:
        """List of components."""
        return self._result.components

    @property
    def symbols(self) -> List[Symbol]:
        """List of free symbols in the solution."""
        syms = set()
        for v in self._result.solution.values():
            if hasattr(v, 'free_symbols'):
                syms.update(v.free_symbols)
        syms.discard(s)  # remove Laplace variable
        return sorted(syms, key=str)

    def __repr__(self):
        return (f"Circuit({len(self._result.components)} components, "
                f"{len(self._result.mna.nodes)} nodes)")


class TransferFunction:
    """Wrapper around a symbolic transfer function with convenience methods.

    Provides .expr, .latex, .poles, .zeros, .dc_gain, and Jupyter display.

    See: [[Mathematics/Laplace Transform.md]]
    """

    def __init__(self, expr: Any, result: SymbolicResult):
        self.expr = expr
        self._result = result

    @property
    def latex(self) -> str:
        """LaTeX string of the transfer function."""
        return self._result.to_latex(self.expr)

    @property
    def dc_gain(self) -> Any:
        """DC gain H(0)."""
        return self._result.dc_gain(self.expr)

    @property
    def poles(self) -> Optional[List]:
        """Poles of H(s)."""
        return self._result.poles(self.expr)

    @property
    def zeros(self) -> Optional[List]:
        """Zeros of H(s)."""
        return self._result.zeros(self.expr)

    @property
    def numerator(self) -> Any:
        """Numerator polynomial."""
        return fraction(self.expr)[0]

    @property
    def denominator(self) -> Any:
        """Denominator polynomial."""
        return fraction(self.expr)[1]

    def subs(self, *args, **kwargs) -> 'TransferFunction':
        """Substitute values, returning a new TransferFunction."""
        return TransferFunction(cancel(self.expr.subs(*args, **kwargs)),
                                self._result)

    def eval(self, s_val) -> complex:
        """Evaluate H(s) at a specific s value (e.g., s=j*2*pi*f)."""
        return complex(self.expr.subs(s, s_val))

    def _repr_latex_(self):
        """Jupyter notebook LaTeX display."""
        return f'$H(s) = {self.latex}$'

    def __repr__(self):
        return f"H(s) = {self.expr}"

    def __str__(self):
        return str(self.expr)


# ══════════════════════════════════════════════════════════════════════════════
#  9. CLI ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main():
    """Command-line interface for the symbolic circuit solver.

    Usage:
      python symbolic_solver.py circuit.cir          — solve a netlist file
      python symbolic_solver.py --example rc_lowpass  — run a built-in example
      python symbolic_solver.py --list                — list built-in examples
    """
    # Windows UTF-8 output
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')

    parser = argparse.ArgumentParser(
        description='Symbolic Circuit Solver — SPICE-like netlist to closed-form H(s)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python symbolic_solver.py circuit.cir
  python symbolic_solver.py --example rc_lowpass
  python symbolic_solver.py --example common_source
  python symbolic_solver.py --list
        """
    )
    parser.add_argument('netlist', nargs='?', help='Path to netlist file (.cir)')
    parser.add_argument('--example', '-e', help='Run a built-in example')
    parser.add_argument('--list', '-l', action='store_true', help='List built-in examples')
    parser.add_argument('--latex', action='store_true',
                        help='Generate LaTeX report (report.tex)')
    parser.add_argument('--all-voltages', '-a', action='store_true',
                        help='Show all node voltages (even without .tf)')
    parser.add_argument('--wolfram', '-w', action='store_true',
                        help='Use WolframScript as symbolic backend (faster for complex circuits)')
    parser.add_argument('--compare', '-c', metavar='RAW_FILE',
                        help='Compare against LTSpice .raw file')
    parser.add_argument('--svg', action='store_true',
                        help='Generate SVG schematic drawing (circuit.svg)')

    args = parser.parse_args()

    if args.list:
        list_examples()
        return

    # Get netlist text
    if args.example:
        if args.example not in EXAMPLES:
            print(f"Unknown example: '{args.example}'")
            list_examples()
            return
        netlist_text = EXAMPLES[args.example]
        netlist_base_dir = '.'
        print(f"═══ Example: {args.example} ═══")
    elif args.netlist:
        with open(args.netlist, 'r') as f:
            netlist_text = f.read()
        print(f"═══ File: {args.netlist} ═══")
        netlist_base_dir = os.path.dirname(os.path.abspath(args.netlist))
    else:
        parser.print_help()
        return

    # Print the netlist
    print(netlist_text)

    # Solve
    print("=" * 60)
    result, analyses = solve_circuit(netlist_text, use_wolfram=args.wolfram,
                                     base_dir=netlist_base_dir if args.netlist else '.')
    print("=" * 60)

    # Show all voltages if requested
    if args.all_voltages:
        print(result.summary())
        print()

    # Run requested analyses
    run_analyses(result, analyses)

    # Generate LaTeX report if requested
    if args.latex:
        _generate_latex_report(result, analyses)

    # Compare with LTSpice if requested
    if args.compare:
        # Find the first .tf to use
        for ac in analyses:
            if ac.cmd_type == 'tf':
                H = result.transfer(ac.args['out'], ac.args['ref'], ac.args['source'])
                out_var = f"V({ac.args['out']})"
                _ltspice_compare(H, args.compare, out_var)
                break

    # Generate SVG schematic if requested
    if args.svg:
        _draw_circuit_svg(result.components, result.mna)


if __name__ == '__main__':
    main()
