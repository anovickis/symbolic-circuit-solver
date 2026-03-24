---
feature: thumbnails/external/26703c26140cb76aa05207a288e87a6d.svg
thumbnail: thumbnails/external/26703c26140cb76aa05207a288e87a6d.svg
---
# Symbolic Circuit Solver

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://python.org)

A symbolic circuit analysis tool that produces **closed-form algebraic transfer functions** from SPICE-like netlists. Where SPICE gives you a table of numbers, this gives you:

$$H(s) = \frac{-g_m R_L}{1 + s R_L C_{gd}}$$

Built on Modified Nodal Analysis (MNA) with SymPy. Single file, no compilation, 14 component types, 14 analysis commands, 30 example circuits.

## Why Symbolic?

Numerical simulators (LTSpice, ngspice) tell you *what* a circuit does at specific values. Symbolic analysis tells you *why* — you see the exact dependence on every parameter, identify dominant poles by inspection, and derive design equations directly from the transfer function.

This tool is useful for:
- **Circuit design** — derive gain, bandwidth, and stability expressions before choosing component values
- **Teaching** — show students closed-form results instead of opaque simulation output
- **Design space exploration** — sensitivity analysis reveals which parameters matter most
- **Documentation** — export LaTeX equations directly into reports and papers

## Features

- **Symbolic MNA solver** — exact closed-form transfer functions, poles, zeros, impedances
- **14 component types** — R, L, C, V, I, diode, MOSFET, BJT, op-amp, all four controlled sources, coupled inductors
- **14 analysis commands** — transfer functions, Bode plots, pole-zero maps, step response, noise, sensitivity, Thevenin/Norton equivalents, impedance analysis
- **SVG schematic generator** — Manhattan-routed circuit diagrams from netlist (dark theme)
- **LaTeX report generator** — publication-ready equations and plots
- **Python API** — `Circuit` class for scripting and Jupyter notebooks
- **Hybrid symbolic/numerical** — specify a value and it's a number; omit it and it's a symbol
- **WolframScript backend** — optional fast path for large symbolic systems
- **30 example circuits** — from RC filters to cascode amplifiers to PLL loop filters

## Quick Start

```bash
pip install sympy matplotlib numpy

# Run a built-in example
python symbolic_solver.py --example rc_lowpass

# Solve your own netlist
python symbolic_solver.py my_circuit.cir

# Generate SVG schematic + LaTeX report
python symbolic_solver.py my_circuit.cir --svg --latex
```

### Example Output

```
$ python symbolic_solver.py --example rc_lowpass

Transfer Function: V(out,gnd) / Vin
------------------------------------------------------------

  H(s) = 1/(C1*R1*s + 1)

  DC gain H(0) = 1

  Poles:
    s1 = -1/(C1*R1)
  Zeros: none

  LaTeX: H(s) = \frac{1}{C_{1} R_{1} s + 1}
```

### Example Schematic (SVG output)

The `--svg` flag generates Manhattan-routed circuit schematics:

![Circuit schematic](circuit.svg)

### Example Bode Plot

![Bode plot](bode.png)

### Example Pole-Zero Map

![Pole-zero map](pzmap.png)

## Netlist Format

Standard SPICE-like syntax with one key rule: **omit a component value to make it symbolic**.

```spice
* Common-source MOSFET amplifier
Vin in gnd AC 1
Rs in gate 1k              * Rs = 1000 (numerical)
M1 drain gate gnd gnd NMOS gm=2m Cgs=10p
Rload vdd drain            * Rload = symbol (symbolic)
.tf V(drain) Vin
.end
```

### SI Prefixes

`f` (femto), `p` (pico), `n` (nano), `u` (micro), `m` (milli), `k` (kilo), `M`/`MEG` (mega), `G` (giga), `T` (tera)

## Supported Components

| Prefix | Component | Example |
|--------|-----------|---------|
| `R` | Resistor | `R1 a b 10k` |
| `C` | Capacitor | `C1 a b 100p` |
| `L` | Inductor | `L1 a b 1u` |
| `V` | Voltage source | `Vin a b AC 1` |
| `I` | Current source | `I1 a b AC 1m` |
| `D` | Diode (small-signal) | `D1 a k rd=50 Cj=10p` |
| `M` | MOSFET | `M1 d g s b NMOS gm=5m rds=50k` |
| `Q` | BJT (hybrid-pi) | `Q1 c b e NPN gm=40m rpi=2.5k` |
| `X` | Op-Amp | `X1 + - out IDEAL_OPAMP` |
| `E` | VCVS | `E1 o+ o- i+ i- 1000` |
| `G` | VCCS | `G1 o+ o- i+ i- 5m` |
| `F` | CCCS | `F1 o+ o- Vsense 100` |
| `H` | CCVS | `H1 o+ o- Vsense 1k` |
| `K` | Coupled inductors | `K1 L1 L2 0.95` |

## Analysis Commands

| Command | Syntax | Output |
|---------|--------|--------|
| `.tf` | `.tf V(out) Vin` | Transfer function H(s), poles, zeros, DC gain |
| `.imp` | `.imp node1 node2` | Driving-point impedance Z(s) |
| `.ac` | `.ac dec 200 1 1MEG` | Bode plot (magnitude + phase) |
| `.zin` | `.zin Vin` | Input impedance seen by source |
| `.zout` | `.zout out gnd Vin` | Output impedance |
| `.thevenin` | `.thevenin out gnd Vin` | Thevenin equivalent (Vth, Zth) |
| `.norton` | `.norton out gnd Vin` | Norton equivalent (In, Zn) |
| `.pzmap` | `.pzmap V(out) Vin` | Pole-zero map plot |
| `.sens` | `.sens V(out) R1 C1` | Sensitivity dH/d(param) |
| `.noise` | `.noise out gnd Vin` | Noise spectral density |
| `.step` | `.step` | Step response via inverse Laplace |
| `.approx` | `.approx order` | Rational approximation (reduce order) |
| `.param` | `.param R1=10k C1=100p` | Substitute numerical values |
| `.model` | `.model NAME TYPE params` | Reusable component model |

Also supports `.include`, `.lib`, and `.subckt` / `.ends` for modular netlists.

## Python API

```python
from symbolic_solver import Circuit

c = Circuit.from_file('examples/common_source.cir')

# Symbolic transfer function
H = c.transfer('V(drain)', 'Vin')
print(H.expr)       # SymPy expression
print(H.dc_gain)    # DC gain H(0)
print(H.poles)      # list of poles
print(H.zeros)      # list of zeros
print(H.latex)      # LaTeX string

# Impedance analysis
Z = c.impedance('drain', 'gnd')

# Generate plots and outputs
c.bode('V(drain)', 'Vin', fstart=1, fstop=1e9)
c.pzmap('V(drain)', 'Vin')
c.step('V(drain)', 'Vin')
c.svg()              # circuit schematic → circuit.svg
c.latex_report()     # full report → report.tex
```

## CLI Reference

```
python symbolic_solver.py [netlist.cir] [options]

positional arguments:
  netlist               Path to netlist file (.cir)

options:
  --example, -e NAME    Run a built-in example
  --list, -l            List built-in examples
  --svg                 Generate SVG circuit schematic
  --latex               Generate LaTeX report
  --wolfram, -w         Use WolframScript backend (faster for large circuits)
  --compare, -c FILE    Compare against LTSpice .raw file
  --all-voltages, -a    Show all node voltages
```

## Examples

30 example circuits in `examples/`:

| File | Circuit | Key feature |
|------|---------|-------------|
| `rc_lowpass.cir` | RC low-pass filter | Basic MNA, first-order |
| `rlc_bandpass.cir` | RLC bandpass | Inductor branch currents, resonance |
| `common_source.cir` | NMOS common-source | MOSFET small-signal model |
| `bjt_common_emitter.cir` | BJT CE amplifier | Hybrid-pi model |
| `inverting_opamp.cir` | Inverting op-amp | Ideal op-amp macro |
| `sallen_key.cir` | Sallen-Key 2nd-order LP | Active filter design |
| `butterworth_2nd.cir` | MFB active filter | Multiple feedback topology |
| `diff_pair.cir` | MOSFET differential pair | Multi-device analysis |
| `cascode_amp.cir` | Cascode NMOS | High-impedance output stage |
| `current_mirror.cir` | NMOS current mirror | Matched device analysis |
| `pll_loop_filter.cir` | PLL loop filter | Impedance analysis |
| `coupled_inductors.cir` | Transformer | Mutual inductance K coupling |
| `thevenin_test.cir` | Voltage divider | Thevenin/Norton equivalents |
| `ac_overlay_test.cir` | Two RC filters | Multi-trace Bode overlay |
| `subcircuit_test.cir` | Subcircuit instantiation | `.subckt` / `.ends` |
| `include_test.cir` | Model library | `.include` / `.model` |

...and 14 more covering controlled sources, sensitivity, noise, step response, pole-zero maps, and parameter sweeps.

## How It Works

1. **Parse** — SPICE-like netlist is tokenized into component objects and analysis commands
2. **Stamp** — Each component stamps its contribution into the MNA matrices (G + sC)
3. **Solve** — The system `(G + sC) · x = b` is solved symbolically using selective Cramer's rule (only the needed variables, for speed)
4. **Extract** — Transfer functions, impedances, poles, zeros are derived from the symbolic solution
5. **Render** — Results are output as terminal text, LaTeX, Bode/PZ/step plots, SVG schematics, or full reports

For large symbolic systems, an optional WolframScript backend (`--wolfram`) provides faster symbolic simplification.

## Requirements

- **Python 3.8+**
- **SymPy** (required) — symbolic mathematics
- **matplotlib + numpy** (optional) — Bode plots, step response, pole-zero maps
- **cairosvg** (optional) — SVG to PNG conversion
- **WolframScript** (optional) — faster symbolic backend for complex circuits

## License

[MIT](LICENSE)

## Author

Alex Novickis — [LinkedIn](https://linkedin.com/in/anovickis)
