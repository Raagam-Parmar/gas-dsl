# GAS-DSL

[![CI](https://github.com/Raagam-Parmar/gas-dsl/actions/workflows/ci.yml/badge.svg)](https://github.com/Raagam-Parmar/gas-dsl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**GAS-DSL** is a statically-typed domain-specific language embedded in OCaml that compiles Gather-Apply-Scatter (GAS) graph processing algorithms directly into standalone NVIDIA PTX (Parallel Thread Execution) assembly.

Targeting static CSR graphs, the compiler generates decoupled GPU kernels, an edge-parallel **Scatter** kernel and an optional vertex-parallel **Apply** kernel, for algorithms like Single-Source Shortest Path (SSSP), PageRank, Breadth-First Search (BFS), and Weakly Connected Components (WCC).

**Documentation:** [https://raagam-parmar.github.io/gas-dsl](https://raagam-parmar.github.io/gas-dsl/gas-dsl/index.html) | **Technical Report:** [docs/report/report.typ](docs/report/report.typ)

---

## Key Features

- **Type-Safe EDSL:** Phantom-typed arithmetic expressions (`'a expr`) with type-safe vertex and edge attribute readers.
- **Two-Stage IR:** Translates from high-level `GraphIR` (GAS semantics) to `LowerIR` (virtual register SSA, pointer arithmetic, hardware atomics) down to `Ptx.Ast`.
- **Target Architecture:** Generates optimized PTX targeting NVIDIA Compute Capability `sm_75` (Turing architecture) and above.
- **Hardware-Level Reductions:** Emits native integer atomic reductions (`atom.global.min/max/add`) and automated Compare-And-Swap retry loops (`atom.global.cas.b32`) for 32-bit floating-point min/max reductions.
- **Zero Host Runtime Dependency:** Generates pure PTX assembly without requiring proprietary CUDA runtime libraries at compile time.

---

## Getting Started & Installation

You can build and run `gas-dsl` either with **Nix** (no OCaml setup required) or with **opam** (OCaml's package manager).

### Option 1: Using Nix Flake (No OCaml setup required)

If you have [Nix](https://nixos.org/download/) installed, the flake provides the exact OCaml, Dune, and library versions automatically.

If flakes are not yet enabled in your Nix config, add the following to `~/.config/nix/nix.conf` (or pass `--extra-experimental-features 'nix-command flakes'` to each `nix` command):

```ini
experimental-features = nix-command flakes
```

**Run directly from GitHub:**
```bash
nix run github:Raagam-Parmar/gas-dsl
```

**Build from a local clone:**
```bash
git clone https://github.com/Raagam-Parmar/gas-dsl.git
cd gas-dsl
nix build
./result/bin/gas-dsl
```

**Enter a development shell & run the test suite:**
```bash
nix develop
dune build @all @runtest
```

### Option 2: Using opam (First-time OCaml setup)

New to OCaml? Follow these steps to install `opam` (OCaml's package manager), create an OCaml compiler environment ("switch"), and build `gas-dsl`.

1. **Install `opam` and `git`:**
   - **Ubuntu / Debian:**
     ```bash
     sudo apt update && sudo apt install -y opam git
     ```
   - **macOS (Homebrew):**
     ```bash
     brew install opam git
     ```
   - **Other platforms:** see the [official opam install guide](https://opam.ocaml.org/doc/Install.html).

2. **Initialize `opam` and create an OCaml 5.x switch:**
   ```bash
   opam init --bare -y
   opam switch create 5.2.1 -y
   eval $(opam env)
   ```
   > **Tip:** Run `eval $(opam env)` in any new terminal session (or run `opam init --shell-setup` once to add it to your shell profile automatically).

3. **Install `gas-dsl` or build from source:**

   **Install directly from GitHub:**
   ```bash
   opam pin add gas-dsl git+https://github.com/Raagam-Parmar/gas-dsl.git
   ```

   **Or clone, build, and run tests locally:**
   ```bash
   git clone https://github.com/Raagam-Parmar/gas-dsl.git
   cd gas-dsl
   opam install . --deps-only --with-test -y
   dune build @all @runtest
   ```
   *(If `ptxas` from the CUDA Toolkit is on your `PATH`, the test suite also validates the generated PTX assembly; otherwise PTX assembly checks are skipped automatically.)*

### Option 3: Existing opam & OCaml ≥ 5.0 users (Quick Reference)

**Pin from GitHub:**
```bash
opam pin add gas-dsl git+https://github.com/Raagam-Parmar/gas-dsl.git
```

**Update a pinned install:**
```bash
opam update && opam upgrade gas-dsl
```

**Pin from a local clone:**
```bash
git clone https://github.com/Raagam-Parmar/gas-dsl.git
cd gas-dsl
opam pin add gas-dsl .
```

**Unpin:**
```bash
opam pin remove gas-dsl
```

**Build & test locally:**
```bash
opam install . --deps-only --with-test
dune build @all @runtest
```

---

## Quick Example: PageRank in EDSL

```ocaml
open Gas_dsl.Edsl

let pagerank =
  let rank       = Vertex.f32 "rank" in
  let rank_accum = Vertex.f32 "rank_accum" in
  let out_deg    = Vertex.f32 "out_deg" in
  algorithm ~name:"pagerank"
    ~scatter:(scatter ~target:rank_accum ~reduce:Sum (fun ~src ~dst:_ ~edge:_ ->
      src.get rank /: src.get out_deg))
    ~apply:(apply ~dest:rank (fun ~self ->
      float 0.15 +: float 0.85 *: self.get rank_accum))
    ()

(* Compile to PTX assembly *)
let ptx_string =
  pagerank
  |> Gas_dsl.GraphIR.Translate.translate
  |> Gas_dsl.LowerIR.Translate.translate ~target:"sm_75"
  |> Gas_dsl.Ptx.Printer.to_string
```

---

## Authors

- **Raagam Parmar** ([@Raagam-Parmar](https://github.com/Raagam-Parmar))
- **M. Sreenath Karthick** ([@SreenathKarthick11](https://github.com/SreenathKarthick11))
- **M. Murali Karthick** ([@Murali47k](https://github.com/Murali47k))

Licensed under the [MIT License](LICENSE).
