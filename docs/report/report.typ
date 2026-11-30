// GAS-DSL Technical Overview & Architecture Guide
// Styled with Latin Modern (LaTeX-grade typography) and native vector diagrams.

#let navy = rgb("#1b365d")
#let slate = rgb("#3b6998")
#let tint = rgb("#f4f7fb")
#let border = rgb("#cbd5e1")
#let muted = luma(110)
#let accent = rgb("#b45309")

#set page(
  paper: "a4",
  margin: (x: 2.1cm, top: 2.2cm, bottom: 2.2cm),
  header: context {
    if here().page() > 1 {
      set text(size: 8.5pt, fill: muted, style: "italic")
      grid(
        columns: (1fr, 1fr),
        align: (left, right),
        [GAS-DSL: Architecture & Compiler Overview],
        [NVIDIA PTX (`sm_75`)],
      )
      v(-6pt)
      line(length: 100%, stroke: 0.4pt + border)
    }
  },
  footer: context {
    align(center, text(size: 8.5pt, fill: muted, counter(page).display("1 / 1", both: true)))
  },
)

#set text(
  font: "Latin Modern Roman",
  size: 10.5pt,
  lang: "en",
)

#show math.equation: set text(font: "Latin Modern Math")
#show raw: set text(font: "Latin Modern Mono", size: 8.5pt)

#set par(justify: true, leading: 0.65em, spacing: 0.9em)
#set heading(numbering: "1.1")

#show heading.where(level: 1): it => {
  v(12pt)
  block(breakable: false)[
    #text(size: 13.5pt, weight: "bold", fill: navy, it)
    #v(-4pt)
    #line(length: 100%, stroke: 0.6pt + border)
  ]
  v(4pt)
}

#show heading.where(level: 2): it => {
  v(8pt)
  text(size: 11pt, weight: "bold", fill: slate, it)
  v(2pt)
}

#show raw.where(block: true): block.with(
  fill: tint,
  stroke: 0.5pt + border,
  inset: 9pt,
  radius: 3pt,
  width: 100%,
)

// Booktabs-style tables (no vertical rules)
#show table.cell: set par(justify: false, leading: 0.55em)
#set table(
  stroke: (x, y) => (
    top: if y == 0 { 1.2pt + navy } else if y == 1 { 0.7pt + navy } else { none },
    bottom: if y == 0 { none } else { 0.4pt + border },
  ),
  fill: (col, row) => if row == 0 { tint } else { none },
  inset: (x: 8pt, y: 6pt),
)

// Helper: clean callout box
#let callout(title, body) = block(
  fill: tint,
  stroke: (left: 2.5pt + navy, rest: 0.4pt + border),
  inset: (x: 11pt, y: 8pt),
  radius: (right: 3pt),
  width: 100%,
  breakable: false,
)[
  #text(weight: "bold", fill: navy, size: 9.5pt)[#title]
  #v(2pt)
  #set text(size: 9.5pt)
  #body
]

// Helper: diagram node box
#let dbox(title, sub: none, fill-col: tint, stroke-col: navy, w: auto) = box(
  fill: fill-col,
  stroke: 0.8pt + stroke-col,
  inset: (x: 8pt, y: 6pt),
  radius: 3pt,
  width: w,
)[
  #align(center)[
    #text(weight: "bold", size: 9pt, fill: navy)[#title]
    #if sub != none [
      #v(-3pt)
      #text(size: 7.8pt, fill: muted)[#sub]
    ]
  ]
]

// ============================================================================
// TITLE BLOCK
// ============================================================================
#align(center)[
  #text(size: 20pt, weight: "bold", fill: navy)[GAS-DSL]
  #v(2pt)
  #text(size: 12pt, style: "italic", fill: slate)[A Gather-Apply-Scatter EDSL and NVIDIA PTX Compiler for GPU Graph Analytics]
  #v(8pt)
  #text(size: 10pt)[
    Raagam Parmar #h(1.4em) M. Sreenath Karthick #h(1.4em) M. Murali Karthick
  ]
  #v(4pt)
  #text(size: 8.8pt, fill: muted)[Target Architecture: NVIDIA PTX 7.0 (`sm_75`) #h(1em) | #h(1em) Implementation: OCaml 5 / Dune]
  #v(8pt)
  #line(length: 100%, stroke: 1.2pt + navy)
]

#v(4pt)

#callout("Abstract")[
  *GAS-DSL* is a statically-typed domain-specific language embedded in OCaml that compiles Gather-Apply-Scatter (GAS) graph algorithms directly into standalone NVIDIA PTX assembly. By decoupling edge-parallel *Scatter* kernels from vertex-parallel *Apply* kernels over an augmented Compressed Sparse Row (CSR) layout, the compiler eliminates warp divergence on power-law graphs and requires zero CUDA runtime dependencies at compile time.
]

// ============================================================================
// SECTION 1: COMPILER ARCHITECTURE
// ============================================================================
= Compiler Architecture

GAS-DSL translates declarative OCaml graph specifications into PTX through four isolated stages. Each stage has a single responsibility, keeping type safety in the frontend and hardware-specific lowering in the backend.

#figure(
  block(width: 100%, inset: (y: 6pt))[
    #align(center)[
      #grid(
        columns: (auto, auto, auto, auto, auto, auto, auto),
        align: center + horizon,
        column-gutter: 4pt,
        dbox("Edsl", sub: "Phantom 'a expr"),
        text(size: 11pt, fill: slate)[$-->$],
        dbox("GraphIR", sub: "GAS Stages"),
        text(size: 11pt, fill: slate)[$-->$],
        dbox("LowerIR", sub: "SSA + Atomics"),
        text(size: 11pt, fill: slate)[$-->$],
        dbox("PTX", sub: "sm_75 Assembly", fill-col: rgb("#eef2ff")),
      )
    ]
  ],
  caption: [Four-stage compilation pipeline in `lib/` (native Typst vector diagram).],
) <fig:pipeline>

- *Frontend (`Gas_dsl.Edsl`):* Enforces compile-time separation between `float expr` and `int expr`, and between vertex and edge attributes, via phantom types and rank-2 polymorphic readers (`src`, `dst`, `edge`, `self`).
- *High-Level IR (`Gas_dsl.GraphIR`):* Represents scatter/apply stages, deduplicated SoA field schemas, and reduction operators (`Min`, `Max`, `Sum`).
- *Low-Level IR (`Gas_dsl.LowerIR`):* Virtual-register SSA with explicit 64-bit byte-offset addressing, boundary guards, and atomic lowering (including float CAS-loop expansion).
- *Backend (`Gas_dsl.Ptx`):* Emits `.version 7.0`, `.target sm_75`, `.address_size 64` PTX text. Physical register allocation and scheduling are delegated to NVIDIA's `ptxas`.

#figure(
  image("../architecture.png", height: 11.5cm),
  caption: [End-to-end compiler and CUDA Driver API host execution flow (rendered from `docs/architecture.mmd`).],
) <fig:arch-mmd>

// ============================================================================
// SECTION 2: MATHEMATICAL MODEL & MEMORY LAYOUT
// ============================================================================
= Mathematical Model & Memory Layout

Let $G = (V, E)$ be a static directed graph with $|V|$ vertices and $|E|$ edges. Each vertex $v in V$ holds a state tuple $sigma(v)$, and each edge $e = (u, v) in E$ holds optional attributes $omega(e)$.

== Two-Phase GAS Semantics

Every algorithm decomposes into an edge-parallel *Scatter* phase followed by an optional vertex-parallel *Apply* phase:

$
  x_"target" [v] &arrow.l x_"target" [v] plus.o f_"scatter" (sigma(u), sigma(v), omega(e)), && quad forall e = (u, v) in E \
  x_"dest" [v]   &arrow.l f_"apply" (sigma(v)), && quad forall v in V
$

where $plus.o in {min, max, +}$ is executed atomically in global memory.

== Augmented CSR & Structure-of-Arrays (SoA)

Standard CSR stores only `row_offsets` and `dst_indices`, forcing edge-parallel threads to run an $O(log |V|)$ binary search to recover the source vertex $u$. GAS-DSL augments CSR with a flat `src_indices` array of length $|E|$ so thread $t = "ctaid"_x dot "ntid"_x + "tid"_x$ retrieves both endpoints in $O(1)$ time with zero branch divergence:

#figure(
  block(width: 100%, inset: (y: 4pt))[
    #align(center)[
      #grid(
        columns: (auto, 1.2em, auto),
        align: center + horizon,
        // Left: Edge-indexed arrays
        stack(
          spacing: 5pt,
          text(size: 8.5pt, weight: "bold", fill: navy)[Edge Arrays (indexed by $t in [0, |E|)$)],
          table(
            columns: (6.2em, 2.2em, 2.2em, 2.2em, 2.2em),
            align: center,
            inset: 4pt,
            [`src_indices`], [$0$], [$0$], [*$1$*], [$2$],
            [`dst_indices`], [$1$], [$2$], [*$3$*], [$3$],
            [`weights`],     [$4$], [$2$], [*$7$*], [$1$],
          ),
        ),
        text(size: 11pt, fill: slate)[$-->$],
        // Right: Vertex SoA arrays
        stack(
          spacing: 5pt,
          text(size: 8.5pt, weight: "bold", fill: navy)[Vertex SoA Arrays (64-bit `.param .u64`)],
          table(
            columns: (5.2em, 2.5em, 2.5em, 2.5em, 2.5em),
            align: center,
            inset: 4pt,
            [`dist[]`], [$d_0$], [*$d_1$*], [$d_2$], [*$d_3$*],
            [`rank[]`], [$r_0$], [*$r_1$*], [$r_2$], [*$r_3$*],
          ),
        ),
      )
      #v(3pt)
      #text(size: 8.2pt, fill: muted)[Thread $t = 2$ reads $u = "src"[2] = 1$, $v = "dst"[2] = 3$, and computes $"addr"(A, i) = "base"_A + 4 dot i$ via `mul.wide.u32` + `add.u64`.]
    ]
  ],
  caption: [Augmented CSR and Structure-of-Arrays (SoA) memory access pattern for thread $t = 2$.],
) <fig:csr>

// ============================================================================
// SECTION 3: BUILT-IN ALGORITHMS & ATOMIC LOWERING
// ============================================================================
= Built-in Algorithms & Atomic Lowering

GAS-DSL ships with seven benchmark algorithms in `lib/examples/examples.ml`, compiled to `pipeline/ptx/<name>.ptx` by the `gas-dsl` CLI (`bin/main.ml`):

#figure(
  table(
    columns: (1.1fr, 0.55fr, 2.1fr, 1.35fr),
    align: (left, center, left, left),
    [*Algorithm*], [*Type*], [*Mathematical Recurrence*], [*PTX Reduction*],
    [`sssp_u32`], [`u32`], [$d[v] arrow.l min(d[v], d[u] + w(e))$], [`atom.global.min.u32`],
    [`sssp_f32`], [`f32`], [$d[v] arrow.l min(d[v], d[u] + w(e))$], [`atom.global.cas.b32` loop],
    [`pagerank`], [`f32`], [$a[v] += r[u] / "deg"(u)$; #h(0.4em) $r[v] arrow.l 0.15 + 0.85 a[v]$], [`atom.global.add.f32` + Apply],
    [`bfs`], [`u32`], [$"depth"[v] arrow.l min("depth"[v], "depth"[u] + 1)$], [`atom.global.min.u32`],
    [`wcc`], [`u32`], [$"comp"[v] arrow.l min("comp"[v], "comp"[u])$], [`atom.global.min.u32`],
    [`in_degree`], [`u32`], [$"deg"[v] arrow.l "deg"[v] + 1$], [`atom.global.add.u32`],
    [`max_influence`], [`f32`], [$s[v] arrow.l max(s[v], s[u] dot w(e))$], [`atom.global.cas.b32` loop],
  ),
  caption: [Built-in algorithms in `Gas_dsl.Examples.all` and their PTX lowering targets.],
) <fig:algos>

== Lock-Free Compare-and-Swap (CAS) Loop for Float Min/Max

PTX `sm_75` provides native `atom.global.min`/`max` for integers and `atom.global.add.f32` for floats, but lacks native floating-point atomic `min`/`max`. `LowerIR.Helper.expand_cas_loop` automatically lowers `f32` `Min`/`Max` reductions into a lock-free `atom.global.cas.b32` retry loop with an early-exit check:

#grid(
  columns: (1.05fr, 1.25fr),
  column-gutter: 12pt,
  align: horizon,
  // Left: visual control flow
  block(width: 100%)[
    #align(center)[
      #stack(
        spacing: 4pt,
        dbox("1. Load current value", sub: "ld.global.f32 %cur, [%addr]", w: 100%),
        text(size: 9.5pt, fill: slate)[$arrow.b$],
        dbox("2. Early-exit check", sub: "if cur <= new (min), branch to END", fill-col: rgb("#fffbeb"), stroke-col: accent, w: 100%),
        text(size: 9.5pt, fill: slate)[$arrow.b$],
        dbox("3. Atomic CAS on bit-pattern", sub: "atom.global.cas.b32 %old, [%addr], %cur, %new", w: 100%),
        text(size: 9.5pt, fill: slate)[$arrow.b$],
        dbox("4. Verify & Retry", sub: "if old != cur, branch back to step 1", w: 100%),
      )
    ]
  ],
  // Right: emitted PTX
  ```ptx
  mov.b32 %r_new, %f_new;
  $CAS_LOOP_0:
    ld.global.f32 %f_cur, [%rd_addr];
    setp.le.f32 %p_skip, %f_cur, %f_new;
    @%p_skip bra $CAS_END_0;
    mov.b32 %r_cur, %f_cur;
    atom.global.cas.b32 %r_old,
      [%rd_addr], %r_cur, %r_new;
    setp.eq.b32 %p_ok, %r_old, %r_cur;
    @!%p_ok bra $CAS_LOOP_0;
  $CAS_END_0:
  ```,
)

#pagebreak()

// ============================================================================
// SECTION 4: CASE STUDY — PAGERANK EDSL TO PTX
// ============================================================================
= Case Study: PageRank EDSL to PTX

Below is the complete PageRank specification in `Gas_dsl.Edsl` alongside the core instructions emitted for its two decoupled kernels (`pagerank_scatter` and `pagerank_apply`):

#grid(
  columns: (1fr, 1fr),
  column-gutter: 10pt,
  [
    #text(size: 8.8pt, weight: "bold", fill: navy)[OCaml EDSL (`lib/examples/examples.ml`)]
    ```ocaml
    let pagerank =
      let rank = Vertex.f32 "rank" in
      let acc  = Vertex.f32 "rank_accum" in
      let deg  = Vertex.f32 "out_deg" in
      algorithm ~name:"pagerank"
        ~scatter:(scatter ~target:acc ~reduce:Sum
          (fun ~src ~dst:_ ~edge:_ ->
            src.get rank /: src.get deg))
        ~apply:(apply ~dest:rank (fun ~self ->
          float 0.15 +: float 0.85
            *: self.get acc))
        ()
    ```
  ],
  [
    #text(size: 8.8pt, weight: "bold", fill: navy)[Emitted PTX Core (`pipeline/ptx/pagerank.ptx`)]
    ```ptx
    // pagerank_scatter (1 thread per edge)
    ld.global.f32  %f0, [%rd_rank_u];
    ld.global.f32  %f1, [%rd_deg_u];
    div.rn.f32     %f2, %f0, %f1;
    atom.global.add.f32 %f3, [%rd_acc_v], %f2;

    // pagerank_apply (1 thread per vertex)
    ld.global.f32  %f0, [%rd_acc_v];
    mul.f32        %f1, 0f3f59999a, %f0;
    add.f32        %f2, 0f3e19999a, %f1;
    st.global.f32  [%rd_rank_v], %f2;
    ```
  ],
)

// ============================================================================
// SECTION 5: GPU VERIFICATION & PROFILING
// ============================================================================
= GPU Verification & Empirical Profiling

Generated PTX kernels are loaded directly via the CUDA Driver API (`cuModuleLoadData` and `cuLaunchKernel`) in `pipeline/host/*_host.cu` and validated against a sequential CPU golden reference.

On an *NVIDIA L40* (`sm_89`, Bhavani cluster, `job.16252`), `pagerank.ptx` ($|V| = 256$, $|E| = 1024$, 20 iterations) passed golden validation and was profiled with NVIDIA Nsight Systems (`nsys`):

#figure(
  grid(
    columns: (1.35fr, 1fr),
    column-gutter: 14pt,
    align: horizon,
    table(
      columns: (1.5fr, 0.6fr, 0.9fr, 0.9fr),
      align: (left, right, right, right),
      [*Kernel*], [*Calls*], [*Avg*], [*Total*],
      [`pagerank_scatter`], [20], [$1.30 mu s$], [$25.92 mu s$],
      [`pagerank_apply`],   [20], [$1.00 mu s$], [$20.03 mu s$],
    ),
    // Visual bar chart of GPU kernel time share
    block(width: 100%, inset: 4pt)[
      #align(left)[
        #text(size: 8.5pt, weight: "bold", fill: navy)[GPU Kernel Time Breakdown]
        #v(4pt)
        #text(size: 8pt)[`pagerank_scatter` (56.4%)]
        #v(-3pt)
        #box(width: 100%, height: 9pt, fill: tint, stroke: 0.4pt + border, radius: 2pt)[
          #align(left)[#box(width: 56.4%, height: 100%, fill: navy, radius: 2pt)]
        ]
        #v(4pt)
        #text(size: 8pt)[`pagerank_apply` (43.6%)]
        #v(-3pt)
        #box(width: 100%, height: 9pt, fill: tint, stroke: 0.4pt + border, radius: 2pt)[
          #align(left)[#box(width: 43.6%, height: 100%, fill: slate, radius: 2pt)]
        ]
      ]
    ],
  ),
  caption: [NVIDIA L40 `nsys` kernel timing for PageRank ($|V|=256, |E|=1024$, 20 iterations; `cuModuleLoadData`: $804.6 mu s$).],
) <fig:profile>

#callout("Key Observation")[
  For small graphs, PTX JIT loading (`cuModuleLoadData`: $804.6 mu s$) and host launch overhead dominate execution, while each GPU kernel invocation completes in $approx 1.0$--$1.3 mu s$. Because `cuModuleLoadData` is a one-time cost amortized across iterations and edge-parallel threads avoid load imbalance, the architecture scales cleanly to large, skewed graphs.
]
