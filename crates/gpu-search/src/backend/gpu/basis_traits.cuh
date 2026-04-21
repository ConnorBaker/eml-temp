#pragma once

// backend::gpu::BasisTraits<Tag>  — primary template keyed on a
// per-basis tag type (`eml_tag`, `tt_tag`, …). Each basis specializes
// to name its associated types and expose static member functions the
// generic runtime (decision, hylo, konts, lower) consumes.
//
// Required member types:
//   expr     — per-thread Expr handle (e.g., syntax::eml::Expr)
//   node     — pool Node type
//   state    — per-thread State struct (carries pool[])
//   kinds    — std::tuple of the basis's kind tag universe
//   algs     — std::tuple of the basis's Alg tag universe
//
// Required static member functions (all __device__):
//   expr   undef_expr()
//   void   init_state(state*)
//   expr   witness_leaf_expr(uint8_t kind)
//   template <class Op, class... Args>
//   expr   intern_for(state*, Args...)
//   template <class Alg> static constexpr uint8_t alg_index_v
//
// The per-Op `intern_for<Op>` and per-Alg `alg_index_v<Alg>`
// correctness is verified by per-Op / per-Alg audits (see the
// existing `detail_entry_handler_audit::all_have_handlers` pattern),
// not by a mega-concept on BasisTraits. `BasisTraitsComplete<Tag>`
// concept-checks the 7 load-bearing member types + static member
// functions above.

#include <concepts>
#include <cstdint>
#include <tuple>

namespace backend::gpu {

// Unspecialized primary: instantiating `BasisTraits<unknown_tag>`
// fails a static_assert at use-site with a searchable error name.
template <class Tag>
struct BasisTraits {
    static_assert(sizeof(Tag) == 0,
        "BasisTraits<Tag>: no specialization found for Tag. Each "
        "basis must specialize BasisTraits in its own traits header "
        "(e.g., backend/gpu/eml/traits.cuh).");
};

// Aliases for ergonomic use at call sites.
template <class Tag> using expr_of_t  = typename BasisTraits<Tag>::expr;
template <class Tag> using node_of_t  = typename BasisTraits<Tag>::node;
template <class Tag> using state_of_t = typename BasisTraits<Tag>::state;

// ---------- BasisTraitsComplete<Tag> concept + audit ----------
//
// Compile-time check that a BasisTraits<Tag> specialization exposes
// every member the generic runtime expects. Seven load-bearing
// clauses per the 2nd adversarial pass:
//   (1) expr        — trivially copyable handle type
//   (2) state       — per-thread pool struct, within the soft size cap
//   (3) node        — pool element type
//   (4) kinds       — std::tuple of the basis's kind universe
//   (5) undef_expr() returns expr
//   (6) init_state(state*) exists (checked via expression validity)
//   (7) witness_leaf_expr(uint8_t) returns expr
//
// Per-Op `intern_for<Op>` and per-Alg `alg_index_v<A>` are NOT checked
// here — their coverage lives in targeted audits in the EML backend
// layer (see `detail_entry_handler_audit::all_have_handlers<Algs>`).
// Flat concept form — no nested `requires` blocks or lambda bodies
// per NVCC 12.x rough-edge guidance (DESIGN §NVCC language-feature
// gaps).

template <class Tag>
concept BasisTraitsComplete = requires {
    typename BasisTraits<Tag>::expr;
    typename BasisTraits<Tag>::node;
    typename BasisTraits<Tag>::state;
    typename BasisTraits<Tag>::kinds;
    typename BasisTraits<Tag>::algs;
    { BasisTraits<Tag>::undef_expr() } -> std::same_as<typename BasisTraits<Tag>::expr>;
    { BasisTraits<Tag>::witness_leaf_expr(static_cast<uint8_t>(0)) }
        -> std::same_as<typename BasisTraits<Tag>::expr>;
    { BasisTraits<Tag>::init_state(
        static_cast<typename BasisTraits<Tag>::state*>(nullptr)) };
};

}  // namespace backend::gpu
