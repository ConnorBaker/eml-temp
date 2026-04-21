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

}  // namespace backend::gpu
