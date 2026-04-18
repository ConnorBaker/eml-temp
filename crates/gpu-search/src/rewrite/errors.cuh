#pragma once

// rewrite::errors  — named error types surfaced by the library's audits.
// Each error is a template whose class name is searchable in instantiation
// traces and whose template arguments spell out the failing context.

namespace rewrite::errors {

template <class Op, class Rule, class MissingShape>
struct BackendDoesNotSupportShape {
    static_assert(sizeof(MissingShape) == 0,
        "BACKEND COVERAGE ERROR: this backend is missing a Lower "
        "specialization. See Op, Rule, and MissingShape in the trace.");
};

template <class Op, class RuleA, class RuleB>
struct ConflictingRules {
    static_assert(sizeof(RuleA) == 0,
        "RULE CONFLICT ERROR: two rules in the same program have "
        "equivalent normalized matches with overlapping scopes but "
        "different classifications.");
};

template <class Op>
struct MissingProgramFor {
    static_assert(sizeof(Op) == 0,
        "THEORY EXHAUSTIVENESS ERROR: the signature declares this "
        "operator but the theory lacks a ProgramFor<Op> specialization.");
};

template <class Op, class Program>
struct TerminalNotLast {
    static_assert(sizeof(Program) == 0,
        "PROGRAM STRUCTURE ERROR: Terminal<Op> must be the last "
        "element of the outermost Seq, and appear exactly once.");
};

template <class Theory>
struct NegationEncodingInverseLawMissing {
    static_assert(sizeof(Theory) == 0,
        "NEGATION ENCODING ERROR: the theory declares a "
        "NegationEncoding but the inverse law rule is not present.");
};

template <class Rule, class Expected, class Actual>
struct MeasureMismatch {
    static_assert(sizeof(Rule) == 0,
        "MEASURE CONSISTENCY ERROR: classification-implied reduction "
        "measure disagrees with the actual node-count delta.");
};

template <class Theory, class Op, class Side>
struct MissingIdentity {
    static_assert(sizeof(Theory) == 0,
        "COMMUTATIVE MONOID ERROR: identity rule is missing on this "
        "side for this operator.");
};

template <class Theory, class Op>
struct MissingInverseCancel {
    static_assert(sizeof(Theory) == 0,
        "ABELIAN GROUP ERROR: inverse-cancellation rule is missing.");
};

template <class Theory, class Op, class Seed>
struct IdentityAbsorberCollision {
    static_assert(sizeof(Theory) == 0,
        "STRUCTURAL ERROR: the identity seed equals the absorber seed "
        "for this operator.");
};

template <class Outer, class Inner, class Wrap>
struct CircularHomomorphism {
    static_assert(sizeof(Outer) == 0,
        "HOMOMORPHISM CIRCULARITY ERROR: an Inward and an Outward "
        "homomorphism rule both exist for the same (Outer, Inner, Wrap).");
};

template <class Prim, class Property>
struct ComputePrimitiveMalformed {
    static_assert(sizeof(Prim) == 0,
        "COMPUTE PRIMITIVE ERROR: a declared property is structurally "
        "incompatible with the primitive's input_kinds / output_kind.");
};

template <class Prim, class TestCase>
struct ComputeTestVectorFailed {
    static_assert(sizeof(Prim) == 0,
        "COMPUTE TEST ERROR: the primitive's `apply` returned a value "
        "that disagrees with the declared property for this test vector. "
        "See Prim and TestCase in the trace for specifics.");
};

template <class Plan1, class Plan2>
struct DuplicatePlansInSupportedShapes {
    static_assert(sizeof(Plan1) == 0,
        "PLAN DUPLICATION ERROR: SupportedShapes contains two CallTree "
        "entries whose Plans are structurally identical.");
};

}  // namespace rewrite::errors
