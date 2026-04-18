#pragma once

// rewrite::encoding  — theory-level encoding declarations.
// `Negation<Form, InverseOp>` says: "in this basis, negation is encoded
// as `Form` and its inverse law uses `InverseOp`." The audit layer's
// `NegationEncodingConsistent` consults this declaration.

namespace rewrite::encoding {

template <class Form, class InverseOp>
struct Negation {
    using form       = Form;
    using inverse_op = InverseOp;
};

}  // namespace rewrite::encoding
