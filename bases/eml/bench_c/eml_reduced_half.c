// eml_reduced_half — egglog-reduced form
// Reduction: (Exp (EML (Log (Log (One))) (EML (Sub (Log (One)) (Log (Var 0)))
// (Exp (Sub (Log (One)) (Log (Exp (Exp (Sub (Log (One)) (Log (Var 0)))))))))))
#include "eml.h"

double eml_reduced_half(double x) {
  return exp(eml(log(log(1.0)),
                 eml((log(1.0) - log(x)),
                     exp((log(1.0) - log(exp(exp((log(1.0) - log(x))))))))));
}
