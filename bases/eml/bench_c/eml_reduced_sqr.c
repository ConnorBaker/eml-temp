// eml_reduced_sqr — egglog-reduced form
// Reduction: (Exp (Sub (Log (One)) (Log (Exp (EML (Log (Sub (Log (One)) (Log
// (Var 0)))) (Var 0))))))
#include "eml.h"

double eml_reduced_sqr(double x) {
  return exp((log(1.0) - log(exp(eml(log((log(1.0) - log(x))), x)))));
}
