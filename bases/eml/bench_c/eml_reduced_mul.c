// eml_reduced_mul — egglog-reduced form
// Reduction: (Exp (Sub (Log (One)) (Log (Exp (EML (Log (Sub (Log (One)) (Log
// (Var 0)))) (Var 1))))))
#include "eml.h"

double eml_reduced_mul(double x, double y) {
  return exp((log(1.0) - log(exp(eml(log((log(1.0) - log(x))), y)))));
}
