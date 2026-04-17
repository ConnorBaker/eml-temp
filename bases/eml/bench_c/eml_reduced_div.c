// eml_reduced_div — egglog-reduced form
// Reduction: (Exp (EML (Log (EML (One) (Var 1))) (Exp (EML (One) (Var 0)))))
#include "eml.h"

double eml_reduced_div(double x, double y) {
  return exp(eml(log(eml(1.0, y)), exp(eml(1.0, x))));
}
