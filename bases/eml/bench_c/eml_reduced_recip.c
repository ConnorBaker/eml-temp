// eml_reduced_recip — egglog-reduced form
// Reduction: (Exp (Sub (Log (One)) (Log (Var 0))))
#include "eml.h"

double eml_reduced_recip(double x) { return exp((log(1.0) - log(x))); }
