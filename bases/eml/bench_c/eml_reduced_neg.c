// eml_reduced_neg — egglog-reduced form
// Reduction: (Sub (Log (One)) (Var 0))
#include "eml.h"

double eml_reduced_neg(double x) { return (log(1.0) - x); }
