// eml_reduced_add — egglog-reduced form
// Reduction: (Sub (Var 0) (Sub (Log (One)) (Var 1)))
#include "eml.h"

double eml_reduced_add(double x, double y) { return (x - (log(1.0) - y)); }
