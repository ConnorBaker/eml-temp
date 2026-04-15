// eml_neg — naive EML tree, K=5
// Tree: (EML (NegInf) (EML (Var 0) (One)))
#include "eml.h"

double eml_neg(double x) { return eml((-INFINITY), eml(x, 1.0)); }
