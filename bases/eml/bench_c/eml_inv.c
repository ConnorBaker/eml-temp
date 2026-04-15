// eml_inv — naive EML tree, K=5
// Tree: (EML (EML (NegInf) (Var 0)) (One))
#include "eml.h"

double eml_inv(double x) { return eml(eml((-INFINITY), x), 1.0); }
