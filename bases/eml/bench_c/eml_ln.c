// eml_ln — naive EML tree, K=7
// Tree: (EML (One) (EML (EML (One) (Var 0)) (One)))
#include "eml.h"

double eml_ln(double x) { return eml(1.0, eml(eml(1.0, x), 1.0)); }
