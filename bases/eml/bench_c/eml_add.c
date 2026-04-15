// eml_add — naive EML tree, K=15
// Tree: (EML (EML (One) (EML (EML (One) (Var 0)) (One))) (EML (EML (NegInf)
// (EML (Var 1) (One))) (One)))
#include "eml.h"

double eml_add(double x, double y) {
  return eml(eml(1.0, eml(eml(1.0, x), 1.0)),
             eml(eml((-INFINITY), eml(y, 1.0)), 1.0));
}
