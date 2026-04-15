// eml_sub — naive EML tree, K=11
// Tree: (EML (EML (One) (EML (EML (One) (Var 0)) (One))) (EML (Var 1) (One)))
#include "eml.h"

double eml_sub(double x, double y) {
  return eml(eml(1.0, eml(eml(1.0, x), 1.0)), eml(y, 1.0));
}
