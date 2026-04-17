// eml_div — naive tree, K=17
// Tree: (EML (EML (EML (One) (EML (EML (One) (EML (One) (Var 1))) (One))) (EML
// (EML (One) (Var 0)) (One))) (One))
#include "eml.h"

double eml_div(double x, double y) {
  return eml(
      eml(eml(1.0, eml(eml(1.0, eml(1.0, y)), 1.0)), eml(eml(1.0, x), 1.0)),
      1.0);
}
