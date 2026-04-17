// eml_mul — naive tree, K=17
// Tree: (EML (EML (NegInf) (EML (EML (EML (One) (EML (EML (One) (EML (NegInf)
// (Var 0))) (One))) (Var 1)) (One))) (One))
#include "eml.h"

double eml_mul(double x, double y) {
  return eml(
      eml((-INFINITY),
          eml(eml(eml(1.0, eml(eml(1.0, eml((-INFINITY), x)), 1.0)), y), 1.0)),
      1.0);
}
