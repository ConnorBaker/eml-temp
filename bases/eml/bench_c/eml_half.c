// eml_half — naive tree, K=19
// Tree: (EML (EML (NegInf) (EML (EML (NegInf) (Var 0)) (EML (EML (NegInf) (EML
// (EML (EML (NegInf) (Var 0)) (One)) (One))) (One)))) (One))
#include "eml.h"

double eml_half(double x) {
  return eml(
      eml((-INFINITY),
          eml(eml((-INFINITY), x),
              eml(eml((-INFINITY), eml(eml(eml((-INFINITY), x), 1.0), 1.0)),
                  1.0))),
      1.0);
}
