#include <math.h>

double std_logsumexp_stable(double x, double y) {
  return fmax(x, y) + log(exp(x - fmax(x, y)) + exp(y - fmax(x, y)));
}
