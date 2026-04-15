#include <math.h>

double std_gelu_tanh(double x) {
  return (x * 0.5 *
          (1.0 + tanh(sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x))));
}
