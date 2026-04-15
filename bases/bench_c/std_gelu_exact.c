#include <math.h>

double std_gelu_exact(double x) { return (x / (1.0 + exp(-x))); }
