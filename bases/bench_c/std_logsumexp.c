#include <math.h>

double std_logsumexp(double x, double y) { return log(exp(x) + exp(y)); }
