// eml.h — The EML primitive only.
#pragma once
#include <math.h>

// eml(a, b) = exp(a) - ln(b)
static inline double eml(double a, double b) { return exp(a) - log(b); }
