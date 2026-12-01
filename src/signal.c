/* Copyright (C) 2026 Leonardo de Oliveira Martins
 * SPDX-License-Identifier: MIT */
#include "itauba/signal.h"
#include "internal.h"

static double coordinate(const double *axis, size_t i) { return axis ? axis[i] : (double)i; }

/* Interpolation fraction without assuming long double has a wider exponent
   range than double (it need not on every C implementation). */
static long double axis_fraction(double value, double left, double right)
{
  long double numerator = (long double)value-left, denominator = (long double)right-left;
  /* Use the scaled path whenever the double span overflows, even on machines
     with wider long double, so this path is exercised by ordinary tests. */
  double narrow_numerator = value-left, narrow_denominator = right-left;
  if (isfinite(narrow_numerator) && isfinite(narrow_denominator)) return numerator/denominator;
  double scale = fmax(fabs(left),fmax(fabs(right),fabs(value)));
  long double a = (long double)left/scale, b = (long double)right/scale, v = (long double)value/scale;
  return (v-a)/(b-a);
}

ita_status ita_normalise_into(const double *x, size_t rows, size_t cols,
                             ita_normalisation method, const double *axis, double *out)
{
  if (!out || !ita_valid(x, rows, cols) || method < ITA_NORM_AREA || method > ITA_NORM_ZSCORE)
    return ITA_INVALID;
  if (method == ITA_NORM_AREA && (cols < 2 || !ita_axis(axis, cols))) return ITA_INVALID;
  for (size_t i = 0; i < rows; ++i) {
    const double *v = x + i * cols;
    double *z = out + i * cols, offset = 0, scale = 0;
    long double sum = 0;
    if (method == ITA_NORM_RANGE || method == ITA_NORM_ZERO) {
      offset = v[0];
      for (size_t j = 1; j < cols; ++j) if (v[j] < offset) offset = v[j];
    }
    if (method == ITA_NORM_ZSCORE) {
      for (size_t j = 0; j < cols; ++j) sum += v[j];
      offset = (double)(sum / cols);
    }
    for (size_t j = 0; j < cols; ++j) z[j] = v[j] - offset;
    switch (method) {
      case ITA_NORM_ZERO: scale = 1; break;
      case ITA_NORM_RANGE:
        for (size_t j = 0; j < cols; ++j) scale = fmax(scale, z[j]);
        break;
      case ITA_NORM_VECTOR:
        for (size_t j = 0; j < cols; ++j) scale = hypot(scale, z[j]);
        break;
      case ITA_NORM_ZSCORE:
        for (size_t j = 0; j < cols; ++j) scale = hypot(scale, z[j]);
        scale /= sqrt((double)cols);
        break;
      case ITA_NORM_AREA:
        sum = 0;
        for (size_t j = 1; j < cols; ++j)
          sum += ((long double)z[j-1] + z[j]) * ((long double)axis[j] - axis[j-1]) / 2;
        scale = (double)sum;
        break;
      default:
        sum = 0;
        for (size_t j = 0; j < cols; ++j) sum += z[j];
        scale = (double)(method == ITA_NORM_MEAN ? sum / cols : sum);
    }
    if (!isfinite(scale)) return ITA_NUMERIC;
    if (scale == 0) {
      for (size_t j = 0; j < cols; ++j) if (z[j] != 0) return ITA_NUMERIC;
    }
    else for (size_t j = 0; j < cols; ++j) {
      z[j] /= scale;
      if (!isfinite(z[j])) return ITA_NUMERIC;
    }
  }
  return ITA_OK;
}

ita_status ita_normalise(const double *x, size_t rows, size_t cols,
                        ita_normalisation method, const double *axis, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new(rows, cols, &z);
  if (status == ITA_OK) status = ita_normalise_into(x, rows, cols, method, axis, z->data);
  if (status != ITA_OK) { ita_matrix_free(z); return status; }
  *out = z;
  return ITA_OK;
}

ita_status ita_resample(const double *x, size_t rows, size_t cols, const double *axis,
                       const double *new_axis, size_t new_cols, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x, rows, cols) || cols < 2 || new_cols < 1 || !ita_axis(axis, cols) ||
      !ita_axis(new_axis, new_cols) || new_axis[0] < axis[0] || new_axis[new_cols-1] > axis[cols-1])
    return ITA_INVALID;
  ita_status status = ita_matrix_new(rows, new_cols, out);
  if (status != ITA_OK) return status;
  size_t left = 0;
  for (size_t j = 0; j < new_cols; ++j) {
    while (left + 2 < cols && axis[left+1] < new_axis[j]) ++left;
    long double f = axis_fraction(new_axis[j],axis[left],axis[left+1]);
    for (size_t i = 0; i < rows; ++i)
      (*out)->data[i*new_cols+j] = (double)((1-f)*x[i*cols+left] + f*x[i*cols+left+1]);
  }
  if (!ita_valid((*out)->data, rows, new_cols)) {
    ita_matrix_free(*out); *out = NULL; return ITA_NUMERIC;
  }
  return ITA_OK;
}

ita_status ita_difference(const double *x, size_t rows, size_t cols, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (cols < 2 || !ita_valid(x, rows, cols)) return ITA_INVALID;
  ita_status status = ita_matrix_new(rows, cols-1, out);
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j + 1 < cols; ++j)
      (*out)->data[i*(cols-1)+j] = x[i*cols+j+1]-x[i*cols+j];
  if (!ita_valid((*out)->data, rows, cols-1)) {
    ita_matrix_free(*out); *out = NULL; return ITA_NUMERIC;
  }
  return ITA_OK;
}

ita_status ita_savgol(const double *x, size_t rows, size_t cols, const double *axis,
                     size_t window, size_t order, size_t derivative, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x, rows, cols) || !ita_axis(axis, cols) || window < 3 || !(window % 2) ||
      window > cols || order >= window || derivative > order) return ITA_INVALID;
  double delta = axis[1]-axis[0];
  if (!isfinite(delta)) return ITA_NUMERIC;
  for (size_t j = 2; j < cols; ++j)
    if (fabs((axis[j]-axis[j-1])-delta) > 1e-7*fabs(delta)) return ITA_INVALID;
  if (!ita_product(window, order+1, sizeof(double))) return ITA_OVERFLOW;
  double *design = malloc(window*(order+1)*sizeof(double));
  double *beta = malloc((order+1)*sizeof(double));
  if (!design || !beta) { free(design); free(beta); return ITA_ALLOC; }
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new(rows, cols, &z);
  double unit = (double)(window/2), multiplier = 1;
  for (size_t d = 1; d <= derivative; ++d) multiplier *= d/(unit*delta);
  for (size_t j = 0; status == ITA_OK && j < cols; ++j) {
    size_t start = j < window/2 ? 0 : j-window/2;
    if (start > cols-window) start = cols-window;
    for (size_t r = 0; r < window; ++r) {
      double v = ((double)(start+r)-(double)j)/unit, power = 1;
      for (size_t p = 0; p <= order; ++p) { design[r*(order+1)+p] = power; power *= v; }
    }
    for (size_t i = 0; status == ITA_OK && i < rows; ++i) {
      status = ita_lstsq(design, window, order+1, x+i*cols+start, beta);
      if (status == ITA_OK) {
        z->data[i*cols+j] = beta[derivative]*multiplier;
        if (!isfinite(z->data[i*cols+j])) status = ITA_NUMERIC;
      }
    }
  }
  free(design); free(beta);
  if (status != ITA_OK) { ita_matrix_free(z); return status; }
  *out = z;
  return ITA_OK;
}

ita_baseline_options ita_baseline_default(void)
{
  ita_baseline_options options = { ITA_BASELINE_ASLS, 1e5, .01, 3, 51, {100, 0, 1e-8} };
  return options;
}

static double asls_objective(const double *x, const double *b, size_t n, double lambda, double p)
{
  long double objective = 0;
  for (size_t j = 0; j < n; ++j) {
    long double r = (long double)x[j]-b[j];
    objective += (r > 0 ? p : 1-p)*r*r;
    if (j >= 2) {
      long double d = (long double)b[j]-2*(long double)b[j-1]+b[j-2];
      objective += lambda*d*d;
    }
  }
  return (double)objective;
}

/* Symmetric positive-definite band-two LDL' solve, five work vectors. */
static ita_status asls_row(const double *x, size_t n, const ita_baseline_options *o,
                           double *b, ita_report *report)
{
  if (!ita_product(n, 7, sizeof(double))) return ITA_OVERFLOW;
  double *work = calloc(n*7, sizeof(double));
  if (!work) return ITA_ALLOC;
  double *weights = work, *diag = work+n, *one = work+2*n, *two = work+3*n;
  double *rhs = work+4*n, *previous = work+5*n, *rough = work+6*n;
  for (size_t j = 0; j < n; ++j) { weights[j] = 1; b[j] = x[j]; }
  double old = INFINITY;
  ita_status status = ITA_CONVERGENCE;
  *report = (ita_report){ ITA_STOP_LIMIT, 0, INFINITY };
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    memcpy(previous, b, n*sizeof(double));
    memset(one, 0, n*sizeof(double)); memset(two, 0, n*sizeof(double));
    for (size_t j = 0; j < n; ++j) { diag[j] = weights[j]; rhs[j] = weights[j]*x[j]; }
    for (size_t j = 0; j + 2 < n; ++j) {
      diag[j] += o->lambda; diag[j+1] += 4*o->lambda; diag[j+2] += o->lambda;
      one[j+1] -= 2*o->lambda; one[j+2] -= 2*o->lambda; two[j+2] += o->lambda;
    }
    for (size_t j = 0; j < n; ++j) {
      if (j >= 2) two[j] /= diag[j-2];
      if (j >= 1) one[j] = (one[j]-(j >= 2 ? two[j]*diag[j-2]*one[j-1] : 0))/diag[j-1];
      if (j >= 1) diag[j] -= one[j]*one[j]*diag[j-1];
      if (j >= 2) diag[j] -= two[j]*two[j]*diag[j-2];
      if (!(diag[j] > 0) || !isfinite(diag[j])) { status = ITA_NUMERIC; break; }
      rough[j] = rhs[j]-(j >= 1 ? one[j]*rough[j-1] : 0)-(j >= 2 ? two[j]*rough[j-2] : 0);
    }
    if (status == ITA_NUMERIC) { report->reason = ITA_STOP_NUMERIC; break; }
    for (size_t j = 0; j < n; ++j) b[j] = rough[j]/diag[j];
    for (size_t j = n; j-- > 0;) {
      if (j + 1 < n) b[j] -= one[j+1]*b[j+1];
      if (j + 2 < n) b[j] -= two[j+2]*b[j+2];
    }
    double objective = asls_objective(x,b,n,o->lambda,o->asymmetry), change = 0, norm = 0;
    for (size_t j = 0; j < n; ++j) {
      change = fmax(change, fabs(b[j]-previous[j])); norm = fmax(norm, fabs(previous[j]));
      weights[j] = x[j] > b[j] ? o->asymmetry : 1-o->asymmetry;
    }
    report->iterations = iter+1; report->objective = objective;
    if (!isfinite(objective)) { status = ITA_NUMERIC; report->reason = ITA_STOP_NUMERIC; break; }
    if (iter && objective > old+1e-8*fmax(1,old)) {
      status = ITA_INCREASE; report->reason = ITA_STOP_INCREASE; break;
    }
    if (o->control.abs_tol > 0 && objective <= o->control.abs_tol) {
      status = ITA_OK; report->reason = ITA_STOP_ABSOLUTE; break;
    }
    if (o->control.rel_tol > 0 && iter && change <= o->control.rel_tol*fmax(norm, DBL_MIN)) {
      status = ITA_OK; report->reason = ITA_STOP_RELATIVE; break;
    }
    old = objective;
  }
  free(work);
  return status;
}

static ita_status polynomial_row(const double *x, size_t n, const double *axis,
                                 const ita_baseline_options *o, double *b, ita_report *report)
{
  size_t p = o->order+1;
  if (!ita_product(n,p,sizeof(double))) return ITA_OVERFLOW;
  double *design = malloc(n*p*sizeof(double)), *target = malloc(n*sizeof(double));
  double *beta = malloc(p*sizeof(double)), *previous = calloc(n,sizeof(double));
  if (!design || !target || !beta || !previous) {
    free(design); free(target); free(beta); free(previous); return ITA_ALLOC;
  }
  for (size_t j = 0; j < n; ++j) {
    double t = (double)(2*axis_fraction(coordinate(axis,j),coordinate(axis,0),coordinate(axis,n-1))-1), power = 1;
    for (size_t k = 0; k < p; ++k) { design[j*p+k] = power; power *= t; }
  }
  memcpy(target,x,n*sizeof(double));
  *report = (ita_report){ ITA_STOP_LIMIT, 0, INFINITY };
  ita_status status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < o->control.max_iter; ++iter) {
    status = ita_lstsq(design,n,p,target,beta);
    if (status != ITA_OK) { report->reason = ITA_STOP_NUMERIC; break; }
    double change = 0, norm = 0, rss = 0;
    for (size_t j = 0; j < n; ++j) {
      b[j] = ita_dot(design+j*p,beta,p);
      change = fmax(change,fabs(b[j]-previous[j])); norm = fmax(norm,fabs(previous[j]));
      double r = x[j]-b[j]; rss += r*r;
      target[j] = fmin(x[j],b[j]); previous[j] = b[j];
    }
    report->iterations = iter+1; report->objective = rss;
    if (!isfinite(rss)) { status = ITA_NUMERIC; report->reason = ITA_STOP_NUMERIC; break; }
    if (o->control.abs_tol > 0 && change <= o->control.abs_tol) {
      report->reason = ITA_STOP_ABSOLUTE; break;
    }
    if (iter && o->control.rel_tol > 0 && change <= o->control.rel_tol*fmax(norm,DBL_MIN)) {
      report->reason = ITA_STOP_RELATIVE; break;
    }
    status = ITA_CONVERGENCE;
  }
  free(design); free(target); free(beta); free(previous);
  return status;
}

static ita_status direct_baseline(const double *x, size_t n, const double *axis,
                                  const ita_baseline_options *o, double *b)
{
  if (o->method == ITA_BASELINE_RUBBERBAND) {
    size_t *hull = malloc(n*sizeof(size_t)), count = 0;
    if (!hull) return ITA_ALLOC;
    for (size_t j = 0; j < n; ++j) {
      while (count >= 2) {
        size_t a = hull[count-2], c = hull[count-1];
        long double f = axis_fraction(coordinate(axis,c),coordinate(axis,a),coordinate(axis,j));
        long double line = (1-f)*x[a]+f*x[j];
        if (!isfinite(line)) { free(hull); return ITA_NUMERIC; }
        /* This comparison has the same sign as the orientation determinant,
           without multiplying potentially enormous coordinate differences. */
        if (line > x[c]) break;
        --count;
      }
      hull[count++] = j;
    }
    for (size_t h = 1; h < count; ++h) {
      size_t left = hull[h-1], right = hull[h];
      for (size_t j = left; j <= right; ++j) {
        long double f = axis_fraction(coordinate(axis,j),coordinate(axis,left),coordinate(axis,right));
        b[j] = (double)((1-f)*x[left]+f*x[right]);
      }
    }
    free(hull);
  }
  else {
    double *eroded = malloc(n*sizeof(double));
    if (!eroded) return ITA_ALLOC;
    size_t radius = o->window/2;
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j-radius : 0, stop = radius < n-1-j ? j+radius : n-1;
      eroded[j] = x[start];
      for (size_t k = start+1; k <= stop; ++k) eroded[j] = fmin(eroded[j],x[k]);
    }
    for (size_t j = 0; j < n; ++j) {
      size_t start = j > radius ? j-radius : 0, stop = radius < n-1-j ? j+radius : n-1;
      b[j] = eroded[start];
      for (size_t k = start+1; k <= stop; ++k) b[j] = fmax(b[j],eroded[k]);
    }
    free(eroded);
  }
  return ITA_OK;
}

ita_status ita_baseline(const double *x, size_t rows, size_t cols, const double *axis,
                        const ita_baseline_options *options, ita_matrix **out, ita_report *reports)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_baseline_options defaults = ita_baseline_default();
  const ita_baseline_options *o = options ? options : &defaults;
  if (cols < 3 || !ita_valid(x,rows,cols) || (axis && !ita_axis(axis,cols)) ||
      o->method < ITA_BASELINE_ASLS || o->method > ITA_BASELINE_OPENING) return ITA_INVALID;
  if ((o->method == ITA_BASELINE_ASLS || o->method == ITA_BASELINE_POLYNOMIAL) &&
      !ita_control_valid(&o->control)) return ITA_INVALID;
  if (o->method == ITA_BASELINE_ASLS && (!(o->lambda > 0) || !isfinite(o->lambda) ||
      !(o->asymmetry > 0 && o->asymmetry < 1))) return ITA_INVALID;
  if (o->method == ITA_BASELINE_POLYNOMIAL && o->order >= cols) return ITA_INVALID;
  if (o->method == ITA_BASELINE_OPENING && (o->window < 3 || !(o->window%2) || o->window > cols))
    return ITA_INVALID;
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new(rows,cols,&z), overall = ITA_OK;
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < rows; ++i) {
    ita_report report = { ITA_STOP_DIRECT, 0, 0 };
    if (o->method == ITA_BASELINE_ASLS) status = asls_row(x+i*cols,cols,o,z->data+i*cols,&report);
    else if (o->method == ITA_BASELINE_POLYNOMIAL)
      status = polynomial_row(x+i*cols,cols,axis,o,z->data+i*cols,&report);
    else {
      status = direct_baseline(x+i*cols,cols,axis,o,z->data+i*cols);
      for (size_t j = 0; j < cols; ++j) {
        double r = x[i*cols+j]-z->data[i*cols+j]; report.objective += r*r;
      }
      if (!isfinite(report.objective)) { status = ITA_NUMERIC; report.reason = ITA_STOP_NUMERIC; }
    }
    if (reports) reports[i] = report;
    if (status == ITA_INCREASE) overall = status;
    else if (status == ITA_CONVERGENCE) {
      if (overall == ITA_OK) overall = status;
    }
    else if (status != ITA_OK) { ita_matrix_free(z); return status; }
  }
  if (!ita_valid(z->data,rows,cols)) { ita_matrix_free(z); return ITA_NUMERIC; }
  *out = z;
  return overall;
}

ita_status ita_baseline_correct(const double *x, size_t rows, size_t cols, const double *axis,
                                const ita_baseline_options *options, ita_matrix **out, ita_report *reports)
{
  ita_status status = ita_baseline(x,rows,cols,axis,options,out,reports);
  if ((status == ITA_OK || status == ITA_CONVERGENCE || status == ITA_INCREASE) && out && *out)
    for (size_t j = 0; j < rows*cols; ++j) (*out)->data[j] = x[j]-(*out)->data[j];
  if (out && *out && !ita_valid((*out)->data,rows,cols)) {
    ita_matrix_free(*out); *out = NULL; return ITA_NUMERIC;
  }
  return status;
}

ita_status ita_despike(const double *x, size_t rows, size_t cols, const double *axis,
                       size_t window, size_t max_width, double threshold,
                       ita_matrix **out, unsigned char **mask)
{
  if (!out || !mask) return ITA_INVALID;
  *out = NULL; *mask = NULL;
  if (!ita_valid(x,rows,cols) || (axis && !ita_axis(axis,cols)) || window < 3 || !(window%2) ||
      window > cols || !max_width || max_width >= window || !(threshold > 0) || !isfinite(threshold))
    return ITA_INVALID;
  double *scratch = malloc(cols*sizeof(double));
  unsigned char *flags = calloc(rows*cols,1), *candidate = calloc(cols,1);
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_copy(x,rows,cols,&z);
  if (!scratch || !flags || !candidate || status != ITA_OK) {
    free(scratch); free(flags); free(candidate); ita_matrix_free(z);
    return status == ITA_OK ? ITA_ALLOC : status;
  }
  for (size_t i = 0; i < rows; ++i) {
    const double *v = x+i*cols;
    double amplitude = 1;
    for (size_t j = 0; j < cols; ++j) amplitude = fmax(amplitude,fabs(v[j]));
    for (size_t j = 0; j+1 < cols; ++j) scratch[j] = v[j+1]-v[j];
    if (!ita_valid(scratch,1,cols-1)) { status = ITA_NUMERIC; break; }
    double centre = ita_quantile(scratch,cols-1,.5);
    for (size_t j = 0; j+1 < cols; ++j) scratch[j] = fabs(v[j+1]-v[j]-centre);
    if (!ita_valid(scratch,1,cols-1)) { status = ITA_NUMERIC; break; }
    double scale = fmax(1.4826*ita_quantile(scratch,cols-1,.5)/sqrt(2),1e-10*amplitude);
    if (!isfinite(scale)) { status = ITA_NUMERIC; break; }
    for (size_t j = 0; j < cols; ++j) {
      for (size_t h = 0; h < window; ++h) {
        size_t index;
        if (h < window/2 && j < window/2-h) index = 0;
        else {
          index = h < window/2 ? j-(window/2-h) : j+(h-window/2);
          if (index >= cols) index = cols-1;
        }
        scratch[h] = v[index];
      }
      candidate[j] = (long double)v[j]-ita_quantile(scratch,window,.5) > (long double)threshold*scale;
    }
    size_t j = 0;
    while (j < cols) {
      if (!candidate[j]) { ++j; continue; }
      size_t start = j;
      while (j < cols && candidate[j]) ++j;
      if (start && j < cols && j-start <= max_width)
        for (size_t h = start; h < j; ++h) {
          long double f = axis_fraction(coordinate(axis,h),coordinate(axis,start-1),coordinate(axis,j));
          z->data[i*cols+h] = (double)((1-f)*v[start-1]+f*v[j]); flags[i*cols+h] = 1;
        }
    }
  }
  free(scratch); free(candidate);
  if (status != ITA_OK) { ita_matrix_free(z); free(flags); return status; }
  *out = z; *mask = flags;
  if (!ita_valid(z->data,rows,cols)) {
    ita_matrix_free(z); free(flags); *out = NULL; *mask = NULL; return ITA_NUMERIC;
  }
  return ITA_OK;
}

ita_status ita_subtract_percentile(const double *x, size_t rows, size_t cols,
                                  double q, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x,rows,cols) || !isfinite(q) || q < 0 || q > 1) return ITA_INVALID;
  double *scratch = malloc(rows*sizeof(double));
  if (!scratch) return ITA_ALLOC;
  ita_status status = ita_matrix_new(rows,cols,out);
  if (status == ITA_OK) for (size_t j = 0; j < cols; ++j) {
    for (size_t i = 0; i < rows; ++i) scratch[i] = x[i*cols+j];
    double level = ita_quantile(scratch,rows,q);
    for (size_t i = 0; i < rows; ++i) (*out)->data[i*cols+j] = x[i*cols+j]-level;
  }
  free(scratch);
  if (status == ITA_OK && !ita_valid((*out)->data,rows,cols)) {
    ita_matrix_free(*out); *out = NULL; return ITA_NUMERIC;
  }
  return status;
}

ita_status ita_emsc(const double *x, size_t rows, size_t cols, const double *axis,
                    const double *reference, size_t order, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x,rows,cols) || cols < 2 || (axis && !ita_axis(axis,cols)) || order >= cols-1 ||
      (reference && !ita_valid(reference,1,cols))) return ITA_INVALID;
  size_t p = order+2;
  if (!ita_product(cols,p,sizeof(double))) return ITA_OVERFLOW;
  double *design = malloc(cols*p*sizeof(double)), *beta = malloc(p*sizeof(double));
  if (!design || !beta) { free(design); free(beta); return ITA_ALLOC; }
  for (size_t j = 0; j < cols; ++j) {
    long double mean = 0;
    if (!reference) for (size_t i = 0; i < rows; ++i) mean += x[i*cols+j]/(long double)rows;
    design[j*p] = reference ? reference[j] : (double)mean;
    double t = (double)(2*axis_fraction(coordinate(axis,j),coordinate(axis,0),coordinate(axis,cols-1))-1), power = 1;
    for (size_t h = 1; h < p; ++h) { design[j*p+h] = power; power *= t; }
  }
  ita_matrix *z = NULL;
  ita_status status = ita_matrix_new(rows,cols,&z);
  for (size_t i = 0; status == ITA_OK && i < rows; ++i) {
    status = ita_lstsq(design,cols,p,x+i*cols,beta);
    if (status != ITA_OK) break;
    if (fabs(beta[0]) <= 64*DBL_EPSILON) { status = ITA_NUMERIC; break; }
    for (size_t j = 0; j < cols; ++j) {
      double additive = ita_dot(design+j*p+1,beta+1,p-1);
      z->data[i*cols+j] = (x[i*cols+j]-additive)/beta[0];
    }
  }
  free(design); free(beta);
  if (status == ITA_OK && !ita_valid(z->data,rows,cols)) status = ITA_NUMERIC;
  if (status != ITA_OK) { ita_matrix_free(z); return status; }
  *out = z;
  return ITA_OK;
}

void ita_polish_free(ita_polish *result)
{
  if (result) {
    ita_matrix_free(result->residual); free(result->row_effects); free(result->column_effects); free(result);
  }
}

ita_status ita_median_polish(const double *x, size_t rows, size_t cols,
                            const ita_control *control, ita_polish **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  ita_control defaults = ita_control_default();
  const ita_control *c = control ? control : &defaults;
  if (!ita_valid(x,rows,cols) || !ita_control_valid(c)) return ITA_INVALID;
  ita_polish *z = calloc(1,sizeof(*z));
  if (!z) return ITA_ALLOC;
  ita_status status = ita_matrix_copy(x,rows,cols,&z->residual);
  z->row_effects = calloc(rows,sizeof(double)); z->column_effects = calloc(cols,sizeof(double));
  double *scratch = malloc((rows > cols ? rows : cols)*sizeof(double));
  if (status != ITA_OK || !z->row_effects || !z->column_effects || !scratch) {
    ita_polish_free(z); free(scratch); return status == ITA_OK ? ITA_ALLOC : status;
  }
  z->report = (ita_report){ ITA_STOP_LIMIT, 0, INFINITY };
  double old = INFINITY;
  status = ITA_CONVERGENCE;
  for (size_t iter = 0; iter < c->max_iter; ++iter) {
    double movement = 0, objective = 0;
    for (size_t i = 0; i < rows; ++i) {
      memcpy(scratch,z->residual->data+i*cols,cols*sizeof(double));
      double median = ita_quantile(scratch,cols,.5);
      z->row_effects[i] += median; movement = fmax(movement,fabs(median));
      for (size_t j = 0; j < cols; ++j) z->residual->data[i*cols+j] -= median;
    }
    for (size_t j = 0; j < cols; ++j) {
      for (size_t i = 0; i < rows; ++i) scratch[i] = z->residual->data[i*cols+j];
      double median = ita_quantile(scratch,rows,.5);
      z->column_effects[j] += median; movement = fmax(movement,fabs(median));
      for (size_t i = 0; i < rows; ++i) z->residual->data[i*cols+j] -= median;
    }
    for (size_t j = 0; j < rows*cols; ++j) objective += fabs(z->residual->data[j]);
    z->report.iterations = iter+1; z->report.objective = objective;
    if (!isfinite(objective)) { status = ITA_NUMERIC; z->report.reason = ITA_STOP_NUMERIC; break; }
    if (iter && objective > old+1e-10*fmax(1,old)) { status = ITA_INCREASE; z->report.reason = ITA_STOP_INCREASE; break; }
    if (c->abs_tol > 0 && movement <= c->abs_tol) { status = ITA_OK; z->report.reason = ITA_STOP_ABSOLUTE; break; }
    if (c->rel_tol > 0 && iter && old >= objective && old-objective <= c->rel_tol*fmax(old,DBL_MIN)) {
      status = ITA_OK; z->report.reason = ITA_STOP_RELATIVE; break;
    }
    old = objective;
  }
  free(scratch);
  if (!ita_valid(z->row_effects,1,rows) || !ita_valid(z->column_effects,1,cols) ||
      !ita_valid(z->residual->data,rows,cols)) {
    status = ITA_NUMERIC; z->report.reason = ITA_STOP_NUMERIC;
  }
  if (status == ITA_NUMERIC) { ita_polish_free(z); return status; }
  *out = z;
  return status;
}

ita_status ita_local_background(const double *x, size_t rows, size_t cols,
                                const size_t *neighbours, const double *weights,
                                size_t k, double strength, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x,rows,cols) || !neighbours || !k || !ita_product(rows,k,sizeof(size_t)) ||
      !isfinite(strength) || strength < 0 || (weights && !ita_valid(weights,rows,k))) return ITA_INVALID;
  for (size_t i = 0; i < rows; ++i) {
    long double sum = 0;
    for (size_t h = 0; h < k; ++h) {
      if (neighbours[i*k+h] >= rows || (weights && weights[i*k+h] < 0)) return ITA_INVALID;
      sum += weights ? weights[i*k+h] : 1;
    }
    if (!(sum > 0)) return ITA_INVALID;
  }
  ita_status status = ita_matrix_new(rows,cols,out);
  if (status != ITA_OK) return status;
  for (size_t i = 0; i < rows; ++i) {
    long double sum = 0;
    for (size_t h = 0; h < k; ++h) sum += weights ? weights[i*k+h] : 1;
    for (size_t j = 0; j < cols; ++j) {
      long double level = 0;
      for (size_t h = 0; h < k; ++h)
        level += (weights ? weights[i*k+h] : 1)/sum*x[neighbours[i*k+h]*cols+j];
      (*out)->data[i*cols+j] = (double)((long double)x[i*cols+j]-strength*level);
    }
  }
  if (!ita_valid((*out)->data,rows,cols)) { ita_matrix_free(*out); *out = NULL; return ITA_NUMERIC; }
  return ITA_OK;
}

ita_status ita_local_background_coords(const double *x, size_t rows, size_t cols,
                                       const double *coordinates, size_t dimensions,
                                       const unsigned char *background, size_t k,
                                       int weighted, double strength, ita_matrix **out)
{
  if (!out) return ITA_INVALID;
  *out = NULL;
  if (!ita_valid(x,rows,cols) || !ita_valid(coordinates,rows,dimensions) || !background ||
      !k || k > rows || !ita_product(rows,k,sizeof(double))) return ITA_INVALID;
  size_t available = 0;
  for (size_t i = 0; i < rows; ++i) available += background[i] != 0;
  if (k > available) return ITA_INVALID;
  size_t *ids = malloc(rows*k*sizeof(size_t));
  double *weights = malloc(rows*k*sizeof(double));
  double *distance = malloc(rows*sizeof(double));
  if (!ids || !weights || !distance) { free(ids); free(weights); free(distance); return ITA_ALLOC; }
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < rows; ++j) {
      distance[j] = INFINITY;
      if (background[j]) {
        distance[j] = 0;
        for (size_t d = 0; d < dimensions; ++d)
          distance[j] = hypot(distance[j],coordinates[i*dimensions+d]-coordinates[j*dimensions+d]);
      }
    }
    size_t zeroes = 0;
    double nearest = INFINITY;
    for (size_t h = 0; h < k; ++h) {
      size_t best = 0;
      for (size_t j = 1; j < rows; ++j) if (distance[j] < distance[best]) best = j;
      if (!isfinite(distance[best])) { free(ids); free(weights); free(distance); return ITA_NUMERIC; }
      if (!h) nearest = distance[best];
      ids[i*k+h] = best;
      weights[i*k+h] = distance[best];
      zeroes += distance[best] == 0;
      distance[best] = INFINITY;
    }
    for (size_t h = 0; h < k; ++h)
      weights[i*k+h] = !weighted ? 1 : zeroes ? (weights[i*k+h] == 0 ? 1 : 0) : nearest/weights[i*k+h];
  }
  ita_status status = ita_local_background(x,rows,cols,ids,weights,k,strength,out);
  free(ids); free(weights); free(distance);
  return status;
}
