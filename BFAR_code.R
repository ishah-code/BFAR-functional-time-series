################################################################################
# Bayesian Functional Autoregressive Model for Small-Sample Functional Time Series
# R code for the forecasting results, tables and figures of the paper
#
# Data file : BFAR_data.csv, one file with the columns
#             series (GCC, PS, T2M), date, curve (1, ..., 125), point (day or hour), value
#             GCC : PhenoCam Network, Harvard Forest, DB_1000, 5 January 2008 - 31 May 2018
#             PS, T2M : NASA POWER, Karachi, 30 August 2024 - 1 January 2025
# Output    : all tables (csv) and figures (pdf/png) are saved in the folder "output"
# The Gibbs sampler is compiled in C++, so Rtools (Windows) or Xcode tools (Mac) are needed
################################################################################
library(fda)
library(forecast)
library(vars)
library(coda)
library(Rcpp)
library(RcppArmadillo)
library(parallel)

dir.create("output/origins", showWarnings = FALSE, recursive = TRUE)
ncores  <- 1       # on Linux/Mac a larger number is faster; the results do not change
                   # the full run takes a few hours with one core
Pmax    <- 5       # largest lag order
Dmax    <- 10      # largest number of FPCs
N_draws <- 2000    # retained posterior draws
Burn    <- 500     # burn-in (2,500 iterations in total)
sample_sizes <- seq(20, 100, by = 10)

################################################################################
# Gibbs sampler of the paper: horseshoe prior on the AR coefficients, flat prior on
# the intercept and inverse-Wishart prior on the error covariance (Algorithm 1)
# The coefficients are drawn equation by equation given the other equations
################################################################################
sourceCpp(code = '
// [[Rcpp::depends(RcppArmadillo)]]
#include <RcppArmadillo.h>
using namespace Rcpp; using namespace arma;
static inline double rig(double a, double b){ return b / R::rgamma(a, 1.0); }   // inverse gamma
// [[Rcpp::export]]
List gibbs_bfar(const arma::mat& Y, const arma::mat& X, const arma::vec& xnew, const arma::mat& Psi0,
                double nu0, int S, int B, double start, bool keep) {
  int N = Y.n_rows, m = Y.n_cols, K = X.n_cols, Km = K*m;
  mat XtX = X.t()*X, XtY = X.t()*Y, Sig = Psi0*(100.0*start), Phi(K, m, fill::zeros);
  vec lam2(Km, fill::ones), nu(Km, fill::ones), Lam(Km);
  double tau2 = start, xi = 1.0;
  uvec isA(Km, fill::ones); for(int j=0;j<m;j++) isA(j*K) = 0;                  // the intercept is not shrunk
  int nA = Km - m;
  mat mu(S, m), theta(S, m), PhiD, SigD; vec trS(S);
  if(keep){ PhiD.set_size(S, Km); SigD.set_size(S, m*m); }
  for(int it=0; it<S+B; it++){
    for(int r=0;r<Km;r++) Lam(r) = isA(r) ? std::min(std::max(lam2(r)*tau2, 1e-14), 1e4) : 1e4;
    // 1. coefficients
    mat Si = inv_sympd(symmatu(Sig)); mat YS = XtY*Si;
    for(int q=0;q<m;q++){
      mat P = Si(q,q)*XtX; P.diag() += 1.0/Lam.subvec(q*K, q*K+K-1);
      vec b = YS.col(q) - XtX*(Phi*Si.col(q) - Phi.col(q)*Si(q,q));
      mat R = chol(symmatu(P)); vec z(K); for(int r=0;r<K;r++) z(r) = R::rnorm(0,1);
      Phi.col(q) = solve(trimatu(R), solve(trimatl(R.t()), b) + z);
    }
    vec phi = vectorise(Phi);
    // 2. error covariance
    mat E = Y - X*Phi; mat Ps = Psi0 + E.t()*E; double df = nu0 + N;
    mat C = chol(symmatu(inv_sympd(symmatu(Ps)))); mat A(m, m, fill::zeros);
    for(int i=0;i<m;i++){ A(i,i) = std::sqrt(R::rchisq(df-i)); for(int j=0;j<i;j++) A(i,j) = R::rnorm(0,1); }
    mat W = A.t()*C; Sig = inv_sympd(symmatu(W.t()*W));
    // 3. local and global shrinkage
    double s = 0;
    for(int r=0;r<Km;r++) if(isA(r)){
      double f2 = phi(r)*phi(r);
      lam2(r) = std::min(std::max(rig(1.0, 1.0/nu(r) + f2/(2*tau2)), 1e-20), 1e20);
      nu(r) = rig(1.0, 1.0 + 1.0/lam2(r)); s += f2/lam2(r);
    }
    tau2 = std::min(std::max(rig((nA+1)/2.0, 1.0/xi + 0.5*s), 1e-20), 1e20);
    xi = rig(1.0, 1.0 + 1.0/tau2);
    // 4. one-step-ahead predictive draw
    if(it >= B){
      int k = it-B; rowvec mm = xnew.t()*Phi; mu.row(k) = mm; trS(k) = trace(Sig);
      rowvec e(m); for(int j=0;j<m;j++) e(j) = R::rnorm(0,1);
      theta.row(k) = mm + e*chol(symmatu(Sig));
      if(keep){ PhiD.row(k) = phi.t(); SigD.row(k) = vectorise(Sig).t(); }
    }
  }
  return List::create(_["mu"]=mu, _["trS"]=trS, _["theta"]=theta, _["Phi"]=PhiD, _["Sigma"]=SigD);
}')

################################################################################
# Helper Functions for FAR model
################################################################################
fpca_fit = function(FTS){
  pca = pca.fd(FTS, nharm = nrow(FTS$coefs), centerfns = TRUE)
  list(scores = pca$scores, values = pmax(pca$values, 0), harmonics = pca$harmonics, mu = pca$meanfd)
}
#########################################################################
trace = function(res, p, d, n){
  res = as.matrix(res)
  (n + p*d) / (n - p*d) * sum(diag(cov(res)))
}
#########################################################################
fFPE = function(fpca, Pmax, Dmax) {
  n = nrow(fpca$scores)
  # values of fFPE for the different d and p; not feasible or singular orders stay NA
  values = array(NA, dim = c(Dmax, Pmax + 1))
  for (d in 1:Dmax) {
    scores = fpca$scores[, 1:d, drop = FALSE]
    colnames(scores) = as.character(seq(1:d))
    discarded = sum(fpca$values) - sum(fpca$values[1:d])
    for (p in 0:Pmax) {
      if (p*d >= n || n - p <= p*d + 1) next
      res = tryCatch({
        if (p == 0) scale(scores, scale = FALSE)
        else if (d == 1) lm.fit(lagmat(scores, p)$X, lagmat(scores, p)$Y)$residuals
        else resid(VAR(scores, p = p, type = "const"))
      }, error = function(e) NULL)
      if (is.null(res) || any(!is.finite(res))) next
      values[d, p + 1] = trace(res, p, d, n) + discarded
    }
  }
  idx = which(values == min(values, na.rm = TRUE), arr.ind = TRUE)[1, ]
  c(p = unname(idx[2]) - 1, m = unname(idx[1]))
}
#########################################################################
lagmat = function(scores, p){
  scores = as.matrix(scores); n = nrow(scores); m = ncol(scores)
  X = matrix(1, n - p, 1)
  if (p > 0) for (l in 1:p) X = cbind(X, scores[(p + 1 - l):(n - l), , drop = FALSE])
  xnew = 1
  if (p > 0) xnew = c(1, as.vector(t(scores[n:(n - p + 1), , drop = FALSE])))
  list(Y = scores[(p + 1):n, , drop = FALSE], X = unname(X), xnew = xnew)
}
#########################################################################
# One-step-ahead FAR(p, m) forecast of the scores; p is reduced when the VAR cannot be estimated
prediction.far = function(fpca, p, m){
  scores = fpca$scores[, 1:m, drop = FALSE]; n = nrow(scores)
  while (p > 0 && n - p <= p*m + 1) p = p - 1
  repeat {
    L = lagmat(scores, p); fit = lm.fit(L$X, L$Y)
    B = as.matrix(fit$coefficients)
    if (all(is.finite(B)) || p == 0) break
    p = p - 1
  }
  res = as.matrix(fit$residuals); df = nrow(L$X) - ncol(L$X)
  list(yhat = as.vector(L$xnew %*% B), Sigma = crossprod(res)/df, resid = res, p = p, m = m)
}

################################################################################
# Helper Functions for BFAR model
################################################################################
fit.bfar = function(fpca, p, m, start = 1, keep = FALSE, S = N_draws, B = Burn){
  scores = fpca$scores[, 1:m, drop = FALSE]
  L = lagmat(scores, p)
  Psi0 = 0.01*diag(apply(scores, 2, var), m)
  gibbs_bfar(L$Y, L$X, L$xnew, Psi0, m + 2, S, B, start, keep)
}
###############################################################################
ESS = function(x) effectiveSize(scale(as.matrix(x)))      # scaled first, the GCC values are very small
###############################################################################
# Criterion with its Monte Carlo standard error, with and without the autocorrelation of the draws
compute_BfFPE = function(fit, disc_var){
  mu_bar = colMeans(fit$mu)
  per_draw_trace = fit$trS + rowSums(sweep(fit$mu, 2, mu_bar)^2)
  S = length(per_draw_trace)
  ess = min(S, unname(ESS(per_draw_trace)))
  c(BfFPE = mean(per_draw_trace) + disc_var,
    mcse_iid = sd(per_draw_trace)/sqrt(S),          # assumes independent draws
    mcse     = sd(per_draw_trace)/sqrt(ess),        # accounts for the autocorrelation of the draws
    ess = ess)
}
###############################################################################
Bayesian_fFPE = function(fpca, Pmax, Dmax){
  n = nrow(fpca$scores)
  res_list = expand.grid(p = 1:Pmax, m = 2:Dmax)
  res_list = res_list[res_list$p*res_list$m < n & n - res_list$p > 1, ]
  out = t(sapply(1:nrow(res_list), function(i){
    p = res_list$p[i]; m = res_list$m[i]
    fit = tryCatch(fit.bfar(fpca, p, m), error = function(e) NULL)
    if (is.null(fit)) return(rep(NA, 4))
    compute_BfFPE(fit, sum(fpca$values) - sum(fpca$values[1:m]))
  }))
  colnames(out) = c("BfFPE", "mcse_iid", "mcse", "ess")
  res_list = cbind(res_list, out)
  best = res_list[which.min(res_list$BfFPE), ]
  list(p = best$p, m = best$m, table = res_list)
}

################################################################################
# Extreme values treatment (SFT): the series is divided into windows of r = 30 curves, and
# values further than 2.58 sd from the window mean are replaced by the window median
################################################################################
SFT = function(cur, r = 30){
  window = (seq_along(cur) - 1) %/% r
  for (i in unique(window)) {
    x = unlist(cur[window == i]); id = rep(which(window == i), lengths(cur[window == i]))
    x[abs(x - mean(x)) > 2.58*sd(x)] = median(x)
    cur[window == i] = split(unname(x), id)
  }
  cur
}

################################################################################
# Data for application
################################################################################
dat <- read.csv("BFAR_data.csv")
dat$date <- as.Date(dat$date)
series_names <- c("GCC", "PS", "T2M")
labels <- c(GCC = "Smooth GCC mean", PS = "Surface pressure", T2M = "Temperature")
nb  <- c(GCC = 10, PS = 20, T2M = 20)          # number of basis functions
curves <- lapply(series_names, function(s) with(dat[dat$series == s, ], split(value, curve)))
names(curves) <- series_names
curve_date <- lapply(series_names, function(s) with(dat[dat$series == s, ], date[!duplicated(curve)]))
names(curve_date) <- series_names
###############################################################################
# Functional observations: every curve is smoothed with a Fourier basis
fdata1 = function(cur, nb){
  fbf = create.fourier.basis(rangeval = c(0, 1), nbasis = nb)
  if (length(unique(lengths(cur))) == 1)                   # hourly data, all curves together
    return(Data2fd(argvals = seq(0, 1, length = length(cur[[1]])), y = matrix(unlist(cur), ncol = length(cur)), basisobj = fbf))
  # monthly data, months have different lengths
  coefs = sapply(cur, function(y) Data2fd(argvals = seq(0, 1, length = length(y)), y = y, basisobj = fbf)$coefs)
  fd(coefs, fbf)
}
###############################################################################
# Everything known at the forecast origin T: filter, smoothing, centering and FPCA
training_fpca = function(s, T){
  cur = SFT(curves[[s]][1:T])                 # only the training curves are filtered
  fpca_fit(fdata1(cur, nb[s]))
}
###############################################################################
# scores to curve on the grid of the next curve
to_curve = function(fpca, theta, args){
  theta = rbind(theta); m = ncol(theta)
  H = eval.fd(args, fpca$harmonics)[, 1:m, drop = FALSE]
  as.vector(eval.fd(args, fpca$mu)) + H %*% t(theta)      # points x draws
}
###############################################################################
# Coverage, width, interval score and CRPS of a sample of predictive curves
interval_measures = function(draws, y, alpha = 0.05){
  q = apply(draws, 1, quantile, c(alpha/2, 1 - alpha/2)); l = q[1, ]; u = q[2, ]
  S = ncol(draws); z = t(apply(draws, 1, sort))
  crps = rowMeans(abs(draws - y)) - as.vector(z %*% (2*(1:S) - S - 1))/S^2
  c(cover = mean(y >= l & y <= u), width = mean(u - l),
    IS = mean((u - l) + 2/alpha*(l - y)*(y < l) + 2/alpha*(y - u)*(y > u)), CRPS = mean(crps))
}
################################################################################
# Forecast of curve T+1 from the first T curves
################################################################################
forecast_origin = function(s, T){
  y = curves[[s]][[T + 1]]; args = seq(0, 1, length = length(y))
  t0 = proc.time()[3]
  fp = training_fpca(s, T)
  o.far = fFPE(fp, Pmax, Dmax)
  far = prediction.far(fp, o.far["p"], o.far["m"])
  t1 = proc.time()[3]
  set.seed(1000 + T); sel = Bayesian_fFPE(fp, Pmax, Dmax)
  set.seed(5000 + T); main = fit.bfar(fp, sel$p, sel$m, keep = TRUE)
  t2 = proc.time()[3]
  fore.far  = as.vector(to_curve(fp, far$yhat, args))
  fore.bfar = as.vector(to_curve(fp, colMeans(main$theta), args))      # mean of the predictive draws
  # predictive curves: BFAR, BFAR with the discarded components added, FAR with plug-in estimates
  c1 = to_curve(fp, main$theta, args)
  D = length(fp$values); m = sel$m; S = nrow(main$theta)
  c2 = c1 + eval.fd(args, fp$harmonics)[, (m + 1):D, drop = FALSE] %*%
    (sqrt(fp$values[(m + 1):D])*matrix(rnorm((D - m)*S), D - m))
  e = eigen(far$Sigma, symmetric = TRUE); d = length(far$yhat)
  c3 = to_curve(fp, sweep(matrix(rnorm(S*d), S) %*% (sqrt(pmax(e$values, 0))*t(e$vectors)), 2, far$yhat, "+"), args)
  mb = matrix(colMeans(main$Phi), ncol = m)
  L = lagmat(fp$scores[, 1:m, drop = FALSE], sel$p)
  best = sel$table[which.min(sel$table$BfFPE), ]
  list(series = s, T = T, y = y, FAR = fore.far, BFAR = fore.bfar,
       order.far = o.far, order.bfar = c(p = sel$p, m = sel$m), table = sel$table,
       band = rbind(BFAR = interval_measures(c1, y), BFAR_disc = interval_measures(c2, y), FAR = interval_measures(c3, y)),
       limits = apply(c1, 1, quantile, c(.025, .975)),
       mcse = c(value = best$BfFPE, mcse_iid = best$mcse_iid, mcse = best$mcse, ess = best$ess),
       res.far = far$resid[, 1], res.bfar = (L$Y - L$X %*% mb)[, 1],
       time = c(FAR = unname(t1 - t0), BFAR = unname(t2 - t1)))
}
################################################################################
# Rolling-origin forecasts: n curves for training and the next ceiling(0.2n) for testing
################################################################################
n_test <- list(GCC = ceiling(0.2*sample_sizes - 1e-9), PS = ceiling(0.2*sample_sizes - 1e-9), T2M = ceiling(0.2*sample_sizes - 1e-9))
origins <- function(s, n = sample_sizes) sort(unique(unlist(lapply(n, function(x) x:(x + n_test[[s]][sample_sizes == x] - 1)))))
grid <- do.call(rbind, lapply(series_names, function(s) data.frame(s = s, T = origins(s))))
# every origin is saved when it is finished, so a stopped run continues where it was
FC <- mclapply(1:nrow(grid), function(i){
  f = sprintf("output/origins/%s_%03d.rds", grid$s[i], grid$T[i])
  if (!file.exists(f)) {
    saveRDS(forecast_origin(grid$s[i], grid$T[i]), f)
    cat(grid$s[i], "origin", grid$T[i], "done\n")
  }
  readRDS(f)
}, mc.cores = ncores, mc.preschedule = FALSE)
names(FC) <- paste(grid$s, grid$T)

################################################################################
# Convergence: four chains with different seeds and dispersed starting values for the
# selected model at the first forecasting origin of every sample size
################################################################################
# Potential scale reduction factor of Gelman and Rubin
Rhat = function(ch){
  S = nrow(ch[[1]]); M = length(ch)
  mn = matrix(sapply(ch, colMeans), ncol = M); vr = matrix(sapply(ch, function(x) apply(x, 2, var)), ncol = M)
  W = rowMeans(vr); Bv = S*apply(mn, 1, var)
  sqrt(((S - 1)/S*W + Bv/S)/W)
}
conv_origin = function(s, k){
  fp = training_fpca(s, k); o = FC[[paste(s, k)]]$order.bfar; m = o["m"]
  up = as.vector(upper.tri(diag(m), diag = TRUE))
  ch = lapply(1:4, function(j){
    set.seed(9000*j + k); z = fit.bfar(fp, o["p"], m, start = c(1, 0.01, 0.1, 10)[j], keep = TRUE)
    list(coefficients = z$Phi, covariance = z$Sigma[, up, drop = FALSE], mean = z$mu, trace = cbind(z$trS)) })
  out = NULL
  for (v in names(ch[[1]])) {
    x = lapply(ch, function(z) z[[v]]); r = Rhat(x); e = Reduce("+", lapply(x, ESS))
    out = rbind(out, data.frame(series = s, n = k, p = o["p"], m = o["m"], quantity = v, medRhat = median(r), maxRhat = max(r),
                                share_1.01 = mean(r < 1.01), share_1.1 = mean(r < 1.1), minESS = min(e), medESS = median(e), row.names = NULL))
  }
  list(table = out, trace = sapply(ch, function(z) z$trace))
}
cg <- expand.grid(n = sample_sizes, s = series_names, stringsAsFactors = FALSE)
if (file.exists("output/convergence.rds")) CONV <- readRDS("output/convergence.rds") else {
  CONV <- mclapply(1:nrow(cg), function(i) conv_origin(cg$s[i], cg$n[i]), mc.cores = ncores)
  names(CONV) <- paste(cg$s, cg$n); saveRDS(CONV, "output/convergence.rds")
}

################################################################################
# CURVE-LEVEL DM FUNCTION
################################################################################
curve_level_dm <- function(observed, fullfo, fullfo1, curve_id) {
  # d > 0  =>  FAR loss > BFAR loss  =>  BFAR better
  loss_far  <- as.numeric(tapply((observed - fullfo)^2,  curve_id, mean))
  loss_bfar <- as.numeric(tapply((observed - fullfo1)^2, curve_id, mean))
  dm_curves(loss_far - loss_bfar)
}
dm_curves <- function(d_curve) {
  N <- length(d_curve)
  # Newey-West long-run variance with Bartlett weights
  q      <- max(1, floor(4*(N/100)^(2/9)))
  d_bar  <- mean(d_curve); d_c <- d_curve - d_bar
  Omega  <- mean(d_c^2)
  for (k in 1:q) if (k < N) Omega <- Omega + 2*(1 - k/(q + 1))*sum(d_c[1:(N - k)]*d_c[(1 + k):N])/N
  DM_stat <- d_bar/sqrt(Omega/N)
  # sign-flip randomization test: all sign patterns when N <= 16, otherwise 100,000 random ones
  set.seed(2026)
  sg <- if (N <= 16) as.matrix(expand.grid(rep(list(c(-1, 1)), N))) else rbind(1, matrix(sample(c(-1, 1), 1e5*N, TRUE), ncol = N))
  p_flip <- mean(sg %*% d_curve >= sum(d_curve) - 1e-12*sum(abs(d_curve)))
  data.frame(N = N, better = sum(d_curve > 0), d_bar = d_bar, q = q, DM = DM_stat,
             p_value = 1 - pt(DM_stat, N - 1), p_flip = p_flip)
}

################################################################################
# Tables of the application
################################################################################
get_test = function(s, Ts, v) unlist(lapply(Ts, function(T) FC[[paste(s, T)]][[v]]))
acc_table <- dm_table <- order_table <- band_table <- NULL
for (s in series_names) for (j in seq_along(sample_sizes)) {
  n  <- sample_sizes[j]; Ts <- n:(n + n_test[[s]][j] - 1)
  observed <- get_test(s, Ts, "y"); fullfo <- get_test(s, Ts, "FAR"); fullfo1 <- get_test(s, Ts, "BFAR")
  id <- rep(Ts, sapply(Ts, function(T) length(FC[[paste(s, T)]]$y)))
  a  <- accuracy(fullfo, observed); a1 <- accuracy(fullfo1, observed)
  acc_table <- rbind(acc_table, data.frame(series = s, n = n,
    RMSE_FAR = a[2], RMSE_BFAR = a1[2], MAE_FAR = a[3], MAE_BFAR = a1[3], MAPE_FAR = a[5], MAPE_BFAR = a1[5]))
  dm_table <- rbind(dm_table, cbind(series = s, n = n, curve_level_dm(observed, fullfo, fullfo1, id)))
  # most repeated orders among the forecast origins of this sample size
  most = function(v) { o = sapply(Ts, function(T) paste(FC[[paste(s, T)]][[v]], collapse = ",")); names(sort(-table(factor(o, unique(o)))))[1] }
  order_table <- rbind(order_table, data.frame(series = s, n = n, FAR = most("order.far"), BFAR = most("order.bfar")))
  b <- Reduce("+", lapply(Ts, function(T) FC[[paste(s, T)]]$band))/length(Ts)
  band_table <- rbind(band_table, data.frame(series = s, n = n, model = rownames(b), b, row.names = NULL))
}
pc = function(a, b) round(100*(1 - b/a))      # percentage change, positive when BFAR is better
acc_table <- transform(acc_table, PC_RMSE = pc(RMSE_FAR, RMSE_BFAR), PC_MAE = pc(MAE_FAR, MAE_BFAR), PC_MAPE = pc(MAPE_FAR, MAPE_BFAR))
dm_table$p_holm <- ave(dm_table$p_value, dm_table$series, FUN = function(p) p.adjust(p, "holm"))
###############################################################################
# Pooled test: every test curve is counted once
pooled_table <- NULL
for (g in c("20-50", "60-100")) for (s in series_names) {
  Ts <- origins(s, if (g == "20-50") sample_sizes[sample_sizes <= 50] else sample_sizes[sample_sizes >= 60])
  id <- rep(Ts, sapply(Ts, function(T) length(FC[[paste(s, T)]]$y)))
  pooled_table <- rbind(pooled_table, cbind(group = g, series = s,
    curve_level_dm(get_test(s, Ts, "y"), get_test(s, Ts, "FAR"), get_test(s, Ts, "BFAR"), id)))
}
pooled_table$p_holm <- ave(pooled_table$p_value, pooled_table$group, FUN = function(p) p.adjust(p, "holm"))
###############################################################################
# Convergence, Monte Carlo error of BfFPE and computing time
conv_table <- do.call(rbind, lapply(CONV, function(r) r$table))
mcse_table <- do.call(rbind, lapply(FC, function(r) data.frame(series = r$series, T = r$T, t(r$mcse), time_FAR = r$time[["FAR"]], time_BFAR = r$time[["BFAR"]])))
desc_table <- do.call(rbind, lapply(series_names, function(s) { x <- unlist(curves[[s]])
  data.frame(series = s, count = length(x), min = min(x), Q1 = quantile(x, .25), median = median(x), mean = mean(x), Q3 = quantile(x, .75), max = max(x), sd = sd(x), row.names = NULL) }))

tabs <- list(descriptive = desc_table, accuracy = acc_table, orders = order_table, dm_curve = dm_table, dm_pooled = pooled_table,
             bands = band_table, convergence = conv_table, mcse_time = mcse_table)
# average of the band measures over the small and the larger sample sizes
bs <- transform(band_table, group = ifelse(n <= 50, "20-50", "60-100"))
tabs$bands_summary <- aggregate(cbind(cover, width, IS, CRPS) ~ model + group + series, bs, mean)
tabs$bands_overall <- aggregate(cbind(cover, width, IS, CRPS) ~ model + series, bs, mean)
# most repeated orders over all forecast origins of a dataset
tabs$orders_overall <- do.call(rbind, lapply(series_names, function(s) data.frame(series = s, t(sapply(c(FAR = "order.far", BFAR = "order.bfar"),
  function(v) names(sort(-table(sapply(FC[grid$s == s], function(r) paste(r[[v]], collapse = ",")))))[1])))))
for (v in names(tabs)) write.csv(tabs[[v]], sprintf("output/table_%s.csv", v), row.names = FALSE)
print(acc_table, digits = 4, row.names = FALSE)
print(dm_table, digits = 3, row.names = FALSE)
print(pooled_table, digits = 3, row.names = FALSE)

################################################################################
# Figures
################################################################################
# 3D plots of the functional time series
fig3d = function(s, file, zlab, xlab, col, theta){
  L <- max(lengths(curves[[s]])); FTS <- fdata1(curves[[s]], nb[s])
  z <- t(eval.fd(seq(0, 1, length = L), FTS))
  pdf(file, width = 11, height = 8.5); par(mar = c(1, 5, 0, 1), xpd = NA)
  persp(1:nrow(z), 1:L, z, theta = theta, phi = 25, d = 2, expand = .6, col = col, border = NA, shade = .55, ltheta = 120, lphi = 30,
        xlab = "\n\nFunctional Curve", ylab = paste0("\n\n", xlab), zlab = paste0("\n", zlab), ticktype = "detailed", cex.lab = 1.7, cex.axis = 1.3)
  dev.off()
}
fig3d("GCC", "output/3DGCC.pdf", "GCC Mean", "Day", "lightpink", 50)
fig3d("PS",  "output/3DPS.pdf", "Surface Pressure (kPa)", "Hour", "khaki", 50)
fig3d("T2M", "output/3DTemp.pdf", "Temperature (\u00B0C)", "Hour", "lightblue3", 50)
###############################################################################
# ACF and PACF of the residuals of the leading score
figacf = function(s, T, file){
  r <- FC[[paste(s, T)]]
  pdf(file, width = 11, height = 8.5); par(mfrow = c(2, 2), mar = c(5, 7, 3, 1), oma = c(0, 0, 0, 7), cex.lab = 1.2)
  k <- 0
  for (v in c("res.far", "res.bfar")) {
    x <- r[[v]]; lm <- min(20, length(x) - 2)
    acf(x, lag.max = lm, main = "", ylab = "ACF", ci.col = "blue"); title(sprintf("(%s)", letters[k <- k + 1]))
    mtext(if (v == "res.far") expression(bold(FAR) * "(" * italic(p) * ", " * italic(m) * ")") else
      expression(bold(BFAR) * "(" * italic(p) * ", " * italic(m) * ")"), side = 2, line = 4.8, cex = 1.1)
    pacf(x, lag.max = lm, main = "", ylab = "Partial ACF", ci.col = "blue"); title(sprintf("(%s)", letters[k <- k + 1]))
  }
  dev.off()
}
figacf("GCC", 30, "output/acf gcc.pdf")
figacf("PS",  50, "output/acf PS.pdf")
figacf("T2M", 40, "output/acf temp.pdf")
###############################################################################
# One-step-ahead forecasts with pointwise 95% bands, after the last five observed curves
z <- list(c("GCC", 20, "GCC Mean", "Month"), c("PS", 50, "Surface Pressure (kPa)", "Day"), c("T2M", 40, "Temperature (\u00B0C)", "Day"))
figinterval = function(){
  par(mfrow = c(1, 3), mar = c(4.5, 6, 3, 1), mgp = c(4, .7, 0), cex.lab = 1.4, cex.axis = 1.15)
  for (i in 1:3) {
    s <- z[[i]][1]; T <- as.integer(z[[i]][2]); r <- FC[[paste(s, T)]]
    past <- curves[[s]][(T - 4):T]; L <- lengths(past); h <- length(r$y)
    x1 <- 1:sum(L); x2 <- sum(L) + 1:h                       # observed part and forecast part
    y1 <- unlist(past, use.names = FALSE); yl <- range(y1, r$y, r$limits); yl[2] <- yl[2] + .2*diff(yl)
    plot(NA, xlim = range(x1, x2), ylim = yl, xaxt = "n", las = 1, xlab = "", ylab = z[[i]][3], main = sprintf("(%s)", letters[i]))
    polygon(c(x2, rev(x2)), c(r$limits[1, ], rev(r$limits[2, ])), col = "lightsteelblue1", border = NA)
    lines(x2, r$limits[1, ], lty = 2, lwd = 1.5, col = "darkblue"); lines(x2, r$limits[2, ], lty = 2, lwd = 1.5, col = "darkblue")
    lines(c(x1, x2), c(y1, r$y), lwd = 1.5, col = "grey45")
    lines(x2, r$BFAR, lwd = 2.5, col = "red3")
    segments(sum(L) + .5, yl[1] - diff(yl), sum(L) + .5, yl[2] - .09*diff(yl), lty = 3); box()
    d <- by(dat$date[dat$series == s], dat$curve[dat$series == s], min)[(T - 4):(T + 1)]
    axis(1, cumsum(c(0, L)) + c(L, h)/2, format(as.Date(as.numeric(d), origin = "1970-01-01"), if (s == "GCC") "%b" else "%d %b"))
    title(xlab = z[[i]][4], line = 2.7)
    legend("top", c("Observed", "Forecast", "95% band"), col = c("grey45", "red3", "darkblue"), lty = c(1, 1, 2), lwd = 2, bty = "n", cex = 1.1, horiz = TRUE, seg.len = 1.4, x.intersp = .5)
  }
}
png("output/interval.png", width = 3432, height = 1100, res = 144, pointsize = 21); figinterval(); dev.off()
###############################################################################
# Trace plots of the trace of the error covariance, four chains
png("output/trace_plots.png", width = 3432, height = 1000, res = 250); par(mfrow = c(1, 3), mar = c(4.5, 5, 3, 1), cex.lab = 1.4, cex.axis = 1.1)
for (i in 1:3) {
  matplot(CONV[[paste(z[[i]][1], z[[i]][2])]]$trace, type = "l", lty = 1, lwd = .5, col = c("black", "red3", "blue", "grey55"), log = "y",
          xlab = "Iteration after burn-in", ylab = expression(tr(Sigma[epsilon])), main = paste0("(", letters[i], ") ", labels[z[[i]][1]]))
}
dev.off()
cat("All tables and figures are saved in the folder output\n")
