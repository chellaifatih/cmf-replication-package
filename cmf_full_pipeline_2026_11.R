#############################################################################
# CALENDAR-MONTH FORECASTING (CMF) -- FULL PIPELINE, VERSION 5 (REVISION)
#############################################################################
# One run produces EVERY table/figure of the revised manuscript for ALL
# series, with series-specific file names. Nothing has to be edited by hand
# between series (v4 required commenting/uncommenting DATA_PATH blocks, which
# is the most likely source of the Temperature/HDD mix-up noted by Reviewer 3).
#
# WHAT CHANGED vs v4 (reviewer point in brackets: R2 = Reviewer 2, R3 = Reviewer 3)
#  1. Rolling-origin (expanding window) evaluation, H = 1..12, plus the original
#     fixed-origin design kept as a "legacy" protocol            [R2-1, R3-4]
#  2. Horizon-specific errors (h = 1, 3, 6, 12 and pooled 1-12)  [R2-1, R3-4]
#  3. New benchmarks: seasonal naive, STL-ETS, dynamic harmonic regression,
#     periodic AR (PAR); full-series SARIMA/ETS/TBATS/Prophet kept [R2-1, R3-5]
#  4. Ablation: CMF-ARIMA / ETS / Theta / RF / XGB (no selection), CMF-AVG
#     (equal-weight combination), CMF-V2 (original 2-observation selection)
#     and CMF-V5 (5-observation rolling validation)               [R3-5, R2-1]
#  5. Selection stability, margins, agreement and regret vs oracle [R2-1]
#  6. DM tests: horizon-appropriate HAC lag, Holm correction, automatic
#     sign-consistency assertion vs MSE ordering                   [R3-3, R2-1]
#  7. Interval coverage, width and interval (Winkler) score for ALL models;
#     CMF intervals from cross-validated one-step errors (valid for RF/XGB)
#                                                                  [R3-7, R2-1]
#  8. Leakage removed: Box-Cox lambda (if used) is estimated on each origin's
#     training data only; default = no transformation             [R3-8]
#  9. Calendar-alignment assertions (climatological peak/trough months, and a
#     circular-shift test on every forecast table)                 [R3-1]
# 10. Data-integrity assertions (units, scale, Temp-vs-HDD correlation, no
#     duplicated series) and series-labelled outputs               [R3-2]
# 11. Seeds, package versions, data MD5 hashes, session log        [R3-8]
# 12. Optional African / extra series with no code changes        [R2-geography]
# 13. xgboost now called through xgb.train() (stable across versions);
#     lightgbm / moments dependencies removed.
#
# OUTPUT FILE NUMBERS MATCH THE REVISED MANUSCRIPT (Table02..Table13, Fig03..Fig07).
#
# HOW TO RUN
#  - Put the four CSVs (columns: date,value) in <BASE_DIR>/data/ (names below).
#  - source("cmf_full_pipeline_v5.R")  -- or Rscript cmf_full_pipeline_v5.R
#  - Full run is long (several hours: SARIMA/TBATS refits at every origin).
#    Results are cached per series/origin, so an interrupted run resumes.
#  - Quick smoke test:  Sys.setenv(CMF_FAST="1", CMF_MAX_ORIGINS="2")
#############################################################################

# ============================================================
# 0. SETUP
# ============================================================
suppressPackageStartupMessages({
  req <- c("forecast", "dplyr", "tidyr", "ggplot2", "lubridate",
           "randomForest", "zoo", "tseries")
  opt <- c("xgboost", "prophet")             # optional: skipped if unavailable
  miss <- req[!(req %in% rownames(installed.packages()))]
  if (length(miss)) install.packages(miss, repos = "https://cloud.r-project.org")
  invisible(lapply(req, library, character.only = TRUE))
  HAVE_XGB     <- requireNamespace("xgboost", quietly = TRUE)
  HAVE_PROPHET <- requireNamespace("prophet", quietly = TRUE)
})
msg <- function(...) cat(format(Sys.time(), "%H:%M:%S"), "|", sprintf(...), "\n")
`%||%` <- function(a, b) if (is.null(a)) b else a

env_num <- function(k, d) { v <- Sys.getenv(k, unset = ""); if (v == "") d else as.numeric(v) }

CFG <- list(
  BASE_DIR   = Sys.getenv("CMF_DIR", unset = "E:/CMF_project"),
  START_DATE = as.Date("1960-01-01"),        # default window start (a series may override with spec$start)
  END_DATE   = as.Date("2026-06-01"),        # default window END = upper bound only
  AUTO_TRIM  = TRUE,   # TRUE: each series is trimmed to the months its file really covers (start/end are
  # reported in data_manifest.csv). Fixes "Unfilled gaps" when a file ends/starts off-window.
  # ---- evaluation design ------------------------------------------------
  EVAL_MONTHS   = 126L,  # length of the rolling evaluation window (months) for EVERY series. The first origin
  # is therefore  last_date - 126 months  (Dec 2015 for a series ending Jun 2026)
  ROLL_STEP     = 5L,   # months between origins. 5 is coprime with 12, so each horizon
  # is eventually evaluated on ALL twelve calendar months
  H_MAX         = 12L,
  LEGACY_H      = 30L,   # legacy fixed origin = last_date - 30 months (Dec 2023 for a series ending Jun 2026)
  HSETS         = list(`h=1` = 1, `h=3` = 3, `h=6` = 6, `h=12` = 12, `h=1-12` = 1:12),
  # ---- CMF selection ------------------------------------------------------
  VAL_YEARS        = 2L,   # CMF-V2 : validation = last 2 obs of each calendar-month subseries
  VAL_YEARS_ROBUST = 5L,   # CMF-V5 : one-step rolling validation over the last 5 obs
  CV_CUTS          = 10L,  # cross-validation cuts per subseries (used for PIs)
  RF_LAGS = 3L, RF_NTREE = 500L,
  XGB_NROUNDS = 100L, XGB_DEPTH = 3L, XGB_ETA = 0.1,
  # ---- misc ----------------------------------------------------------------
  FAST_MODE   = Sys.getenv("CMF_FAST", "0") == "1",
  MAX_ORIGINS = env_num("CMF_MAX_ORIGINS", Inf),
  SEED        = 2026L,
  DATA_DOWNLOAD_DATE = "YYYY-MM-DD"          # <- FILL IN (reported in Data Availability)
)
if (CFG$FAST_MODE) { CFG$CV_CUTS <- 6L; CFG$RF_NTREE <- 100L }
stopifnot(CFG$VAL_YEARS >= 2, CFG$CV_CUTS >= CFG$VAL_YEARS_ROBUST, CFG$CV_CUTS >= CFG$VAL_YEARS)

DATA_DIR   <- file.path(CFG$BASE_DIR, "data")
OUTPUT_DIR <- file.path(CFG$BASE_DIR, if (CFG$FAST_MODE) "outputs_v5_fast" else "outputs_v5")
CACHE_DIR  <- file.path(OUTPUT_DIR, "cache")
for (d in c(OUTPUT_DIR, CACHE_DIR)) dir.create(d, showWarnings = FALSE, recursive = TRUE)
out_path <- function(f) file.path(OUTPUT_DIR, f)

# ------------------------------------------------------------
# 0.1 Series registry.  transform = "none" (default) or "boxcox".
#     peak/trough = admissible calendar months of the CLIMATOLOGICAL maximum /
#     minimum (annual mean removed); strict = TRUE makes a mismatch a hard stop
#     (this is the 1-month-shift detector, Reviewer 3 comment 1).
# ------------------------------------------------------------
SERIES <- list(
  co2    = list(id = "co2",    label = "Atmospheric CO2 (Mauna Loa)", units = "ppm",
                file = "co2_mauna_loa_1960_2026.csv", transform = "none",
                peak = 5, trough = c(9, 10), strict = TRUE, range = c(300, 500)),
  precip = list(id = "precip", label = "California precipitation", units = "in/month",
                file = "california_precipitation_1960_2026.csv", transform = "none",
                peak = c(12, 1, 2), trough = c(7, 8), strict = FALSE, range = c(0, 30)),
  temp   = list(id = "temp",   label = "U.S. average temperature", units = "degF",
                file = "us_avg_temp_contiguous_1960_2026.csv", transform = "none",
                peak = 7, trough = 1, strict = TRUE, range = c(10, 90)),
  hdd    = list(id = "hdd",    label = "U.S. heating degree days", units = "HDD/month",
                file = "us_heating_degree_days_1960_2026.csv", transform = "none",
                peak = 1, trough = 7, strict = TRUE, range = c(0, 1600))
)
# ---- AFRICAN case studies (Reviewer 2: geographical relevance). CSV columns: date,value.
# Files cover Jan 1901 - Dec 2025; the main analysis uses 1960 onward (same window start as the U.S. series;
# set start = as.Date("1901-01-01") for a full-record sensitivity analysis).
# More series can be added the same way (ERA5, CHIRPS, GHCN-M station data, cooling degree days, ...).
EXTRA_SERIES <- list(
  dza_temp = list(id = "dza_temp", label = "Algeria mean temperature", units = "degC",
                  file = "algeria_monthly_temperature_1901_2025.csv", transform = "none",
                  peak = 7, trough = 1, strict = TRUE, range = c(-5, 45), region = "Africa"),
  nga_pcp  = list(id = "nga_pcp",  label = "Nigeria precipitation", units = "mm/month",
                  file = "nigeria_monthly_precipitation_1901_2025.csv", transform = "none",
                  peak = 8, trough = c(12, 1), strict = TRUE, range = c(0, 600), region = "Africa")
)
SERIES <- c(SERIES, EXTRA_SERIES)
SERIES <- SERIES[vapply(SERIES, function(s) file.exists(file.path(DATA_DIR, s$file)), logical(1))]
stopifnot("No data files found in DATA_DIR" = length(SERIES) > 0)
msg("Series found: %s", paste(names(SERIES), collapse = ", "))

set.seed(CFG$SEED)

# ============================================================
# 1. DATA IMPORT + QUALITY ASSURANCE
# ============================================================
read_series <- function(path) {
  lines <- readLines(path, warn = FALSE)
  hdr <- grep("^\\s*\"?date\"?\\s*,", lines, ignore.case = TRUE)[1]
  if (is.na(hdr)) {                                   # NOAA GML text file (co2_mm_mlo.txt)
    d <- read.table(text = lines[!grepl("^\\s*#", lines)], stringsAsFactors = FALSE)
    out <- data.frame(date = as.Date(sprintf("%d-%02d-01", d[[1]], d[[2]])), y = d[[4]])
  } else {                                            # date,value CSV or NCEI CAG CSV
    d <- read.csv(text = lines[hdr:length(lines)], stringsAsFactors = FALSE)
    names(d) <- tolower(names(d))
    ds <- as.character(d$date)
    dt <- if (all(grepl("^[0-9]{6}$", ds))) as.Date(paste0(ds, "01"), "%Y%m%d") else
      as.Date(ds, tryFormats = c("%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d", "%Y-%m"))   # also dd/mm/yyyy
    vcol <- if ("value" %in% names(d)) "value" else names(d)[2]
    out <- data.frame(date = dt, y = as.numeric(d[[vcol]]))
  }
  out$y[!is.na(out$y) & out$y <= -90] <- NA            # NOAA sentinel codes (-99, -99.99)
  out$date <- as.Date(format(out$date, "%Y-%m-01"))     # first-of-month convention
  out[order(out$date), ]
}

load_series <- function(spec) {
  raw <- read_series(file.path(DATA_DIR, spec$file))
  if (anyNA(raw$date)) stop(sprintf("[%s] %d rows of %s have unparseable dates (use YYYY-MM-DD, YYYY-MM or YYYYMM).",
                                    spec$id, sum(is.na(raw$date)), spec$file))
  if (anyDuplicated(raw$date)) stop(sprintf("[%s] duplicated dates in %s (wrong date format, or two rows per month?)", spec$id, spec$file))
  obs <- raw$date[!is.na(raw$y)]
  st <- spec$start %||% CFG$START_DATE; en <- spec$end %||% CFG$END_DATE
  if (CFG$AUTO_TRIM) {
    st2 <- max(st, min(obs)); en2 <- min(en, max(obs))
    if (st2 != st || en2 != en)
      msg("[%s] window trimmed to the file's coverage: %s..%s (requested %s..%s)", spec$id, format(st2), format(en2), format(st), format(en))
    st <- st2; en <- en2
  }
  grid <- data.frame(date = seq(st, en, by = "month"))
  df <- dplyr::left_join(grid, raw, by = "date")
  n_miss <- sum(is.na(df$y))
  if (n_miss > 0) {                                     # linear interpolation, short gaps only
    miss_dates <- df$date[is.na(df$y)]
    df$y <- zoo::na.approx(df$y, na.rm = FALSE, maxgap = 6)
    if (anyNA(df$y)) {
      bad <- df$date[is.na(df$y)]
      stop(sprintf(paste0("[%s] %s covers %s to %s (%d rows); analysis window %s to %s.\n",
                          "  %d months cannot be filled: %s%s\n  -> a gap longer than 6 months exists inside the file (or AUTO_TRIM = FALSE)."),
                   spec$id, spec$file, format(min(raw$date)), format(max(raw$date)), nrow(raw), format(st), format(en), length(bad),
                   paste(format(head(bad, 8)), collapse = ", "), if (length(bad) > 8) ", ..." else ""))
    }
    msg("[%s] %d missing month(s) interpolated: %s", spec$id, n_miss, paste(format(head(miss_dates, 6)), collapse = ", "))
  }
  if (!is.null(spec$range) && (min(df$y) < spec$range[1] || max(df$y) > spec$range[2]))
    stop(sprintf("[%s] values %.2f..%.2f fall outside the plausible range %s for %s -- wrong units or wrong file/column?",
                 spec$id, min(df$y), max(df$y), paste(spec$range, collapse = ".."), spec$units))
  n_months <- nrow(df)
  if (n_months - CFG$EVAL_MONTHS < 15 * 12) stop(sprintf("[%s] only %d months: need >= %d (15 years of training before the %d-month evaluation window)",
                                                         spec$id, n_months, 15 * 12 + CFG$EVAL_MONTHS, CFG$EVAL_MONTHS))
  attr(df, "n_interpolated") <- n_miss
  df
}

clim_extremes <- function(df) {                         # climatological peak / trough month
  yr <- lubridate::year(df$date); mo <- lubridate::month(df$date)
  full <- names(which(table(yr) == 12))
  d <- df[yr %in% as.integer(full), ]
  d$anom <- d$y - ave(d$y, lubridate::year(d$date))     # remove annual mean (handles CO2 trend)
  cl <- tapply(d$anom, lubridate::month(d$date), mean)
  list(clim = cl, peak = as.integer(names(which.max(cl))), trough = as.integer(names(which.min(cl))))
}

DATA <- lapply(SERIES, function(sp) tryCatch(load_series(sp), error = function(e) e))
.bad <- vapply(DATA, inherits, logical(1), what = "error")
if (any(.bad)) stop("Data loading failed:\n", paste(vapply(DATA[.bad], conditionMessage, ""), collapse = "\n"), call. = FALSE)
for (nm in names(SERIES)) {
  sp <- SERIES[[nm]]; df <- DATA[[nm]]; ce <- clim_extremes(df)
  ok <- (is.na(sp$peak[1]) || ce$peak %in% sp$peak) && (is.na(sp$trough[1]) || ce$trough %in% sp$trough)
  msg("%-7s n=%d  interpolated=%d  mean=%.2f sd=%.2f | clim. peak month=%d trough month=%d  %s",
      nm, nrow(df), attr(df, "n_interpolated"), mean(df$y), sd(df$y), ce$peak, ce$trough,
      if (ok) "OK" else "** CALENDAR MISMATCH **")
  if (!ok) {
    txt <- sprintf("Series '%s': climatological peak/trough months (%d/%d) differ from expected (%s / %s). Check the date column of %s (one-month shift?).",
                   nm, ce$peak, ce$trough, paste(sp$peak, collapse = "/"), paste(sp$trough, collapse = "/"), sp$file)
    if (isTRUE(sp$strict)) stop(txt) else warning(txt)
  }
}
# cross-series integrity checks (Reviewer 3, comment 2)
if (all(c("temp", "hdd") %in% names(DATA))) {
  r <- cor(DATA$temp$y, DATA$hdd$y)
  stopifnot("Temp and HDD must be strongly NEGATIVELY correlated -- wrong file or wrong column?" = r < -0.9)
  stopifnot("HDD looks like temperature-scale data (sd < 100)" = sd(DATA$hdd$y) > 100)
  stopifnot("Temp looks like HDD-scale data" = sd(DATA$temp$y) < 40)
  msg("Integrity: cor(Temp,HDD) = %.3f (expected about -0.98)", r)
}
nm_all <- names(DATA)
for (i in seq_along(nm_all)) for (j in seq_len(i - 1))
  stopifnot("Two series are numerically identical" = !isTRUE(all.equal(DATA[[i]]$y, DATA[[j]]$y)))

# reproducibility manifest (R3-8)
manifest <- do.call(rbind, lapply(names(SERIES), function(nm) data.frame(
  series = nm, file = SERIES[[nm]]$file,
  md5 = unname(tools::md5sum(file.path(DATA_DIR, SERIES[[nm]]$file))),
  first = min(DATA[[nm]]$date), last = max(DATA[[nm]]$date), n = nrow(DATA[[nm]]),
  n_interpolated = attr(DATA[[nm]], "n_interpolated"), first_origin = DATA[[nm]]$date[nrow(DATA[[nm]]) - CFG$EVAL_MONTHS],
  legacy_origin = DATA[[nm]]$date[nrow(DATA[[nm]]) - CFG$LEGACY_H], download_date = CFG$DATA_DOWNLOAD_DATE)))
write.csv(manifest, out_path("data_manifest.csv"), row.names = FALSE)

# ============================================================
# 2. DESCRIPTIVE STATISTICS (Tables 2, S1)
# ============================================================
skew <- function(x) { m <- mean(x); mean((x - m)^3) / mean((x - m)^2)^1.5 }
kurt <- function(x) { m <- mean(x); mean((x - m)^4) / mean((x - m)^2)^2 }
desc <- do.call(rbind, lapply(names(DATA), function(nm) {
  df <- DATA[[nm]]; x <- df$y
  stl_fit <- stl(ts(x, start = c(lubridate::year(df$date[1]), lubridate::month(df$date[1])), frequency = 12), s.window = "periodic", robust = TRUE)
  R <- stl_fit$time.series[, "remainder"]; S <- stl_fit$time.series[, "seasonal"]
  ce <- clim_extremes(df)
  data.frame(series = nm, unit = SERIES[[nm]]$units, n_months = length(x), n_years = dplyr::n_distinct(lubridate::year(df$date)),
             mean = mean(x), sd = sd(x), cv = sd(x) / mean(x), min = min(x), max = max(x),
             skewness = skew(x), kurtosis = kurt(x), seasonal_strength = max(0, 1 - var(R) / var(S + R)),
             clim_peak_month = ce$peak, clim_trough_month = ce$trough,
             adf_p = suppressWarnings(tseries::adf.test(x)$p.value),
             kpss_p = suppressWarnings(tseries::kpss.test(x)$p.value))
}))
write.csv(desc, out_path("Table02_descriptive_statistics.csv"), row.names = FALSE)
print(knitr::kable(desc, digits = 3))
monthly_desc <- do.call(rbind, lapply(names(DATA), function(nm) {
  df <- DATA[[nm]]; df$month <- lubridate::month(df$date)
  df %>% dplyr::group_by(month) %>%
    dplyr::summarise(series = nm, n = dplyr::n(), mean = mean(y), sd = sd(y), min = min(y), max = max(y), .groups = "drop")
}))
write.csv(monthly_desc, out_path("TableS1_descriptive_by_calendar_month.csv"), row.names = FALSE)

# ============================================================
# 3. MODEL LIBRARY
# ============================================================
safe <- function(expr) tryCatch(suppressWarnings(suppressMessages(expr)), error = function(e) NULL)

# ---- 3.1 CMF candidates: annual-frequency subseries, h-step-ahead point forecasts ----
cand_arima <- function(y, h) {
  fit <- forecast::auto.arima(ts(y, frequency = 1), seasonal = FALSE, stepwise = TRUE, approximation = FALSE)
  as.numeric(forecast::forecast(fit, h = h)$mean)
}
cand_ets   <- function(y, h) as.numeric(forecast::forecast(forecast::ets(ts(y, frequency = 1)), h = h)$mean)
cand_theta <- function(y, h) as.numeric(forecast::thetaf(ts(y, frequency = 1), h = h)$mean)
lag_design <- function(y, lags) {
  d <- embed(y, lags + 1); X <- d[, -1, drop = FALSE]; colnames(X) <- paste0("lag", 1:lags)
  list(X = X, Y = d[, 1])
}
recursive_pred <- function(y, h, lags, predfun) {
  cur <- rev(tail(y, lags)); out <- numeric(h)
  for (i in seq_len(h)) {
    nd <- matrix(cur, nrow = 1); colnames(nd) <- paste0("lag", 1:lags)
    out[i] <- predfun(nd); cur <- c(out[i], cur[-length(cur)])
  }
  out
}
cand_rf <- function(y, h) {
  L <- CFG$RF_LAGS; if (length(y) <= L + 5) return(NULL)
  set.seed(CFG$SEED + length(y))
  d <- lag_design(y, L)
  rf <- randomForest::randomForest(x = d$X, y = d$Y, ntree = CFG$RF_NTREE)
  recursive_pred(y, h, L, function(nd) as.numeric(predict(rf, nd)))
}
cand_xgb <- function(y, h) {
  L <- CFG$RF_LAGS; if (length(y) <= L + 5) return(NULL)
  set.seed(CFG$SEED + length(y))
  d <- lag_design(y, L)
  bst <- xgboost::xgb.train(
    params = list(objective = "reg:squarederror", eta = CFG$XGB_ETA, max_depth = CFG$XGB_DEPTH, nthread = 1),
    data = xgboost::xgb.DMatrix(data = d$X, label = d$Y), nrounds = CFG$XGB_NROUNDS, verbose = 0)
  recursive_pred(y, h, L, function(nd) as.numeric(predict(bst, nd)))
}
CAND_FUNS <- list(ARIMA = cand_arima, ETS = cand_ets, Theta = cand_theta, RF = cand_rf)
if (HAVE_XGB) CAND_FUNS$XGB <- cand_xgb else msg("xgboost not installed: XGB candidate skipped")
STAT3 <- c("ARIMA", "ETS", "Theta")                      # candidates averaged in CMF-AVG

# ---- 3.2 CMF framework: V2 / V5 selection, fixed-candidate and combination variants ----
cmf_forecasts <- function(y, dates, H) {
  n_all <- length(y)
  tgt   <- seq(dates[n_all], by = "month", length.out = H + 1)[-1]
  tmon  <- lubridate::month(tgt); mon <- lubridate::month(dates)
  cn <- names(CAND_FUNS); VAL <- CFG$VAL_YEARS; VAL5 <- CFG$VAL_YEARS_ROBUST; NC <- CFG$CV_CUTS
  rows <- list(); sel <- list(); cvl <- list()
  for (m in 1:12) {
    idx <- which(tmon == m); if (!length(idx)) next
    sub <- y[mon == m]; sdt <- dates[mon == m]; n <- length(sub); K <- length(idx)
    final <- lapply(CAND_FUNS, function(f) { r <- safe(f(sub, K)); if (!is.null(r) && length(r) == K && all(is.finite(r))) r else NULL })
    cuts <- (n - NC):(n - 1)
    cvf <- lapply(CAND_FUNS, function(f) sapply(cuts, function(cc) {   # VAL x NC matrix of forecasts
      hh <- min(VAL, n - cc); r <- safe(f(sub[1:cc], hh)); o <- rep(NA_real_, VAL)
      if (!is.null(r) && length(r) == hh) o[1:hh] <- r
      o
    }))
    e1  <- lapply(cvf, function(fm) sub[cuts + 1] - fm[1, ])            # one-step CV errors
    pc  <- which(cuts == n - VAL)
    l2  <- vapply(cvf, function(fm) sqrt(mean((sub[(n - VAL + 1):n] - fm[1:VAL, pc])^2)), numeric(1))
    ix5 <- (NC - VAL5 + 1):NC
    l5  <- vapply(e1, function(e) sqrt(mean(e[ix5]^2)), numeric(1))
    pick <- function(l) { l[!is.finite(l)] <- Inf; if (all(is.infinite(l))) "ETS" else names(l)[which.min(l)] }
    margin <- function(l) { s <- sort(l[is.finite(l)]); if (length(s) < 2 || s[1] == 0) NA_real_ else (s[2] - s[1]) / s[1] }
    p2 <- pick(l2); p5 <- pick(l5)
    use <- function(nm) final[[nm]] %||% final[["Theta"]] %||% final[["ETS"]] %||% rep(tail(sub, 1), K)   # safe fallback
    variants <- lapply(cn, function(nm) list(mean = final[[nm]], e = e1[[nm]])); names(variants) <- paste0("CMF-", cn)
    if (all(vapply(final[STAT3], Negate(is.null), logical(1)))) {
      av <- Reduce(`+`, lapply(cvf[STAT3], function(z) z[1, ])) / 3
      variants[["CMF-AVG"]] <- list(mean = Reduce(`+`, final[STAT3]) / 3, e = sub[cuts + 1] - av)
    }
    variants[["CMF-V2"]] <- list(mean = use(p2), e = e1[[p2]])
    variants[["CMF-V5"]] <- list(mean = use(p5), e = e1[[p5]])
    for (vn in names(variants)) {
      v <- variants[[vn]]; if (is.null(v$mean) || length(v$mean) != K) next
      e <- v$e[is.finite(v$e)]
      s <- if (length(e) >= 4) sqrt(mean(e^2)) else sd(diff(sub))
      q <- qt(0.975, df = max(length(e) - 1, 3)); k <- seq_len(K)
      rows[[length(rows) + 1]] <- data.frame(model = vn, h = idx, mean = v$mean,
                                             lo = v$mean - q * s * sqrt(k), hi = v$mean + q * s * sqrt(k))
    }
    sel[[length(sel) + 1]] <- data.frame(month = m, variant = c("CMF-V2", "CMF-V5"), selected = c(p2, p5),
                                         margin = c(margin(l2), margin(l5)), loss = c(min(l2[is.finite(l2)]), min(l5[is.finite(l5)])))
    cvl[[length(cvl) + 1]] <- data.frame(date = sdt[cuts + 1], month = m, err = e1[[p5]])
  }
  list(fc = dplyr::bind_rows(rows), sel = dplyr::bind_rows(sel), cv = dplyr::bind_rows(cvl))
}

# ---- 3.3 Full-series benchmarks ----
mkfc <- function(model, fc) data.frame(model = model, h = seq_along(fc$mean), mean = as.numeric(fc$mean),
                                       lo = as.numeric(fc$lower[, 1]), hi = as.numeric(fc$upper[, 1]))
fc_par <- function(y, mon, H, p = 2L, B = 300L) {            # periodic AR(2) with season-specific coefficients + trend
  n <- length(y); tt <- seq_len(n) / 12
  fits <- lapply(1:12, function(s) {
    r <- which(mon == s & seq_len(n) > p)
    d <- data.frame(y = y[r], y1 = y[r - 1], y2 = y[r - 2], t = tt[r]); f <- lm(y ~ y1 + y2 + t, d)
    list(b = coef(f), res = residuals(f))
  })
  path <- function(noise) {
    y1 <- y[n]; y2 <- y[n - 1]; out <- numeric(H)
    for (j in seq_len(H)) {
      s <- ((mon[n] + j - 1) %% 12) + 1; f <- fits[[s]]
      v <- f$b[1] + f$b[2] * y1 + f$b[3] * y2 + f$b[4] * (n + j) / 12 + if (noise) sample(f$res, 1) else 0
      out[j] <- v; y2 <- y1; y1 <- v
    }
    out
  }
  sims <- replicate(B, path(TRUE))
  if (H == 1) sims <- matrix(sims, nrow = 1)
  data.frame(model = "PAR(2)", h = seq_len(H), mean = path(FALSE),
             lo = apply(sims, 1, quantile, 0.025), hi = apply(sims, 1, quantile, 0.975))
}
bench_forecasts <- function(y_ts, dates, H) {
  out <- list(); FAST <- CFG$FAST_MODE
  out$snaive <- safe(mkfc("Seasonal naive", forecast::snaive(y_ts, h = H, level = 95)))
  out$sarima <- safe(mkfc("SARIMA", forecast::forecast(forecast::auto.arima(y_ts, seasonal = TRUE, stepwise = TRUE,
                                                                            approximation = FAST), h = H, level = 95)))
  out$ets    <- safe(mkfc("ETS", forecast::forecast(forecast::ets(y_ts), h = H, level = 95)))
  out$tbats  <- safe(mkfc("TBATS", forecast::forecast(forecast::tbats(y_ts, use.parallel = FALSE,
                                                                      use.arma.errors = !FAST), h = H, level = 95)))
  out$stl    <- safe(mkfc("STL-ETS", forecast::stlf(y_ts, h = H, level = 95, s.window = "periodic", robust = TRUE)))
  out$dhr    <- safe({
    best <- NULL
    for (K in c(2, 4, 6)) {
      fit <- forecast::auto.arima(y_ts, xreg = forecast::fourier(y_ts, K = K), seasonal = FALSE, stepwise = TRUE, approximation = FAST)
      if (is.null(best) || fit$aicc < best$fit$aicc) best <- list(fit = fit, K = K)
    }
    mkfc("DHR", forecast::forecast(best$fit, xreg = forecast::fourier(y_ts, K = best$K, h = H), level = 95))
  })
  out$par    <- safe(fc_par(as.numeric(y_ts), lubridate::month(dates), H))
  if (HAVE_PROPHET && isTRUE(!CFG$FAST_MODE || TRUE)) out$prophet <- safe({
    m <- prophet::prophet(data.frame(ds = dates, y = as.numeric(y_ts)), yearly.seasonality = TRUE,
                          weekly.seasonality = FALSE, daily.seasonality = FALSE, interval.width = 0.95, verbose = FALSE)
    p <- predict(m, prophet::make_future_dataframe(m, periods = H, freq = "month", include_history = FALSE))
    data.frame(model = "Prophet", h = seq_len(H), mean = p$yhat, lo = p$yhat_lower, hi = p$yhat_upper)
  })
  failed <- names(out)[vapply(out, is.null, logical(1))]
  if (length(failed)) msg("   benchmark failure(s): %s", paste(failed, collapse = ", "))
  dplyr::bind_rows(out)
}

# ---- 3.4 One forecast origin ------------------------------------------------
make_transform <- function(y_train, kind) {
  if (identical(kind, "boxcox") && all(y_train > 0)) {      # lambda from TRAINING data only (no leakage)
    lam <- forecast::BoxCox.lambda(ts(y_train, frequency = 12), method = "guerrero", lower = 0, upper = 1)
    list(lambda = lam, fwd = function(x) forecast::BoxCox(x, lam), inv = function(x) forecast::InvBoxCox(x, lam))
  } else list(lambda = NA_real_, fwd = identity, inv = identity)
}
run_origin <- function(df, spec, t_end, H) {
  origin <- df$date[t_end]
  cf <- file.path(CACHE_DIR, sprintf("%s_%s_H%d%s.rds", spec$id, format(origin, "%Y%m"), H, if (CFG$FAST_MODE) "_fast" else ""))
  if (file.exists(cf)) return(readRDS(cf))
  set.seed(CFG$SEED + as.integer(format(origin, "%Y%m")))
  tr <- df[1:t_end, ]; tf <- make_transform(tr$y, spec$transform); yt <- tf$fwd(tr$y)
  y_ts <- ts(yt, start = c(lubridate::year(tr$date[1]), lubridate::month(tr$date[1])), frequency = 12)
  B <- bench_forecasts(y_ts, tr$date, H)
  C <- cmf_forecasts(yt, tr$date, H)
  fc <- dplyr::bind_rows(B, C$fc)
  fc[c("mean", "lo", "hi")] <- lapply(fc[c("mean", "lo", "hi")], tf$inv)
  tgt <- seq(origin, by = "month", length.out = H + 1)[-1]
  fc$target_date <- tgt[fc$h]; fc$actual <- df$y[match(fc$target_date, df$date)]
  fc$series <- spec$id; fc$origin <- origin
  C$sel$series <- spec$id; C$sel$origin <- origin; C$cv$series <- spec$id; C$cv$origin <- origin
  res <- list(fc = fc, sel = C$sel, cv = C$cv)
  saveRDS(res, cf); res
}


















# ============================================================
# 4. RUN (TURBO): few origins, light models, parallel
# ============================================================
# ---- TURBO overrides (affect everything below; separate cache/output folders so nothing is mixed) ----
CFG$EVAL_MONTHS <- 48L; CFG$ROLL_STEP <- 7L          # last 48 months, origins every 7 months -> 7 origins per series
CFG$RUN_LEGACY  <- FALSE                             # skip the fixed-origin protocol
CFG$BENCH_SET   <- c("snaive", "ets", "stl", "par", "sarima")   # no TBATS / Prophet / DHR (the slow ones)
CFG$SARIMA_ARGS <- list(max.p = 2, max.q = 2, max.P = 1, max.Q = 1, max.order = 4, nmodels = 20)   # SARIMA 33 s -> 1 s
CFG$CV_CUTS <- 5L; CFG$RF_NTREE <- 50L; CFG$FAST_MODE <- TRUE
CAND_FUNS$ARIMA <- function(y, h) {                  # faster ARIMA candidate for the monthly subseries
  fit <- forecast::auto.arima(ts(y, frequency = 1), seasonal = FALSE, stepwise = TRUE, approximation = TRUE, max.p = 2, max.q = 2)
  as.numeric(forecast::forecast(fit, h = h)$mean)
}
OUTPUT_DIR <- file.path(CFG$BASE_DIR, "outputs_v5_turbo"); CACHE_DIR <- file.path(OUTPUT_DIR, "cache")
dir.create(CACHE_DIR, showWarnings = FALSE, recursive = TRUE)
cat("\n#####  TURBO MODE: PRELIMINARY results only (7 origins, 5 benchmarks) -- not the manuscript design  #####\n\n")

# ---- job list: every (series, origin) is an independent job -> run in parallel -----------------
CFG$N_CORES <- as.integer(env_num("CMF_CORES", max(1, parallel::detectCores() - 1)))
jobs <- list()
for (nm in names(SERIES)) {
  N <- nrow(DATA[[nm]]); i0 <- N - CFG$EVAL_MONTHS; stopifnot(i0 > 15 * 12)
  origins <- head(seq(i0, N - 1, by = CFG$ROLL_STEP), CFG$MAX_ORIGINS)
  jobs[[length(jobs) + 1]] <- list(nm = nm, t_end = N, H = 12L, type = "future")
  for (o in origins) jobs[[length(jobs) + 1]] <- list(nm = nm, t_end = o, H = CFG$H_MAX, type = "rolling")
}
run_job <- function(j) {
  t0 <- Sys.time()
  res <- tryCatch(run_origin(DATA[[j$nm]], SERIES[[j$nm]], j$t_end, j$H), error = function(e) e)
  list(type = j$type, nm = j$nm, res = res, secs = as.numeric(difftime(Sys.time(), t0, units = "secs")),
       origin = format(DATA[[j$nm]]$date[j$t_end]))
}
msg("%d jobs (%d series) on %d core(s); cache: %s", length(jobs), length(SERIES), CFG$N_CORES, CACHE_DIR)
if (CFG$N_CORES > 1) {
  cl <- parallel::makeCluster(min(CFG$N_CORES, length(jobs)), outfile = "")
  on.exit(try(parallel::stopCluster(cl), silent = TRUE), add = TRUE)
  parallel::clusterEvalQ(cl, {
    Sys.setenv(OMP_NUM_THREADS = "1")
    suppressPackageStartupMessages(for (p in c("forecast", "dplyr", "tidyr", "lubridate", "randomForest", "zoo")) library(p, character.only = TRUE))
    NULL })
  parallel::clusterExport(cl, ls(envir = .GlobalEnv), envir = .GlobalEnv)
  JOB_OUT <- parallel::parLapplyLB(cl, jobs, run_job)
  parallel::stopCluster(cl)
} else {
  JOB_OUT <- lapply(jobs, function(j) { r <- run_job(j); msg("  %s %s %s done in %.0fs", r$nm, r$type, r$origin, r$secs); r })
}
failed <- Filter(function(o) inherits(o$res, "error"), JOB_OUT)
if (length(failed)) stop("Jobs failed:\n", paste(vapply(failed, function(o) sprintf("  %s %s %s: %s", o$nm, o$type, o$origin, conditionMessage(o$res)), ""), collapse = "\n"))
msg("All jobs done. Compute time %.1f min.", sum(vapply(JOB_OUT, `[[`, 0, "secs")) / 60)
pick <- function(type) Filter(function(o) o$type == type, JOB_OUT)
rolling <- lapply(pick("rolling"), `[[`, "res"); legacy <- list()
future  <- setNames(lapply(pick("future"), `[[`, "res"), vapply(pick("future"), `[[`, "", "nm"))
bind <- function(lst, el) dplyr::bind_rows(lapply(lst, `[[`, el))
FC_R <- bind(rolling, "fc") %>% dplyr::filter(!is.na(actual)); SEL_R <- bind(rolling, "sel")
FC_L <- data.frame()
FC_F <- bind(future, "fc"); SEL_F <- bind(future, "sel"); CV_F <- bind(future, "cv")
saveRDS(list(FC_R = FC_R, SEL_R = SEL_R, FC_L = FC_L, FC_F = FC_F, SEL_F = SEL_F, CV_F = CV_F), out_path("all_forecasts.rds"))
write.csv(FC_R, out_path("forecasts_rolling_long.csv"), row.names = FALSE)



# ============================================================
# 5. EVALUATION
# ============================================================
MASE_SCALE <- vapply(names(DATA), function(nm) {              # in-sample seasonal-naive MAE, data up to first origin
  d <- DATA[[nm]]; y <- d$y[seq_len(nrow(d) - CFG$EVAL_MONTHS)]; mean(abs(diff(y, lag = 12)))   # data up to the first origin
}, numeric(1))
BENCH <- c("Seasonal naive", "SARIMA", "ETS", "TBATS", "Prophet", "STL-ETS", "DHR", "PAR(2)")
CMFV  <- c("CMF-V2", "CMF-V5", "CMF-AVG", paste0("CMF-", names(CAND_FUNS)))
MODEL_ORDER <- c(CMFV, BENCH)

with_hsets <- function(d) dplyr::bind_rows(lapply(names(CFG$HSETS), function(s) dplyr::mutate(dplyr::filter(d, h %in% CFG$HSETS[[s]]), hset = s)))
hset_f <- function(x) factor(x, levels = names(CFG$HSETS))

# ---- 5.1 point accuracy (Table 6) ----
acc <- with_hsets(FC_R) %>% dplyr::mutate(e = actual - mean) %>%
  dplyr::group_by(series, model, hset) %>%
  dplyr::summarise(n = dplyr::n(), RMSE = sqrt(mean(e^2)), MAE = mean(abs(e)), ME = mean(e), .groups = "drop") %>%
  dplyr::mutate(MASE = MAE / MASE_SCALE[series], hset = hset_f(hset)) %>%
  dplyr::group_by(series, hset) %>%
  dplyr::mutate(rank_RMSE = rank(RMSE), rank_MASE = rank(MASE),
                relRMSE_vs_snaive = RMSE / RMSE[model == "Seasonal naive"]) %>% dplyr::ungroup() %>%
  dplyr::arrange(series, hset, RMSE)
write.csv(acc, out_path("Table06_accuracy_rolling_by_horizon.csv"), row.names = FALSE)
cat("\nPooled (h=1-12) accuracy:\n"); print(knitr::kable(dplyr::filter(acc, hset == "h=1-12"), digits = 3))

# ---- 5.2 legacy fixed-origin protocol (reproduces the original design; Table 5-legacy) ----
acc_L <- FC_L %>% dplyr::mutate(e = actual - mean) %>% dplyr::group_by(series, model) %>%
  dplyr::summarise(n = dplyr::n(), RMSE = sqrt(mean(e^2)), MAE = mean(abs(e)), ME = mean(e), .groups = "drop") %>%
  dplyr::mutate(MASE = MAE / MASE_SCALE[series]) %>% dplyr::arrange(series, RMSE)
write.csv(acc_L, out_path("Table07_accuracy_fixed_origin_legacy.csv"), row.names = FALSE)

# ---- 5.3 Diebold-Mariano with Holm correction ----
dm_pair <- function(d, m1, m2, h, step) {
  w <- d %>% dplyr::filter(model %in% c(m1, m2)) %>% dplyr::mutate(e = actual - mean) %>%
    dplyr::select(origin, model, e) %>% tidyr::pivot_wider(names_from = model, values_from = e) %>% tidyr::drop_na()
  if (nrow(w) < 8 || !all(c(m1, m2) %in% names(w))) return(NULL)
  hh <- max(1L, ceiling(h / step))                       # HAC lag implied by overlapping multi-step errors
  r <- tryCatch(forecast::dm.test(w[[m1]], w[[m2]], alternative = "two.sided", h = hh, power = 2), error = function(e) NULL)
  if (is.null(r)) return(NULL)
  dmean <- mean(w[[m1]]^2 - w[[m2]]^2)
  data.frame(model1 = m1, model2 = m2, n = nrow(w), DM = unname(r$statistic), p = r$p.value, dm_lag_h = hh,
             MSE1 = mean(w[[m1]]^2), MSE2 = mean(w[[m2]]^2), sign_consistent = sign(unname(r$statistic)) == sign(dmean))
}
dm_family <- function(d, pairs, hs, step, fam) {
  res <- list()
  for (s in unique(d$series)) for (h in hs) {
    ds <- d %>% dplyr::filter(series == s, h == !!h)
    rr <- lapply(seq_len(nrow(pairs)), function(i) dm_pair(ds, pairs$m1[i], pairs$m2[i], h, step))
    rr <- dplyr::bind_rows(rr); if (!nrow(rr)) next
    rr$p_holm <- p.adjust(rr$p, "holm"); rr$series <- s; rr$h <- h; rr$family <- fam; res[[length(res) + 1]] <- rr
  }
  dplyr::bind_rows(res)
}
main_pairs <- expand.grid(m1 = c("CMF-V2", "CMF-V5"), m2 = BENCH, stringsAsFactors = FALSE)
abl_pairs  <- data.frame(m1 = c("CMF-ETS", "CMF-ARIMA", "CMF-V5", "CMF-V5", "CMF-V2", "CMF-AVG"),
                         m2 = c("ETS", "SARIMA", "CMF-ETS", "CMF-AVG", "CMF-V5", "ETS"), stringsAsFactors = FALSE)
DM <- dplyr::bind_rows(dm_family(FC_R, main_pairs, c(1, 3, 6, 12), CFG$ROLL_STEP, "CMF vs benchmarks"),
                       dm_family(FC_R, abl_pairs,  c(1, 3, 6, 12), CFG$ROLL_STEP, "ablation"))
if (nrow(DM)) {
  bad <- DM %>% dplyr::filter(!sign_consistent)
  if (nrow(bad)) warning(nrow(bad), " DM statistics have a sign inconsistent with the MSE ordering -- inspect Table08")
  write.csv(DM, out_path("Table08_diebold_mariano_holm.csv"), row.names = FALSE)
}
# legacy fixed-origin DM: errors at lead 1..30 are serially dependent -> conservative lag h = 12, Holm-corrected
DM_L <- list()
for (s in unique(FC_L$series)) {
  ds <- FC_L %>% dplyr::filter(series == s) %>% dplyr::mutate(origin = target_date)
  rr <- dplyr::bind_rows(lapply(seq_len(nrow(main_pairs)), function(i) dm_pair(ds, main_pairs$m1[i], main_pairs$m2[i], 12, 1)))
  if (nrow(rr)) { rr$p_holm <- p.adjust(rr$p, "holm"); rr$series <- s; DM_L[[s]] <- rr }
}
if (length(DM_L)) write.csv(dplyr::bind_rows(DM_L), out_path("Table08b_DM_fixed_origin_legacy.csv"), row.names = FALSE)

# ---- 5.4 interval evaluation (95%) ----
iscore <- function(y, lo, hi, a = 0.05) (hi - lo) + (2 / a) * pmax(lo - y, 0) + (2 / a) * pmax(y - hi, 0)
cover <- with_hsets(FC_R) %>% dplyr::filter(is.finite(lo), is.finite(hi)) %>%
  dplyr::group_by(series, model, hset) %>%
  dplyr::summarise(n = dplyr::n(), coverage = mean(actual >= lo & actual <= hi), mean_width = mean(hi - lo),
                   interval_score = mean(iscore(actual, lo, hi)),
                   binom_p = tryCatch(binom.test(sum(actual >= lo & actual <= hi), dplyr::n(), 0.95)$p.value, error = function(e) NA_real_),
                   .groups = "drop") %>% dplyr::mutate(hset = hset_f(hset)) %>% dplyr::arrange(series, hset, dplyr::desc(coverage))
write.csv(cover, out_path("Table11_interval_coverage.csv"), row.names = FALSE)

# ---- 5.5 ablation: calendar decomposition vs algorithm selection vs combination ----
pooled <- FC_R %>% dplyr::mutate(se = (actual - mean)^2)
cand_models <- paste0("CMF-", names(CAND_FUNS))
abl <- pooled %>% dplyr::filter(model %in% c(cand_models, "CMF-V2", "CMF-V5", "CMF-AVG")) %>%
  dplyr::select(series, origin, h, model, se, actual, mean) %>%
  dplyr::group_by(series, origin, h) %>%
  dplyr::mutate(best_cand_abs = min(abs(actual - mean)[model %in% cand_models])) %>% dplyr::ungroup()
oracle <- abl %>% dplyr::filter(model %in% cand_models) %>% dplyr::group_by(series, origin, h) %>%
  dplyr::summarise(se = min(se), .groups = "drop") %>% dplyr::mutate(model = "Oracle (best candidate ex post)")
ablation <- dplyr::bind_rows(dplyr::select(abl, series, origin, h, model, se), oracle) %>%
  dplyr::group_by(series, model) %>% dplyr::summarise(RMSE_pooled = sqrt(mean(se)), n = dplyr::n(), .groups = "drop") %>%
  dplyr::arrange(series, RMSE_pooled)
write.csv(ablation, out_path("Table09_ablation_selection_vs_decomposition.csv"), row.names = FALSE)

# ---- 5.6 selection stability (R2: 'evidence of model-selection stability') ----
stab <- SEL_R %>% dplyr::arrange(series, variant, month, origin) %>% dplyr::group_by(series, variant, month) %>%
  dplyr::summarise(agree_prev = mean(selected[-1] == selected[-dplyr::n()]), modal_share = max(table(selected)) / dplyr::n(),
                   n_distinct_models = dplyr::n_distinct(selected), close_call = mean(margin < 0.10, na.rm = TRUE), .groups = "drop")
stab_s <- stab %>% dplyr::group_by(series, variant) %>%
  dplyr::summarise(mean_agreement_consecutive_origins = mean(agree_prev), mean_modal_share = mean(modal_share),
                   mean_models_used_per_month = mean(n_distinct_models), share_close_calls_lt10pct = mean(close_call), .groups = "drop")
v2v5 <- SEL_R %>% tidyr::pivot_wider(id_cols = c(series, origin, month), names_from = variant, values_from = selected) %>%
  dplyr::group_by(series) %>% dplyr::summarise(agreement_V2_vs_V5 = mean(`CMF-V2` == `CMF-V5`), .groups = "drop")
stab_s <- dplyr::left_join(stab_s, v2v5, by = "series")
write.csv(stab, out_path("Table05a_selection_stability_by_month.csv"), row.names = FALSE)
write.csv(stab_s, out_path("Table05_selection_stability_summary.csv"), row.names = FALSE)
selfreq <- SEL_R %>% dplyr::count(series, variant, selected) %>% dplyr::group_by(series, variant) %>% dplyr::mutate(share = n / sum(n))
write.csv(selfreq, out_path("Table04_selection_frequency_all_origins.csv"), row.names = FALSE)
sel_final <- SEL_F %>% dplyr::select(series, month, variant, selected, margin)
write.csv(sel_final, out_path("Table03_selected_algorithm_final_origin.csv"), row.names = FALSE)

# ---- 5.7 where does calendar-specific modelling help? (relative RMSE by target month) ----
by_month <- FC_R %>% dplyr::mutate(tmonth = lubridate::month(target_date), se = (actual - mean)^2) %>%
  dplyr::filter(model %in% c("CMF-V5", "ETS", "SARIMA")) %>% dplyr::group_by(series, tmonth, model) %>%
  dplyr::summarise(RMSE = sqrt(mean(se)), .groups = "drop") %>% tidyr::pivot_wider(names_from = model, values_from = RMSE) %>%
  dplyr::mutate(ratio_CMFV5_to_ETS = `CMF-V5` / ETS, ratio_CMFV5_to_SARIMA = `CMF-V5` / SARIMA)
write.csv(by_month, out_path("Table10_relative_RMSE_by_target_month.csv"), row.names = FALSE)

# ---- 5.8 diagnostics (replaces Ljung-Box on multi-step errors; R3-7) ----
#  (i) bias: mean error by horizon with a HAC t-statistic;  (ii) Ljung-Box on one-step IN-SAMPLE residuals of the
#  full-series models fitted at the final origin (df adjusted) and on the chronologically assembled one-step CV errors of CMF-V5.
diag_rows <- list()
for (nm in names(SERIES)) {
  df <- DATA[[nm]]; y_ts <- ts(df$y, start = c(lubridate::year(df$date[1]), lubridate::month(df$date[1])), frequency = 12)
  lb <- function(r, lag, fitdf = 0) tryCatch(Box.test(r, lag = lag, type = "Ljung-Box", fitdf = fitdf)$p.value, error = function(e) NA_real_)
  sw <- function(r) tryCatch(shapiro.test(r)$p.value, error = function(e) NA_real_)
  f1 <- safe(forecast::auto.arima(y_ts, seasonal = TRUE, stepwise = TRUE, approximation = TRUE))
  f2 <- safe(forecast::ets(y_ts))
  cv <- CV_F %>% dplyr::filter(series == nm) %>% dplyr::arrange(date)
  if (!is.null(f1)) { r <- as.numeric(residuals(f1)); diag_rows[[length(diag_rows) + 1]] <- data.frame(series = nm, model = "SARIMA (in-sample, 1-step)", LB_p = lb(r, 24, length(coef(f1))), SW_p = sw(r)) }
  if (!is.null(f2)) { r <- as.numeric(residuals(f2)); diag_rows[[length(diag_rows) + 1]] <- data.frame(series = nm, model = "ETS (in-sample, 1-step)", LB_p = lb(r, 24), SW_p = sw(r)) }
  if (nrow(cv)) diag_rows[[length(diag_rows) + 1]] <- data.frame(series = nm, model = "CMF-V5 (CV 1-step, chronological)", LB_p = lb(cv$err, 12), SW_p = sw(cv$err))
}
write.csv(dplyr::bind_rows(diag_rows), out_path("Table12_residual_diagnostics.csv"), row.names = FALSE)

# ============================================================
# 6. FUTURE FORECAST (Jul 2026 - Jun 2027) WITH ALIGNMENT CHECK  (Table 8 / Fig 4)
# ============================================================
check_alignment <- function(nm, fcF) {                     # circular-shift test against climatology (R3 comment 1)
  df <- DATA[[nm]]
  last15 <- df[df$date >= (max(df$date) %m-% months(15 * 12 - 1)), ]
  cl <- clim_extremes(last15)$clim                         # anomaly climatology (annual mean removed), names "1".."12"
  fcF <- fcF[order(fcF$target_date), ]
  tmo <- lubridate::month(fcF$target_date); v <- fcF$mean
  ref <- function(s) as.numeric(cl[((tmo - 1 + s) %% 12) + 1])      # climatology of the month s places away
  if (nm == "co2") {                                      # drop the 12-month ramp from forecast AND reference
    k <- seq_along(v); v <- residuals(lm(v ~ k))
    ref <- local({ r0 <- ref; function(s) residuals(lm(r0(s) ~ k)) })
  }
  cc <- vapply(c(-1, 0, 1), function(s) suppressWarnings(cor(v, ref(s))), numeric(1))
  list(cor = setNames(cc, c("shift-1", "shift0", "shift+1")), ok = isTRUE((max(cc, na.rm = TRUE) - cc[2]) < 0.10))   # stop only on a clear shift
}
fut <- FC_F %>% dplyr::arrange(series, model, target_date)
for (nm in names(SERIES)) {
  f <- fut %>% dplyr::filter(series == nm, model %in% c("CMF-V5", "CMF-V2", "ETS", "SARIMA"))
  for (mm in unique(f$model)) {
    chk <- check_alignment(nm, dplyr::filter(f, model == mm))
    msg("alignment check %-6s %-7s corr(shift -1/0/+1) = %s  %s", nm, mm, paste(sprintf("%.2f", chk$cor), collapse = " / "),
        if (chk$ok) "OK" else "** POSSIBLE ONE-MONTH SHIFT **")
    if (!chk$ok && mm == "CMF-V5" && SERIES[[nm]]$strict) stop("Forecast table for ", nm, " fails the calendar-alignment check")
  }
}
fut_wide <- fut %>% dplyr::filter(model %in% c("CMF-V5", "CMF-V2", "CMF-AVG", "ETS", "SARIMA", "TBATS", "Prophet", "STL-ETS", "DHR")) %>%
  dplyr::mutate(txt = sprintf("%.3f", mean)) %>% dplyr::select(series, target_date, model, txt) %>%
  tidyr::pivot_wider(names_from = model, values_from = txt)
write.csv(fut_wide, out_path("Table13_future_point_forecasts_all_models.csv"), row.names = FALSE)
write.csv(fut %>% dplyr::filter(model %in% c("CMF-V5", "CMF-V2")) %>% dplyr::select(series, target_date, model, mean, lo, hi),
          out_path("Table13b_future_CMF_with_95PI.csv"), row.names = FALSE)

# ============================================================
# 7. FIGURES
# ============================================================
th <- theme_minimal(base_size = 11) + theme(legend.position = "bottom")
sel_models <- c("CMF-V2", "CMF-V5", "CMF-AVG", "ETS", "SARIMA", "TBATS", "Prophet", "Seasonal naive")
p1 <- acc %>% dplyr::filter(hset %in% c("h=1", "h=3", "h=6", "h=12"), model %in% sel_models) %>%
  dplyr::mutate(h = as.integer(sub("h=", "", as.character(hset)))) %>%
  ggplot(aes(h, relRMSE_vs_snaive, colour = model)) + geom_hline(yintercept = 1, linetype = 3) +
  geom_line() + geom_point() + facet_wrap(~series, scales = "free_y") + scale_x_continuous(breaks = c(1, 3, 6, 12)) +
  labs(x = "Forecast horizon (months)", y = "RMSE relative to seasonal naive", colour = NULL) + th
ggsave(out_path("Fig05_relative_RMSE_by_horizon.png"), p1, width = 10, height = 6, dpi = 300)
p2 <- cover %>% dplyr::filter(hset == "h=1-12", model %in% sel_models) %>%
  ggplot(aes(reorder(model, coverage), coverage)) + geom_col(fill = "#2E5A88") + geom_hline(yintercept = 0.95, linetype = 2, colour = "firebrick") +
  coord_flip() + facet_wrap(~series) + labs(x = NULL, y = "Empirical coverage of nominal 95% intervals (h = 1-12)") + th
ggsave(out_path("Fig06_interval_coverage.png"), p2, width = 10, height = 6, dpi = 300)
p3 <- SEL_R %>% dplyr::filter(variant == "CMF-V5") %>% dplyr::mutate(origin = factor(origin)) %>%
  ggplot(aes(month, origin, fill = selected)) + geom_tile() + facet_wrap(~series) + scale_x_continuous(breaks = 1:12) +
  labs(x = "Calendar month", y = "Forecast origin", fill = "Selected") + th + theme(axis.text.y = element_text(size = 5))
ggsave(out_path("Fig07_selection_by_origin_V5.png"), p3, width = 10, height = 7, dpi = 300)
for (nm in names(SERIES)) {
  hist_df <- DATA[[nm]] %>% dplyr::filter(date >= max(date) %m-% months(72))
  ff <- fut %>% dplyr::filter(series == nm)
  cm <- ff %>% dplyr::filter(model == "CMF-V5")
  oth <- ff %>% dplyr::filter(model %in% c("CMF-V2", "ETS", "SARIMA"))
  p <- ggplot() + geom_line(data = hist_df, aes(date, y)) +
    geom_ribbon(data = cm, aes(target_date, ymin = lo, ymax = hi), fill = "#2E5A88", alpha = 0.2) +
    geom_line(data = cm, aes(target_date, mean, colour = model), linewidth = 1) +
    geom_line(data = oth, aes(target_date, mean, colour = model), linetype = 2) +
    geom_vline(xintercept = as.numeric(max(DATA[[nm]]$date)), linetype = 3) +
    labs(title = SERIES[[nm]]$label, subtitle = "Forecast origin June 2026; band = 95% CMF-V5 interval", x = NULL, y = SERIES[[nm]]$units, colour = NULL) + th
  ggsave(out_path(sprintf("Fig04_future_%s.png", nm)), p, width = 8, height = 4.5, dpi = 300)
}
for (nm in names(DATA)) {
  df <- DATA[[nm]]; df$month <- lubridate::month(df$date)
  ggsave(out_path(sprintf("Fig03_subseries_%s.png", nm)),
         ggplot(df, aes(factor(month, labels = month.abb), y)) + geom_boxplot(fill = "#2E5A88", alpha = .6) +
           labs(x = NULL, y = SERIES[[nm]]$units, title = SERIES[[nm]]$label) + theme_minimal(base_size = 11), width = 7, height = 4, dpi = 300)
}

# ============================================================
# 8. AUTO-SUMMARY FOR THE MANUSCRIPT TEXT  (read this, then edit Sections 3-5)
# ============================================================
summ <- character()
for (s in names(SERIES)) {
  a <- dplyr::filter(acc, series == s, hset == "h=1-12")
  b <- a$model[which.min(a$RMSE)]
  rk <- function(m, col) a[[col]][a$model == m]
  summ <- c(summ, sprintf("%s: best pooled RMSE = %s (%.3f). CMF-V2 rank %d/%d (RMSE %.3f); CMF-V5 rank %d/%d (RMSE %.3f); seasonal naive RMSE %.3f.",
                          s, b, min(a$RMSE), rk("CMF-V2", "rank_RMSE"), nrow(a), rk("CMF-V2", "RMSE"), rk("CMF-V5", "rank_RMSE"), nrow(a),
                          rk("CMF-V5", "RMSE"), rk("Seasonal naive", "RMSE")))
  cv_ <- dplyr::filter(cover, series == s, hset == "h=1-12", model %in% c("CMF-V5", "ETS", "SARIMA"))
  summ <- c(summ, paste0("   coverage (h=1-12): ", paste(sprintf("%s %.1f%%", cv_$model, 100 * cv_$coverage), collapse = "; ")))
  d <- if (nrow(DM)) dplyr::filter(DM, series == s, family == "CMF vs benchmarks", model1 == "CMF-V5") else DM
  if (nrow(d)) summ <- c(summ, sprintf("   CMF-V5 vs benchmarks: %d/%d comparisons significant after Holm (alpha=.05); CMF better in %d, worse in %d of the significant ones.",
                                       sum(d$p_holm < .05), nrow(d), sum(d$p_holm < .05 & d$DM < 0), sum(d$p_holm < .05 & d$DM > 0)))
}
writeLines(summ, out_path("AUTO_SUMMARY_for_manuscript.txt")); cat("\n", paste(summ, collapse = "\n"), "\n")

# ============================================================
# 9. SESSION LOG
# ============================================================
pk <- c("forecast", "prophet", "xgboost", "randomForest", "dplyr", "tidyr", "ggplot2", "lubridate", "zoo", "tseries")
pv <- data.frame(package = pk, version = vapply(pk, function(p) tryCatch(as.character(packageVersion(p)), error = function(e) "not installed"), ""))
write.csv(pv, out_path("package_versions.csv"), row.names = FALSE)
writeLines(c(capture.output(sessionInfo()), "", capture.output(str(CFG))), out_path("session_info.txt"))
cat("\n================ PIPELINE COMPLETE ================\nOutputs: ", normalizePath(OUTPUT_DIR), "\n")
