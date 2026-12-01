# Figure 6 - the objective, not the encoder, sets the ceiling.
#
# 2026-09-27 (review v3, R3-M3): the declared headline finding had no figure. This
# plots the two ablations that carry it, using the values already reported in
# Table tab:loss (ECOM class code) and Table tab:ablation (COCO multi-label).
# No new numbers are introduced.

suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(patchwork) })

# repo root = parent of this script's directory (works with `Rscript code/x.R`)
root = local({
  f = grep("^--file=", commandArgs(FALSE), value = TRUE)
  normalizePath(file.path(dirname(if (length(f)) sub("^--file=", "", f[1]) else "."), ".."))
})

d = tribble(
  ~panel, ~variant, ~mAP, ~sd, ~keeper,
  "a  single-label class code\n(ECom-Stream-CN, 200-bit)", "BCE only (ours)",                 0.897, 0.002, "rec",
  "a  single-label class code\n(ECom-Stream-CN, 200-bit)", "+ pair loss",                    0.467, 0.006, "broken",
  "a  single-label class code\n(ECom-Stream-CN, 200-bit)", "+ balance",                      0.202, NA,    "broken",
  "a  single-label class code\n(ECom-Stream-CN, 200-bit)", "+ pair + balance + quantisation", 0.340, NA,   "broken",
  "b  multi-label pair loss\n(MS-COCO, 128-bit)",           "pair loss + BCE (ours)",         0.807, 0.040, "rec",
  "b  multi-label pair loss\n(MS-COCO, 128-bit)",           "no cross-modal pair term",       0.380, 0.005, "broken",
  "b  multi-label pair loss\n(MS-COCO, 128-bit)",           "no pair loss (BCE only)",        0.382, 0.018, "broken"
) |>
  mutate(panel = factor(panel, levels = unique(panel)),
         variant = factor(variant, levels = unique(variant)),
         hi = mAP + ifelse(is.na(sd), 0, sd))

pal = c(rec = "#0072B2", broken = "#D55E00")

p = ggplot(d, aes(mAP, variant, fill = keeper)) +
  geom_col(width = 0.62) +
  geom_errorbar(aes(xmin = mAP - ifelse(is.na(sd), 0, sd), xmax = hi),
                orientation = "y", width = 0.18, linewidth = 0.3) +
  geom_text(aes(x = hi, label = sprintf("%.3f", mAP)), hjust = -0.25, size = 2.1) +
  facet_wrap(~ panel, ncol = 2, scales = "free_y") +
  scale_fill_manual(values = pal, guide = "none") +
  scale_x_continuous(limits = c(0, 1.18), breaks = seq(0, 1, 0.25)) +
  labs(x = "mAP@all", y = NULL) +
  theme_classic(base_size = 7) +
  theme(strip.background = element_blank(),
        strip.text = element_text(face = "bold", size = 6.6, hjust = 0,
                                  margin = margin(2, 0, 3, 0)),
        axis.line.y = element_blank(),
        axis.ticks.y = element_blank(),
        plot.margin = margin(4, 8, 2, 2))

dir.create(file.path(root, "paper/figures"), showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(root, "paper/figures/objective_collapse.pdf"), p,
       width = 183 / 25.4, height = 66 / 25.4, device = grDevices::cairo_pdf)
ggsave(file.path(root, "paper/figures/objective_collapse.png"), p,
       width = 183 / 25.4, height = 66 / 25.4, dpi = 600, device = ragg::agg_png)
cat("wrote paper/figures/objective_collapse.{pdf,png}\n")
