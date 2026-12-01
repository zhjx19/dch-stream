# Figure 5 - t-SNE of the hash-code space (ECom-Stream-CN CI): seqft vs ours.
#
# Redesigned 2026-09-27. The codes are binary, so many queries share an identical
# code and land on the same t-SNE location (seqft: 2,862 queries -> 85 distinct
# locations, 64% on one point; ours -> 521). Panel a/b therefore plot distinct
# locations with marker area = number of queries there (overplotting hidden
# otherwise), and panel c quantifies the collapse as a concentration curve.
# Each panel is fitted separately and holds all 2,862 held-out queries.
# Data: refine-logs/tsne_codes.csv (code/18_tsne_codes.py).

suppressPackageStartupMessages({
  library(readr); library(dplyr); library(ggplot2); library(patchwork)
})

# repo root = parent of this script's directory (works with `Rscript code/x.R`)
root = local({
  f = grep("^--file=", commandArgs(FALSE), value = TRUE)
  normalizePath(file.path(dirname(if (length(f)) sub("^--file=", "", f[1]) else "."), ".."))
})
codes = read_csv(file.path(root, "refine-logs/tsne_codes.csv"), show_col_types = FALSE)

d2 = codes |>
  count(method, x, y, name = "n") |>
  group_by(method) |>
  mutate(share = n / sum(n)) |>
  ungroup() |>
  mutate(method = factor(method, levels = c("seqft", "ours"),
                         labels = c("sequential fine-tuning", "ours (prototype replay)")))

pal = c("sequential fine-tuning" = "#D55E00", "ours (prototype replay)" = "#0072B2")
loc = d2 |> summarise(n_loc = n(), top = max(share), .by = method)
print(loc)
lab = d2 |> slice_max(n, n = 1, by = method)

p_scatter = ggplot(d2, aes(x, y)) +
  geom_point(aes(size = n, colour = method), alpha = 0.85, stroke = 0) +
  geom_text(data = lab, aes(label = sprintf("top: %.0f%% of queries", 100 * share)),
            size = 2.0, colour = "grey25", nudge_y = 22) +
  facet_wrap(~ method, nrow = 1, scales = "free") +
  scale_size_area(max_size = 6, guide = "none") +
  scale_colour_manual(values = pal, guide = "none") +
  labs(x = "t-SNE 1", y = "t-SNE 2") +
  theme_classic(base_size = 7) +
  theme(axis.text = element_blank(),
        axis.ticks = element_blank(),
        axis.line = element_line(linewidth = 0.35),
        strip.background = element_blank(),
        strip.text = element_text(face = "bold", size = 7, margin = margin(2, 0, 3, 0)),
        plot.margin = margin(4, 6, 2, 2))

conc = d2 |>
  arrange(method, desc(n)) |>
  group_by(method) |>
  mutate(rank = row_number(), cum = cumsum(n) / sum(n)) |>
  ungroup()

p_conc = ggplot(conc, aes(rank, cum, colour = method)) +
  geom_line(linewidth = 0.85) +
  scale_x_log10(breaks = c(1, 5, 20, 100, 500)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), labels = scales::percent) +
  scale_colour_manual(values = pal, name = NULL) +
  labs(x = "distinct code locations (ranked, log scale)",
       y = "cumulative share of queries") +
  theme_classic(base_size = 7) +
  theme(legend.position = "bottom",
        legend.key.width = unit(1.5, "lines"),
        legend.margin = margin(0, 0, 0, 0),
        axis.line = element_line(linewidth = 0.35),
        axis.ticks = element_line(linewidth = 0.35),
        plot.margin = margin(2, 6, 2, 2))

fig = p_scatter / p_conc + plot_layout(heights = c(1, 0.72))

dir.create(file.path(root, "paper/figures"), showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(root, "paper/figures/tsne_code_space.pdf"), fig,
       width = 183 / 25.4, height = 118 / 25.4, device = grDevices::cairo_pdf)
ggsave(file.path(root, "paper/figures/tsne_code_space.png"), fig,
       width = 183 / 25.4, height = 118 / 25.4, dpi = 600, device = ragg::agg_png)
cat("wrote paper/figures/tsne_code_space.{pdf,png}\n")
