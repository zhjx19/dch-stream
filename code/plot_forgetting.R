# Figure 2 - catastrophic forgetting curves (CI protocol), seqft vs ours.
#
# 2026-09-27 (review v3, R1-M1): the previous version averaged over every
# configuration present in forgetting_long.csv (epochs 100/300, replay ratios
# 0/1/2/4, class-mean and multi-prototype `ours`), so its mean curve did not
# reconcile with Table tab:ci. This version selects exactly the six headline runs
# that produce tab:ci and prints their final mean values as a self-check.
#
# Thin lines: one evaluated task each (seed mean); bold: mean over tasks.
# Data: refine-logs/forgetting_long.csv (code/15_export_tables.py).

suppressPackageStartupMessages({
  library(readr); library(dplyr); library(ggplot2); library(patchwork)
})

# repo root = parent of this script's directory (works with `Rscript code/x.R`)
root = local({
  f = grep("^--file=", commandArgs(FALSE), value = TRUE)
  normalizePath(file.path(dirname(if (length(f)) sub("^--file=", "", f[1]) else "."), ".."))
})
long = read_csv(file.path(root, "refine-logs/forgetting_long.csv"), show_col_types = FALSE)

hl = long |>
  filter(protocol == "ci", epochs_per_task == 300,
         lam_sem == 1, lam_bal == 0, lam_quant == 0, freeze_bits == "off") |>
  filter(
    (dataset == "mir"  & method == "seqft" & bits == 64  & replay_ratio == 1.0 & lam_rank == 1.0 & (is.na(text_field) | text_field == "")) |
    (dataset == "mir"  & method == "ours"  & bits == 64  & replay_ratio == 2.0 & lam_rank == 1.0 & (is.na(text_field) | text_field == "") & replay_dist == "multi" & n_proto == 10) |
    (dataset == "coco" & method == "seqft" & bits == 128 & replay_ratio == 1.0 & lam_rank == 1.0 & (is.na(text_field) | text_field == "")) |
    (dataset == "coco" & method == "ours"  & bits == 128 & replay_ratio == 2.0 & lam_rank == 1.0 & (is.na(text_field) | text_field == "") & replay_dist == "multi" & n_proto == 10) |
    (dataset == "ecom" & method == "seqft" & bits == 200 & replay_ratio == 1.0 & lam_rank == 0.0 & text_field == "cn_name") |
    (dataset == "ecom" & method == "ours"  & bits == 200 & replay_ratio == 4.0 & lam_rank == 0.0 & text_field == "cn_name" & replay_dist == "multi" & n_proto == 10)
  )

# self-check: final seed-mean over evaluated tasks must equal the tab:ci Avg mAP
chk = hl |>
  group_by(dataset, method, seed) |>
  filter(trained_through == max(trained_through)) |>
  summarise(avg = mean(map), .groups = "drop") |>
  summarise(n_seeds = n(), final = mean(avg), .by = c(dataset, method))
print(as.data.frame(chk))
target = c(mir = 0.808, coco = 0.659, ecom = 0.285, mir = 0.860, coco = 0.801, ecom = 0.897) # for reference only

traj = hl |>
  mutate(method = factor(method, levels = c("seqft", "ours"),
                         labels = c("sequential fine-tuning", "ours (prototype replay)"))) |>
  group_by(dataset, method, eval_unit, trained_through) |>
  summarise(map = mean(map), .groups = "drop")

mean_traj = traj |>
  group_by(dataset, method, trained_through) |>
  summarise(map = mean(map), .groups = "drop")

ds_lab = c(mir = "MIRFLICKR-25K (64-bit, 6 tasks)",
           coco = "MS-COCO (128-bit, 10 tasks)",
           ecom = "ECom-Stream-CN (class code, 20 tasks)")
traj$dataset      = factor(ds_lab[traj$dataset], levels = ds_lab)
mean_traj$dataset = factor(ds_lab[mean_traj$dataset], levels = ds_lab)

pal = c("sequential fine-tuning" = "#D55E00", "ours (prototype replay)" = "#0072B2")

p = ggplot() +
  geom_line(data = traj, aes(trained_through, map, colour = method,
                             group = interaction(method, eval_unit)),
            linewidth = 0.22, alpha = 0.30, show.legend = FALSE) +
  geom_line(data = mean_traj, aes(trained_through, map, colour = method),
            linewidth = 0.85) +
  facet_wrap(~ dataset, ncol = 1, scales = "free_x") +
  scale_colour_manual(values = pal, name = NULL) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25)) +
  scale_x_continuous(breaks = scales::pretty_breaks(6)) +
  labs(x = "trained through task", y = "mAP@all") +
  theme_classic(base_size = 7) +
  theme(strip.background = element_blank(),
        strip.text = element_text(face = "bold", hjust = 0, size = 7, margin = margin(2, 0, 3, 0)),
        legend.position = "bottom",
        legend.key.width = unit(1.5, "lines"),
        legend.margin = margin(0, 0, 0, 0),
        axis.line = element_line(linewidth = 0.35),
        axis.ticks = element_line(linewidth = 0.35),
        plot.margin = margin(4, 6, 2, 2))

dir.create(file.path(root, "paper/figures"), showWarnings = FALSE, recursive = TRUE)
ggsave(file.path(root, "paper/figures/forgetting_curves.pdf"), p,
       width = 183 / 25.4, height = 150 / 25.4, device = grDevices::cairo_pdf)
ggsave(file.path(root, "paper/figures/forgetting_curves.png"), p,
       width = 183 / 25.4, height = 150 / 25.4, dpi = 600, device = ragg::agg_png)
cat("wrote paper/figures/forgetting_curves.{pdf,png}\n")
