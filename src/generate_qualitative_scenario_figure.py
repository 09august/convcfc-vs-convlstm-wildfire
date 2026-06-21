import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch
import torch

from qualitative_utils import (
    PROJECT_ROOT,
    binary_iou,
    load_models,
    make_test_dataset,
    predict,
    tp_fp_fn_overlay,
)


THRESHOLD = 0.5
SCENARIOS = [
    {
        "sample_idx": 298,
        "label": "ConvCfC better\nsample 298\nLSTM 0.185 | CfC 0.316",
    },
    {
        "sample_idx": 444,
        "label": "ConvLSTM better\nsample 444\nLSTM 0.461 | CfC 0.277",
    },
    {
        "sample_idx": 295,
        "label": "Similar result\nsample 295\nLSTM 0.399 | CfC 0.406",
    },
]

COLORS = {
    "tp": (0.2, 1.0, 0.2),
    "fp": (1.0, 0.1, 0.1),
    "fn": (0.1, 0.25, 1.0),
}


def square_crop_bounds(images, pad=8, minimum_side=48):
    union = torch.zeros_like(images[0], dtype=torch.bool)
    for image in images:
        union |= image.bool()

    height, width = union.shape[-2:]
    if not union.any():
        side = min(height, width)
        return 0, side, 0, side

    rows, cols = torch.where(union)
    row_min = max(int(rows.min()) - pad, 0)
    row_max = min(int(rows.max()) + pad + 1, height)
    col_min = max(int(cols.min()) - pad, 0)
    col_max = min(int(cols.max()) + pad + 1, width)

    side = max(row_max - row_min, col_max - col_min, minimum_side)
    side = min(side, height, width)
    row_center = (row_min + row_max) // 2
    col_center = (col_min + col_max) // 2
    row_min = min(max(row_center - side // 2, 0), height - side)
    col_min = min(max(col_center - side // 2, 0), width - side)
    return row_min, row_min + side, col_min, col_min + side


def crop(image, bounds):
    row_min, row_max, col_min, col_max = bounds
    return image[row_min:row_max, col_min:col_max]


def prepare_scenarios(device):
    dataset = make_test_dataset()
    models = load_models(device)

    prepared = []
    for scenario in SCENARIOS:
        x, y = dataset[scenario["sample_idx"]]
        target = y.detach().cpu().float()
        last_input = x[-1, -1].detach().cpu().float()
        convlstm_prob = predict(models["convlstm_h64"], x, y, device)
        convcfc_prob = predict(models["convcfc_h64"], x, y, device)
        convlstm_mask = (convlstm_prob >= THRESHOLD).float()
        convcfc_mask = (convcfc_prob >= THRESHOLD).float()
        bounds = square_crop_bounds(
            [target, last_input, convlstm_mask, convcfc_mask]
        )

        convlstm_iou = binary_iou(convlstm_prob, target, THRESHOLD)
        convcfc_iou = binary_iou(convcfc_prob, target, THRESHOLD)
        print(
            f"sample {scenario['sample_idx']}: "
            f"ConvLSTM IoU={convlstm_iou:.3f}, "
            f"ConvCfC IoU={convcfc_iou:.3f}"
        )

        prepared.append(
            {
                **scenario,
                "bounds": bounds,
                "last_input": last_input,
                "target": target,
                "convlstm_prob": convlstm_prob,
                "convcfc_prob": convcfc_prob,
                "convlstm_overlay": tp_fp_fn_overlay(convlstm_mask, target),
                "convcfc_overlay": tp_fp_fn_overlay(convcfc_mask, target),
            }
        )
    return prepared


def style_image_axis(ax):
    ax.set_facecolor("black")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#444444")
        spine.set_linewidth(0.6)


def add_legend(fig):
    handles = [
        Patch(facecolor=COLORS["tp"], edgecolor="none", label="True positive"),
        Patch(facecolor=COLORS["fp"], edgecolor="none", label="False positive"),
        Patch(facecolor=COLORS["fn"], edgecolor="none", label="False negative"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.58, 0.008),
        ncol=3,
        frameon=False,
        fontsize=12,
        handlelength=1.25,
        columnspacing=1.8,
    )


def render_figure(
    prepared,
    columns,
    panel_keys,
    figsize,
    output_paths,
    case_width=1.38,
    heading_fontsize=14,
    title_fontsize=14,
    horizontal_spacing=0.03,
):
    fig = plt.figure(figsize=figsize, facecolor="white")
    grid = GridSpec(
        nrows=len(prepared),
        ncols=len(columns),
        figure=fig,
        width_ratios=[case_width] + [1.0] * (len(columns) - 1),
        left=0.025,
        right=0.995,
        top=0.88,
        bottom=0.105,
        wspace=horizontal_spacing,
        hspace=0.12,
    )

    for row_idx, scenario in enumerate(prepared):
        for col_idx, (heading, panel_key) in enumerate(zip(columns, panel_keys)):
            ax = fig.add_subplot(grid[row_idx, col_idx])
            if col_idx == 0:
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    scenario["label"],
                    ha="center",
                    va="center",
                    fontsize=13,
                    linespacing=1.35,
                    fontweight="semibold",
                )
            else:
                image = crop(scenario[panel_key], scenario["bounds"])
                if image.ndim == 3:
                    ax.imshow(image, interpolation="nearest", vmin=0, vmax=1)
                else:
                    ax.imshow(
                        image,
                        cmap="magma",
                        interpolation="nearest",
                        vmin=0,
                        vmax=1,
                    )
                style_image_axis(ax)

            if row_idx == 0:
                ax.set_title(
                    heading,
                    fontsize=heading_fontsize,
                    fontweight="semibold",
                    pad=8,
                )

    fig.suptitle(
        "Selected qualitative prediction scenarios",
        fontsize=title_fontsize,
        fontweight="semibold",
        y=0.965,
    )
    add_legend(fig)

    for output_path in output_paths:
        save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.05}
        if output_path.suffix.lower() == ".png":
            save_kwargs["dpi"] = 320
        fig.savefig(output_path, **save_kwargs)
        print(output_path)
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = PROJECT_ROOT / "outputs" / "qualitative_predictions_scenarios"
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_scenarios(device)

    compact_columns = [
        "Case",
        "Last input",
        "Ground truth",
        "ConvLSTM overlay",
        "ConvCfC overlay",
    ]
    compact_keys = [
        None,
        "last_input",
        "target",
        "convlstm_overlay",
        "convcfc_overlay",
    ]
    render_figure(
        prepared,
        columns=compact_columns,
        panel_keys=compact_keys,
        figsize=(10.8, 7.2),
        output_paths=[
            output_dir / "convlstm_convcfc_scenarios_compact.png",
            output_dir / "convlstm_convcfc_scenarios_compact.pdf",
        ],
        horizontal_spacing=0.02,
    )

    full_columns = [
        "Case",
        "Last input",
        "Ground truth",
        "ConvLSTM prob.",
        "ConvCfC prob.",
        "ConvLSTM overlay",
        "ConvCfC overlay",
    ]
    full_keys = [
        None,
        "last_input",
        "target",
        "convlstm_prob",
        "convcfc_prob",
        "convlstm_overlay",
        "convcfc_overlay",
    ]
    render_figure(
        prepared,
        columns=full_columns,
        panel_keys=full_keys,
        figsize=(14.2, 7.2),
        output_paths=[
            output_dir / "convlstm_convcfc_scenarios_full.png",
        ],
        case_width=1.65,
        heading_fontsize=12,
        title_fontsize=14,
    )


if __name__ == "__main__":
    main()
