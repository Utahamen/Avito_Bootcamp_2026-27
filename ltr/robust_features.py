"""Ordered column projections of the fixed release feature sets."""

from .features import BASE

VARIANTS = ("baseline", "relative-pctr", "no-pctr", "no-personal")
RELATIVE_PCTR = {"f1_pctr_rank", "f1_pctr_percentile_rank", "f1_pctr_zscore"}
PERSONAL_F0 = {name for name in BASE if name.startswith(("user_", "price_vs_user"))}
PERSONAL_F2 = {
    "f2_inter_pctr_user_known",
    "f2_inter_pctr_history",
    "f2_missing_user_unknown",
    "f2_missing_history_missing",
    "f2_missing_item_view_missing",
    "f2_missing_category_view_missing",
    "f2_missing_personal_median_missing",
    *(f"f2_log_log_{name}" for name in PERSONAL_F0),
}


def column_plan(columns, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown ablation: {variant}")

    def drop(name):
        pctr = "pctr" in name.split("_")
        if variant == "relative-pctr":
            return pctr and name not in RELATIVE_PCTR
        if variant == "no-pctr":
            return pctr
        if variant == "no-personal":
            return name in PERSONAL_F0 | PERSONAL_F2 or name.startswith("f3_")
        return False

    removed = [col for col in columns if drop(col)]
    keep = [col for col in columns if col not in removed]
    return {"kept": keep, "removed": removed}


def manifests(components, variants):
    result = {}
    for model, spec in components.items():
        seen = set()
        for variant in variants:
            plan = column_plan(spec["columns"], variant)
            signature = tuple(plan["kept"])
            if signature not in seen:
                result[model, variant] = plan
                seen.add(signature)
    return result
