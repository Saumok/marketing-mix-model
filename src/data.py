"""Load the weekly marketing dataset and define feature groups."""
import numpy as np
import pandas as pd

# Small channels are combined so each estimate rests on enough spend
CHANNELS = {
    "sp_direct_mail": "Direct Mail",
    "sp_print": "Print (Newspaper + Insert)",
    "sp_radio": "Radio",
    "sp_tv": "TV",
    "sp_digital_av": "Digital Audio + Video",
    "sp_social": "Social",
    "sp_display": "Online Display",
    "sp_search": "Search (SEM)",
}

CHANNEL_SOURCES = {
    "sp_direct_mail": ["mdsp_dm"],
    "sp_print": ["mdsp_nsp", "mdsp_inst"],
    "sp_radio": ["mdsp_audtr"],
    "sp_tv": ["mdsp_vidtr"],
    "sp_digital_av": ["mdsp_auddig", "mdsp_viddig"],
    "sp_social": ["mdsp_so"],
    "sp_display": ["mdsp_on"],
    "sp_search": ["mdsp_sem"],
}


PEAK_HOLIDAYS = ["hldy_Pre Thanksgiving", "hldy_Thanksgiving", "hldy_Black Friday", "hldy_Cyber Monday",
                 "hldy_Green Monday", "hldy_Christmas Eve", "hldy_Christmas Day"]


def load(path: str = "data/mmm_weekly.csv") -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["wk_strt_dt"]).sort_values("wk_strt_dt").reset_index(drop=True)
    # Smooth yearly seasonality (Fourier terms) instead of many one-off week dummies
    doy = df["wk_strt_dt"].dt.dayofyear.to_numpy()
    for k in (1, 2, 3):
        df[f"season_sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        df[f"season_cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    for name, cols in CHANNEL_SOURCES.items():
        df[name] = df[cols].sum(axis=1)
    holidays = [c for c in df.columns if c.startswith("hldy_")]
    df["holiday_any"] = df[holidays].sum(axis=1)
    df["holiday_peak"] = df[PEAK_HOLIDAYS].sum(axis=1)
    return df


def control_columns(df: pd.DataFrame) -> list[str]:
    """Non-marketing drivers of sales: consumer sentiment, gas price, store count, seasonality, holidays."""
    return ["me_ics_all", "me_gas_dpg", "st_ct",
            "season_sin1", "season_cos1", "season_sin2", "season_cos2", "season_sin3", "season_cos3",
            "holiday_any", "holiday_peak"]
