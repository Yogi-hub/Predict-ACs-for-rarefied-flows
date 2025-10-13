from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Dict, Optional, Tuple, List

import numpy as np
import pandas as pd


# ==============================
# Config dataclass
# ==============================

@dataclass(frozen=True)
class PhysicsConfig:
    gas: str
    m_kg: float
    I_eff_kg_m2: Optional[float]
    velocity_unit: str          # "nm/ps" or "m/s"
    omega_unit: str             # "1/ps" or "rad/s"
    energy_unit_out: str = "eV" # "J" or "eV"


# ==============================
# Folder / file name parsing
# ==============================

# Folders:
#   Ar_IsoThermalWalls_Sw_0
#   H2_NonIsoThermalWalls_Sw_20
_FOLDER_RE = re.compile(
    r"^(?P<gas>Ar|H2)_(?P<thermal>IsoThermalWalls|NonIsoThermalWalls)_Sw_(?P<sw>\d+)$"
)

# Files (3 patterns):
#   1) ..._B300_Th_500.txt  → bottom wall
#   2) ..._T500_Tb_300.txt  → top wall
#   3) isothermal no-temp file: ..._B_iso.txt  (seen for Ar) → treat as isothermal
# NOTE: "_MD" is optional as a whole group now: (?:_MD)?
_FILE_RE_B_TH = re.compile(
    r"^(?P<gas>Ar|H2)_(?P<kind>Vel|omega)(?:_MD)?_Sw_(?P<sw>\d+)_B(?P<Tb>\d+)_Th_(?P<Tt>\d+)\.txt$"
)
_FILE_RE_T_TB = re.compile(
    r"^(?P<gas>Ar|H2)_(?P<kind>Vel|omega)(?:_MD)?_Sw_(?P<sw>\d+)_T(?P<Tt>\d+)_Tb_(?P<Tb>\d+)\.txt$"
)
_FILE_RE_B_ISO = re.compile(
    r"^(?P<gas>Ar|H2)_(?P<kind>Vel|omega)(?:_MD)?_Sw_(?P<sw>\d+)_B_iso\.txt$"
)


def parse_folder_name(name: str) -> Tuple[str, bool, float]:
    m = _FOLDER_RE.match(name)
    if not m:
        raise ValueError(f"Unrecognized folder name: {name}")
    gas = m.group("gas")
    is_iso = (m.group("thermal") == "IsoThermalWalls")
    sw_ratio = float(m.group("sw")) / 100.0
    return gas, is_iso, sw_ratio


def parse_file_name(name: str) -> Tuple[str, str, float, Optional[int], Optional[int], int]:
    """
    Parse file names; support both temperature orders and Ar isothermal file without temps.
    Returns: (gas, kind("Vel"|"omega"), Sw_ratio, Tb or None, Tt or None, wall_code)
      wall_code: -1 (BOTTOM), +1 (TOP), 0 (isothermal)
    """
    m = _FILE_RE_B_TH.match(name)
    if m:
        return (
            m.group("gas"),
            m.group("kind"),
            float(m.group("sw")) / 100.0,
            int(m.group("Tb")),
            int(m.group("Tt")),
            -1,  # bottom
        )

    m = _FILE_RE_T_TB.match(name)
    if m:
        return (
            m.group("gas"),
            m.group("kind"),
            float(m.group("sw")) / 100.0,
            int(m.group("Tb")),
            int(m.group("Tt")),
            +1,  # top
        )

    m = _FILE_RE_B_ISO.match(name)
    if m:
        # isothermal file that does not encode temperatures
        return (
            m.group("gas"),
            m.group("kind"),
            float(m.group("sw")) / 100.0,
            None,
            None,
            0,   # isothermal
        )

    raise ValueError(f"Unrecognized file name: {name}")


# ==============================
# Units & energies
# ==============================

_EV_PER_J = 1.0 / 1.602176634e-19  # eV per J


def _vel_to_mps(v: np.ndarray, unit: str) -> np.ndarray:
    if unit == "m/s":
        return v
    if unit == "nm/ps":
        # 1 nm/ps = 1000 m/s
        return v * 1_000.0
    raise ValueError(f"Unsupported velocity unit: {unit}")


def _omega_to_rads(om: np.ndarray, unit: str) -> np.ndarray:
    if unit == "rad/s":
        return om
    if unit == "1/ps":
        # 1/ps = 1e12 s^-1; treat as rad/s dimensionally
        return om * 1e12
    raise ValueError(f"Unsupported omega unit: {unit}")


def _maybe_to_eV(E_J: np.ndarray, energy_unit_out: str) -> np.ndarray:
    if energy_unit_out == "J":
        return E_J
    if energy_unit_out == "eV":
        return E_J * _EV_PER_J
    raise ValueError(f"Unsupported output energy unit: {energy_unit_out}")


def derive_energies(
    df: pd.DataFrame,
    phys: PhysicsConfig,
    has_rotation: bool
) -> pd.DataFrame:
    v_in = df[["vx_in", "vy_in", "vz_in"]].to_numpy(dtype=float)
    v_out = df[["vx_out", "vy_out", "vz_out"]].to_numpy(dtype=float)

    v_in_mps = _vel_to_mps(v_in, phys.velocity_unit)
    v_out_mps = _vel_to_mps(v_out, phys.velocity_unit)

    Etr_in_J = 0.5 * phys.m_kg * np.sum(v_in_mps ** 2, axis=1)
    Etr_out_J = 0.5 * phys.m_kg * np.sum(v_out_mps ** 2, axis=1)

    if has_rotation and phys.I_eff_kg_m2 is not None and \
       all(c in df.columns for c in ("omega1_in","omega2_in","omega1_out","omega2_out")):
        om_in = df[["omega1_in", "omega2_in"]].to_numpy(dtype=float)
        om_out = df[["omega1_out", "omega2_out"]].to_numpy(dtype=float)
        om_in_rs = _omega_to_rads(om_in, phys.omega_unit)
        om_out_rs = _omega_to_rads(om_out, phys.omega_unit)
        Erot_in_J = 0.5 * phys.I_eff_kg_m2 * np.sum(om_in_rs ** 2, axis=1)
        Erot_out_J = 0.5 * phys.I_eff_kg_m2 * np.sum(om_out_rs ** 2, axis=1)
    else:
        Erot_in_J = np.zeros_like(Etr_in_J)
        Erot_out_J = np.zeros_like(Etr_out_J)

    Etot_in_J = Etr_in_J + Erot_in_J
    Etot_out_J = Etr_out_J + Erot_out_J

    En_in_J = 0.5 * phys.m_kg * (v_in_mps[:, 1] ** 2)
    En_out_J = 0.5 * phys.m_kg * (v_out_mps[:, 1] ** 2)

    df = df.copy()
    df["E_tr_in"]  = _maybe_to_eV(Etr_in_J,  phys.energy_unit_out)
    df["E_tr_out"] = _maybe_to_eV(Etr_out_J, phys.energy_unit_out)
    df["E_rot_in"]  = _maybe_to_eV(Erot_in_J,  phys.energy_unit_out)
    df["E_rot_out"] = _maybe_to_eV(Erot_out_J, phys.energy_unit_out)
    df["E_tot_in"]  = _maybe_to_eV(Etot_in_J,  phys.energy_unit_out)
    df["E_tot_out"] = _maybe_to_eV(Etot_out_J, phys.energy_unit_out)
    df["E_n_in"]  = _maybe_to_eV(En_in_J,  phys.energy_unit_out)
    df["E_n_out"] = _maybe_to_eV(En_out_J, phys.energy_unit_out)

    df["dE_tr"]  = df["E_tr_out"]  - df["E_tr_in"]
    df["dE_rot"] = df["E_rot_out"] - df["E_rot_in"]
    df["dE_tot"] = df["E_tot_out"] - df["E_tot_in"]

    # ---- NEW: collision-level feature: cos(theta_in) = |vy_in| / ||v_in||
    vmag = np.sqrt(np.sum(v_in ** 2, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        df["cos_theta_in"] = np.where(vmag > 0.0, np.abs(v_in[:, 1]) / vmag, np.nan)

    return df


# ==============================
# AC via slope method
# ==============================

def _alpha_from_slope(Q_in: np.ndarray, Q_out: np.ndarray) -> float:
    Qi = np.asarray(Q_in, dtype=float)
    Qo = np.asarray(Q_out, dtype=float)
    Qi_c = Qi - np.nanmean(Qi)
    Qo_c = Qo - np.nanmean(Qo)
    denom = np.nansum(Qi_c ** 2)
    if not np.isfinite(denom) or denom <= 0.0:
        return np.nan
    slope = np.nansum(Qi_c * Qo_c) / denom
    return 1.0 - slope


def compute_group_ACs(df_collisions: pd.DataFrame, has_rotation: bool) -> Dict[str, float]:
    out: Dict[str, float] = {}
    out["alpha_t_x"]  = _alpha_from_slope(df_collisions["vx_in"].values, df_collisions["vx_out"].values)
    out["alpha_t_z"]  = _alpha_from_slope(df_collisions["vz_in"].values, df_collisions["vz_out"].values)
    out["alpha_NE"]   = _alpha_from_slope(df_collisions["E_n_in"].values,  df_collisions["E_n_out"].values)
    out["alpha_E_tr"] = _alpha_from_slope(df_collisions["E_tr_in"].values, df_collisions["E_tr_out"].values)
    out["alpha_E_tot"]= _alpha_from_slope(df_collisions["E_tot_in"].values,df_collisions["E_tot_out"].values)
    out["alpha_E_rot"]= _alpha_from_slope(df_collisions["E_rot_in"].values, df_collisions["E_rot_out"].values) \
                        if has_rotation else 0
    return out


# ==============================
# IO: robust readers (legacy-compatible)
# ==============================

_LEGACY_VEL_NAMES = ["v_x_in", "v_y_in", "v_z_in", "v_x_out", "v_y_out", "v_z_out"]
_VEL_RENAME_MAP = {
    "v_x_in": "vx_in", "v_y_in": "vy_in", "v_z_in": "vz_in",
    "v_x_out": "vx_out", "v_y_out": "vy_out", "v_z_out": "vz_out",
}

_LEGACY_OMEGA_NAMES = ["Omega_1_in", "Omega_2_in", "Omega_1_out", "Omega_2_out"]
_OMEGA_RENAME_MAP = {
    "Omega_1_in": "omega1_in", "Omega_2_in": "omega2_in",
    "Omega_1_out": "omega1_out", "Omega_2_out": "omega2_out",
}

def read_vel_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        skiprows=[0],         # drop the header row in the file
        names=_LEGACY_VEL_NAMES,
        engine="python",
    )
    return df.rename(columns=_VEL_RENAME_MAP)

def read_omega_file(path: str) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep=r"\s+",
        header=None,
        skiprows=[0],         # drop the header row in the file
        names=_LEGACY_OMEGA_NAMES,
        engine="python",
    )
    return df.rename(columns=_OMEGA_RENAME_MAP)


# ==============================
# Group discovery & assembly
# ==============================

def infer_groups(root_dir: str) -> List[Dict]:
    """
    Traverse root_dir and collect groups.
    We create ONE group per file (identified by (Tb, Tt, wall_code)).
    For Ar isothermal 'B_iso' files: set (Tb, Tt) = (300, 300) and wall_code = 0.
    """
    groups: List[Dict] = []

    for folder in sorted(os.listdir(root_dir)):
        folder_path = os.path.join(root_dir, folder)
        if not os.path.isdir(folder_path):
            continue

        try:
            gas, is_iso, sw_ratio = parse_folder_name(folder)
        except ValueError:
            continue

        # key: (Tb, Tt, wall_code) -> {'vel': path or None, 'omega': path or None}
        by_case: Dict[Tuple[Optional[int], Optional[int], int], Dict[str, Optional[str]]] = {}

        for fname in sorted(os.listdir(folder_path)):
            fpath = os.path.join(folder_path, fname)
            if not os.path.isfile(fpath) or not fname.endswith(".txt"):
                continue
            try:
                gas_f, kind, sw_f, Tb, Tt, wall_code = parse_file_name(fname)
            except ValueError:
                continue

            if gas_f != gas or abs(sw_f - sw_ratio) > 1e-12:
                continue

            # Argon isothermal files without numeric temps → force (300,300)
            if is_iso and gas == "Ar" and Tb is None and Tt is None:
                Tb, Tt = 300, 300
                wall_code = 0

            key = (Tb, Tt, wall_code)
            if key not in by_case:
                by_case[key] = {"vel": None, "omega": None}
            if kind == "Vel":
                by_case[key]["vel"] = fpath
            elif kind == "omega":
                by_case[key]["omega"] = fpath

        # Materialize one group per (Tb, Tt, wall_code)
        for (Tb, Tt, wall_code), files in sorted(by_case.items()):
            groups.append({
                "gas": gas,
                "is_isothermal": 1 if (wall_code == 0) else 0,
                "Sw_ratio": sw_ratio,
                "Tb_K": Tb,
                "Tt_K": Tt,
                "DeltaT_K": 0 if (Tb is None or Tt is None) else (Tt - Tb),
                "wall": int(wall_code),  # -1 bottom, 0 iso, +1 top
                "vel_file": files["vel"],
                "omega_file": files["omega"],
                "has_rotation": 1 if (gas == "H2" and files["omega"] is not None) else 0,
            })

    return groups


def assign_group_ids(groups: List[Dict]) -> List[Dict]:
    uniq_keys = sorted({
        (g["gas"], g["is_isothermal"], g["Sw_ratio"], g["Tb_K"], g["Tt_K"], g["wall"])
        for g in groups
    })
    key_to_id = {k: i for i, k in enumerate(uniq_keys)}
    out: List[Dict] = []
    for g in groups:
        key = (g["gas"], g["is_isothermal"], g["Sw_ratio"], g["Tb_K"], g["Tt_K"], g["wall"])
        gg = dict(g)
        gg["group_id"] = key_to_id[key]
        out.append(gg)
    return out


def _materialize_columns(df: pd.DataFrame, cols_opt: Dict[str, bool]) -> pd.DataFrame:
    keep = [c for c, on in cols_opt.items() if on and c in df.columns]
    return df[keep].copy()


def _group_extra_features(df: pd.DataFrame, has_rotation: bool) -> Dict[str, float]:
    """
    Derived group-level features (incoming-only):
      - q10/q50/q90 for vx_in, vy_in, vz_in
      - mean/std for input velocities: vx_in, vy_in, vz_in (+ omega1_in, omega2_in if present)
    """
    out: Dict[str, float] = {}

    # Quantiles for translational input components
    for comp in ["vx_in", "vy_in", "vz_in"]:
        if comp in df.columns:
            arr = df[comp].to_numpy(dtype=float)
            out[f"{comp}_q10"] = float(np.nanpercentile(arr, 10))
            out[f"{comp}_q50"] = float(np.nanpercentile(arr, 50))
            out[f"{comp}_q90"] = float(np.nanpercentile(arr, 90))

    # Means / stds for input translational velocities
    for comp in ["vx_in", "vy_in", "vz_in"]:
        if comp in df.columns:
            arr = df[comp].to_numpy(dtype=float)
            out[f"{comp}_mean"] = float(np.nanmean(arr))
            out[f"{comp}_std"]  = float(np.nanstd(arr, ddof=1)) if np.sum(np.isfinite(arr)) > 1 else np.nan

    # Means / stds for input rotational components (if present)
    if has_rotation and all(c in df.columns for c in ("omega1_in", "omega2_in")):
        for comp in ["omega1_in", "omega2_in"]:
            arr = df[comp].to_numpy(dtype=float)
            out[f"{comp}_mean"] = float(np.nanmean(arr))
            out[f"{comp}_std"]  = float(np.nanstd(arr, ddof=1)) if np.sum(np.isfinite(arr)) > 1 else np.nan
    else:
        out["omega1_in_mean"] = 0.0
        out["omega1_in_std"]  = 0.0
        out["omega2_in_mean"] = 0.0
        out["omega2_in_std"]  = 0.0   

    return out


def build_dataframes(
    root_dir: str,
    physics_by_gas: Dict[str, PhysicsConfig],
    collision_cols_opt: Dict[str, bool],
    group_cols_opt: Dict[str, bool],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    groups = assign_group_ids(infer_groups(root_dir))

    coll_parts: List[pd.DataFrame] = []
    grp_rows: List[Dict] = []

    for g in groups:
        if g["vel_file"] is None:
            continue

        phys = physics_by_gas[g["gas"]]

        df_vel = read_vel_file(g["vel_file"])

        if g["has_rotation"] and g["omega_file"] is not None:
            df_om = read_omega_file(g["omega_file"])
            if len(df_om) != len(df_vel):
                raise ValueError(f"Row mismatch: {g['vel_file']} ({len(df_vel)}) vs {g['omega_file']} ({len(df_om)})")
            df = pd.concat([df_vel.reset_index(drop=True), df_om.reset_index(drop=True)], axis=1)
        else:
            df = df_vel

        # For monoatomic gases, ensure omega columns filled with 0.0
        if g["gas"] != "H2":
            for col in ("omega1_in", "omega2_in", "omega1_out", "omega2_out"):
                if col not in df.columns:
                    df[col] = 0.0
                else:
                    df[col] = df[col].fillna(0.0)

        # IDs
        df.insert(0, "group_id", g["group_id"])
        df.insert(1, "collision_idx", np.arange(len(df), dtype=int))

        # Energies + collision features (cos_theta_in)
        df = derive_energies(df, phys=phys, has_rotation=bool(g["has_rotation"]))

        # Materialize collision-level columns (cos_theta_in will be included if toggled True)
        coll_parts.append(_materialize_columns(df, collision_cols_opt))

        # ACs
        acs = compute_group_ACs(df, has_rotation=bool(g["has_rotation"]))

        # Group extras (incoming-only stats)
        extras = _group_extra_features(df, has_rotation=bool(g["has_rotation"]))

        # Atomicity: 1 for monoatomic (Ar), 2 for diatomic (H2)
        atomicity = 2 if g["gas"] == "H2" else 1

        grp = {
            "group_id": g["group_id"],
            "gas": g["gas"],
            "atomicity": atomicity,           # NEW
            "has_rotation": g["has_rotation"],
            "is_isothermal": g["is_isothermal"],
            "Sw_ratio": g["Sw_ratio"],
            "Tb_K": g["Tb_K"],
            "Tt_K": g["Tt_K"],
            "DeltaT_K": g["DeltaT_K"],
            "wall": int(g["wall"]),           # numeric wall code
            "N_collisions": int(len(df)),
            **acs,
            **extras,                         
        }
        grp_rows.append(grp)

    collision_df = pd.concat(coll_parts, axis=0, ignore_index=True) if coll_parts else pd.DataFrame()
    group_df_full = pd.DataFrame(grp_rows)
    group_df = _materialize_columns(group_df_full, group_cols_opt)

    return collision_df, group_df


def find_numeric_issues(df: pd.DataFrame, cols: list[str] | None = None, show_examples: int = 10):
    """
    Detect NaN, ±Inf, and non-numeric values (e.g., 'none','null','NaN') in df[cols].
    Returns a dict of masks and a compact summary. Does not modify df.
    """
    if cols is None:
        cols = list(df.columns)

    nan_mask = df[cols].isna()

    coerced = df[cols].apply(pd.to_numeric, errors="coerce")

    inf_mask = np.isinf(coerced)

    non_numeric_mask = coerced.isna() & df[cols].notna()

    issue_mask = nan_mask | inf_mask | non_numeric_mask
    per_col_counts = issue_mask.sum().sort_values(ascending=False)
    total_issue_rows = int(issue_mask.any(axis=1).sum())
    examples = df.loc[issue_mask.any(axis=1)].head(show_examples)

    summary = pd.DataFrame({
        "nan_count": nan_mask.sum(),
        "inf_count": inf_mask.sum(),
        "non_numeric_count": non_numeric_mask.sum(),
        "any_issue": issue_mask.sum(),
    }).sort_values("any_issue", ascending=False)

    return {
        "nan_mask": nan_mask,
        "inf_mask": pd.DataFrame(inf_mask, index=df.index, columns=cols),
        "non_numeric_mask": non_numeric_mask,
        "issue_mask": issue_mask,
        "per_col_counts": per_col_counts,
        "total_issue_rows": total_issue_rows,
        "summary": summary,
        "examples": examples,
    }

# Simple standardizer
class Standardizer:
    def __init__(self, eps: float = 1e-8):
        self.eps = eps
        self.mean_ = None
        self.std_ = None

    def fit(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        self.mean_ = np.nanmean(X, axis=0)
        self.std_  = np.nanstd(X, axis=0, ddof=0)
        self.std_  = np.where(self.std_ < self.eps, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray):
        X = np.asarray(X, dtype=np.float32)
        return (X - self.mean_) / self.std_

    def inverse_transform(self, Xn: np.ndarray):
        Xn = np.asarray(Xn, dtype=np.float32)
        return Xn * self.std_ + self.mean_


def stratified_group_split(
    group_df: pd.DataFrame,
    stratify_cols: List[str],
    test_frac: float = 0.2,
    val_frac: float = 0.2,
    rng: int | np.random.RandomState = 42,
) -> Dict[str, set]:
    """Split by group_id with simple multi-column stratification."""
    if isinstance(rng, int):
        rng = np.random.RandomState(rng)

    df = group_df[["group_id"] + stratify_cols].copy()
    df["__key__"] = df[stratify_cols].astype(str).agg("|".join, axis=1)

    train_ids, val_ids, test_ids = set(), set(), set()

    for key, sub in df.groupby("__key__"):
        gids = sub["group_id"].tolist()
        rng.shuffle(gids)
        n = len(gids)
        n_test = max(1, int(round(test_frac * n))) if n > 2 else 1 if n == 2 else 0
        n_val  = max(1, int(round(val_frac * (n - n_test)))) if (n - n_test) > 2 else 1 if (n - n_test) == 2 else 0

        test_split = gids[:n_test]
        val_split  = gids[n_test:n_test + n_val]
        train_split= gids[n_test + n_val:]

        test_ids.update(test_split)
        val_ids.update(val_split)
        train_ids.update(train_split)

    return {"train": train_ids, "val": val_ids, "test": test_ids}


def _subset_collisions(collision_df: pd.DataFrame, group_id: int) -> pd.DataFrame:
    return collision_df[collision_df["group_id"] == group_id]


def _recompute_targets_and_extras(df_subset: pd.DataFrame, has_rotation: bool) -> Dict[str, float]:
    """Recompute ACs and incoming-only group extras on a subset."""
    acs = compute_group_ACs(df_subset, has_rotation=has_rotation)
    extras = _group_extra_features(df_subset, has_rotation=has_rotation)
    out = {}
    out.update(acs)
    out.update(extras)
    return out


def make_bagged_groups(
    collision_df: pd.DataFrame,
    group_df: pd.DataFrame,
    group_ids: List[int],
    bag_size: int,
    bags_per_group: int,
    rng: int | np.random.RandomState | None = None,
    collision_feat_cols: List[str] | None = None,
    group_extra_from_subset: bool = True,
    targets: str = "group",   # "group" or "bag"
    sample_all_groups: bool = False,   # <<< NEW
    sample_frac: float = 1.0           # <<< NEW
) -> Dict[str, object]:
    """
    Create bootstrap bags of collisions per group or globally across all groups.

    If sample_all_groups=True:
        - Bags are drawn from all groups in group_df.
        - sample_frac controls how many groups (fraction) to include.
    If targets == "group": label each bag with the group's ACs.
    If targets == "bag"  : label each bag with ACs computed on the sampled collisions.

    Returns:
      - bags_df: one row per bag with exogenous features + AC targets
      - bag_to_idx: dict {bag_id: np.ndarray of collision row indices}
      - feature_cols: the collision features (for convenience)
    """
    if isinstance(rng, int) or rng is None:
        rng = np.random.RandomState(rng)

    # Ensure group_id column
    if "group_id" not in group_df.columns:
        if group_df.index.name == "group_id":
            group_df = group_df.reset_index()
        else:
            group_df = group_df.reset_index().rename(columns={"index": "group_id"})

    meta_cols = [
        "group_id", "gas", "atomicity", "has_rotation",
        "Sw_ratio", "Tb_K", "Tt_K", "DeltaT_K", "wall", "N_collisions",
    ]
    meta_cols_no_id = [c for c in meta_cols if c != "group_id" and c in group_df.columns]
    gmeta = group_df.set_index("group_id")[meta_cols_no_id]
    by_gid = collision_df.groupby("group_id", sort=True).indices

    # --- NEW: global sampling from all groups ---
    if sample_all_groups:
        all_gids = list(gmeta.index)
        n_keep = max(1, int(len(all_gids) * sample_frac))
        group_ids = rng.choice(all_gids, size=n_keep, replace=False)
        print(f"[make_bagged_groups] Sampling bags from {n_keep}/{len(all_gids)} groups "
              f"(sample_frac={sample_frac:.2f})")

    bag_rows = []
    bag_to_idx: Dict[int, np.ndarray] = {}
    bag_id = 0

    def _subset_exo_features(sub_df: pd.DataFrame, base_row: Dict[str, object]) -> Dict[str, object]:
        row = dict(base_row)
        if not group_extra_from_subset:
            return row
        for ax in ["vx_in", "vy_in", "vz_in"]:
            s = sub_df[ax].to_numpy()
            row[f"{ax}_q10"]  = float(np.percentile(s, 10))
            row[f"{ax}_q50"]  = float(np.percentile(s, 50))
            row[f"{ax}_q90"]  = float(np.percentile(s, 90))
            row[f"{ax}_mean"] = float(np.mean(s))
            row[f"{ax}_std"]  = float(np.std(s, ddof=0))
        for om in ["omega1_in", "omega2_in"]:
            if om in sub_df:
                s = sub_df[om].to_numpy()
                row[f"{om}_mean"] = float(np.mean(s))
                row[f"{om}_std"]  = float(np.std(s, ddof=0))
        return row

    def _targets_for(group_row: pd.Series, sub_df: pd.DataFrame | None) -> Dict[str, float]:
        has_rot = bool(group_row.get("has_rotation", 0))
        if targets.lower() == "bag":
            ac = compute_group_ACs(sub_df, has_rotation=has_rot)
        else:
            ac = {k: float(group_row[k]) for k in [
                "alpha_t_x", "alpha_t_z", "alpha_NE", "alpha_E_tr", "alpha_E_rot", "alpha_E_tot"
            ] if k in group_row}
        for k in ["alpha_t_x","alpha_t_z","alpha_NE","alpha_E_tr","alpha_E_rot","alpha_E_tot"]:
            if k not in ac:
                ac[k] = np.nan
        return ac

    for gid in group_ids:
        if gid not in by_gid:
            continue
        all_idx = by_gid[gid]
        if len(all_idx) == 0:
            continue

        g_row = gmeta.loc[gid]

        for _ in range(bags_per_group):
            choice = rng.choice(all_idx, size=bag_size, replace=True)
            bag_to_idx[bag_id] = choice
            sub_df = collision_df.iloc[choice]

            base = dict(g_row)
            base["bag_id"] = int(bag_id)
            base["group_id"] = int(gid)

            exo = _subset_exo_features(sub_df, base)
            tgt = _targets_for(g_row, sub_df)
            exo.update(tgt)

            bag_rows.append(exo)
            bag_id += 1

    bags_df = pd.DataFrame(bag_rows)
    for k in ["alpha_t_x","alpha_t_z","alpha_NE","alpha_E_tr","alpha_E_rot","alpha_E_tot"]:
        if k in bags_df.columns:
            bags_df[k] = bags_df[k].clip(0.0, 1.0)

    return {
        "bags_df": bags_df,
        "bag_to_idx": bag_to_idx,
        "feature_cols": list(collision_feat_cols or [])
    }

__all__ = [
    "PhysicsConfig",
    "parse_folder_name",
    "parse_file_name",
    "derive_energies",
    "compute_group_ACs",
    "read_vel_file",
    "read_omega_file",
    "infer_groups",
    "assign_group_ids",
    "build_dataframes",
    "find_numeric_issues",
]
