"""
src/preprocessing.py  - Fixed: Windows paths + robust categorical encoding
"""
import os, numpy as np, pandas as pd, joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler, LabelEncoder

TARGET_COL = "label"
META_COLS  = ["attack_type", "attack_cat", "difficulty"]

def _detect_format(df):
    cols = [c.strip().lower() for c in df.columns]
    if "label" in cols and any("flow" in c for c in cols):         return "cicids"
    if "attack_cat" in cols or ("proto" in cols and "state" in cols): return "unsw"
    if df.shape[1] in (42, 43) and "duration" not in df.columns:  return "nslkdd"
    if "duration" in cols and "protocol_type" in cols:             return "synthetic"
    return "unknown"

def _load_cicids(df):
    df.columns = [c.strip() for c in df.columns]
    label_col  = next((c for c in df.columns if c.lower() == "label"), None)
    if not label_col:
        raise ValueError("CIC-IDS dataset has no 'Label' column.")
    df["label"]       = (df[label_col].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    df["attack_type"] = df[label_col].astype(str).str.strip()
    df.drop(columns=[label_col], errors="ignore", inplace=True)
    drop = ["Flow ID","Source IP","Source Port","Destination IP",
            "Destination Port","Timestamp",
            "flow_id","source_ip","source_port","destination_ip",
            "destination_port","timestamp"]
    df.drop(columns=[c for c in drop if c in df.columns], errors="ignore", inplace=True)
    for col in df.columns:
        if col not in ["label", "attack_type"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

def _load_unsw(df):
    df.columns = [c.strip().lower() for c in df.columns]
    if "label" in df.columns:
        df["label"] = df["label"].astype(int)
    elif "attack_cat" in df.columns:
        df["label"] = (df["attack_cat"].astype(str).str.strip().str.lower() != "normal").astype(int)
    else:
        raise ValueError("UNSW-NB15: cannot find label column.")
    if "attack_cat" in df.columns:
        df["attack_type"] = df["attack_cat"].astype(str).str.strip()
    df.drop(columns=["id","srcip","sport","dstip","dsport","attack_cat"],
            errors="ignore", inplace=True)
    for col in df.columns:
        if col not in ["label","attack_type","proto","state","service"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df

NSL_COLS = [
    "duration","protocol_type","service","flag","src_bytes","dst_bytes","land",
    "wrong_fragment","urgent","hot","num_failed_logins","logged_in","num_compromised",
    "root_shell","su_attempted","num_root","num_file_creations","num_shells",
    "num_access_files","num_outbound_cmds","is_host_login","is_guest_login","count",
    "srv_count","serror_rate","srv_serror_rate","rerror_rate","srv_rerror_rate",
    "same_srv_rate","diff_srv_rate","srv_diff_host_rate","dst_host_count",
    "dst_host_srv_count","dst_host_same_srv_rate","dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate","dst_host_srv_diff_host_rate","dst_host_serror_rate",
    "dst_host_srv_serror_rate","dst_host_rerror_rate","dst_host_srv_rerror_rate",
    "attack_type","difficulty"
]

def _load_nslkdd(df):
    if df.shape[1] == len(NSL_COLS):
        df.columns = NSL_COLS
    elif df.shape[1] == len(NSL_COLS) - 1:
        df.columns = NSL_COLS[:-1]
    df.drop(columns=["difficulty"], errors="ignore", inplace=True)
    df["label"] = (df["attack_type"].astype(str).str.strip() != "normal").astype(int)
    return df

def load_dataset(path: str, dataset_name: str = "auto") -> pd.DataFrame:
    # Normalise path separators (fix Windows backslash issues)
    path = os.path.normpath(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df  = pd.read_csv(path, low_memory=False)
    print(f"[load_dataset] Raw shape: {df.shape}")
    fmt = dataset_name if dataset_name != "auto" else _detect_format(df)
    print(f"[load_dataset] Format: {fmt.upper()}")
    if   fmt == "cicids":    df = _load_cicids(df)
    elif fmt == "unsw":      df = _load_unsw(df)
    elif fmt == "nslkdd":    df = _load_nslkdd(df)
    elif fmt in ("synthetic", "unknown"):
        if TARGET_COL not in df.columns:
            raise ValueError(f"Column '{TARGET_COL}' not found.")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    thresh = int(len(df) * 0.4)
    df.dropna(axis=1, thresh=thresh, inplace=True)
    print(f"[load_dataset] Clean shape: {df.shape} | Attack rate: {df[TARGET_COL].mean()*100:.1f}%")
    return df


class Preprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler         = StandardScaler()
        self.feature_names  = []
        self._fitted        = False

    # -- Returns list of string (object dtype) feature columns -------------
    def _cat_cols(self, df: pd.DataFrame) -> list:
        skip = {TARGET_COL, "attack_type", "attack_cat", "difficulty"}
        return [c for c in df.columns
                if c not in skip and str(df[c].dtype) in ("object", "string")]

    # -- Fill NaN / inf ----------------------------------------------------
    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        num_cols = df.select_dtypes(include=[np.number]).columns
        if len(num_cols):
            df[num_cols] = df[num_cols].fillna(df[num_cols].median())
        obj_cols = df.select_dtypes(include=["object", "string"]).columns
        df[obj_cols] = df[obj_cols].fillna("unknown")
        return df

    # -- LabelEncode every string column -----------------------------------
    def _encode(self, df: pd.DataFrame, fit: bool) -> pd.DataFrame:
        df = df.copy()
        for col in self._cat_cols(df):
            vals = df[col].astype(str)
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(vals).astype(int)
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is None:
                    df[col] = 0
                    continue
                known = set(le.classes_)
                vals  = vals.apply(lambda v: v if v in known else le.classes_[0])
                df[col] = le.transform(vals).astype(int)
        return df

    # -- Hard fallback: force any surviving object cols to numeric ---------
    @staticmethod
    def _force_numeric(df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in df.select_dtypes(include=["object", "string"]).columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(float)
        return df

    # -- Public API --------------------------------------------------------
    def fit_transform(self, df: pd.DataFrame):
        df = df.drop(columns=[c for c in META_COLS if c in df.columns], errors="ignore")
        y  = df[TARGET_COL].values
        X  = df.drop(columns=[TARGET_COL])
        X  = self._clean(X)
        X  = self._encode(X, fit=True)
        X  = self._force_numeric(X)          # <- safety net for any stragglers
        self.feature_names = X.columns.tolist()
        Xs = self.scaler.fit_transform(X.values)
        self._fitted = True
        return Xs, y

    def transform(self, df: pd.DataFrame):
        if not self._fitted:
            raise RuntimeError("Preprocessor must be fitted first.")
        df    = df.drop(columns=[c for c in META_COLS if c in df.columns], errors="ignore")
        has_y = TARGET_COL in df.columns
        y     = df[TARGET_COL].values if has_y else None
        X     = df.drop(columns=[TARGET_COL], errors="ignore")
        X     = self._clean(X)
        X     = self._encode(X, fit=False)
        X     = self._force_numeric(X)        # <- safety net
        for c in self.feature_names:
            if c not in X.columns:
                X[c] = 0
        X  = X[self.feature_names]
        Xs = self.scaler.transform(X.values)
        return (Xs, y) if has_y else Xs

    def save(self, path: str = "outputs/models/preprocessor.pkl"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        joblib.dump(self, path)
        print(f"[Preprocessor] Saved -> {path}")

    @staticmethod
    def load(path: str = "outputs/models/preprocessor.pkl") -> "Preprocessor":
        obj = joblib.load(path)
        print(f"[Preprocessor] Loaded <- {path}")
        return obj


def split_dataset(df: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    tr, te = train_test_split(df, test_size=test_size,
                              random_state=seed, stratify=df[TARGET_COL])
    print(f"[split_dataset] Train: {len(tr):,} | Test: {len(te):,}")
    return tr, te
