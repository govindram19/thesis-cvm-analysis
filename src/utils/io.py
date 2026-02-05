from pathlib import Path
import pandas as pd

def load_label_dict(labels_csv: Path) -> dict:
    """
    Returns mapping:
      basename (with extension) -> label_int (1..6)
    Also allows lookup by stem.
    """
    df = pd.read_csv(labels_csv)
    label_dict = {}
    for _, row in df.iterrows():
        raw = str(row["filename"]).strip()
        base = Path(raw).name
        stem = Path(base).stem
        lbl = int(row["label"])
        label_dict[base] = lbl
        label_dict[stem] = lbl
    return label_dict
