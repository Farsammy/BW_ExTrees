import os
import sys
import json
import joblib
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
import pandas as pd
from pathlib import Path

# -----------------------------
# Resolve to the folder containing this script
# -----------------------------
BASE_DIR = Path(__file__).resolve().parent

# -----------------------------
# Defaults if feature_order.json is missing
# -----------------------------
DEFAULT_FEATS = [
    ('WH',  'Withers height (cm)'),
    ('BL',  'Body length (cm)'),
    ('CG',  'Chest girth (cm)'),
    ('PG',  'Paunch circumference (cm)'),
    ('FL',  'Face length (cm)'),
    ('LBE', 'Length between ears (cm)'),
    ('EL',  'Ear length (cm)'),
    ('TW',  'Tail width (cm)'),
]

SUPPORTED_TYPES = ["ExtraTrees"]  # Only ExtraTrees model is supported

# -----------------------------
# Utilities to discover saved artifacts (next to this file)
# -----------------------------
def discover_available_models():
    """Return a list of model types that have either a pipeline or a model file in the same folder."""
    available = []
    for m in SUPPORTED_TYPES:
        pipe = BASE_DIR / f"pipeline_{m}.joblib"
        mdl  = BASE_DIR / f"model_{m}.joblib"
        if pipe.exists() or mdl.exists():
            available.append(m)
    return available or ["ExtraTrees"]  # default choice if none found

def load_feature_order():
    """Load feature order from local feature_order.json; else return DEFAULT_FEATS."""
    path = BASE_DIR / "feature_order.json"
    if path.exists():
        try:
            with open(path, "r") as f:
                cols = json.load(f)
            # map saved codes to friendly labels using defaults when possible
            label_map = {code: label for code, label in DEFAULT_FEATS}
            feats = [(c, label_map.get(c, c)) for c in cols]
            return feats
        except Exception:
            pass
    return DEFAULT_FEATS

def load_predictor(model_type: str):
    """
    Returns (predict_fn, load_mode, needs_warning)
    - predict_fn: callable(df: pandas.DataFrame) -> np.ndarray shape (n,)
    - load_mode: 'pipeline' | 'model+scaler' | 'model_only'
    - needs_warning: bool (True if no scaler/pipeline)
    """
    pipe_path   = BASE_DIR / f"pipeline_{model_type}.joblib"
    model_path  = BASE_DIR / f"model_{model_type}.joblib"
    scaler_path = BASE_DIR / f"scaler_{model_type}.joblib"

    if pipe_path.exists():
        pipe = joblib.load(pipe_path)
        def predict_fn(df):
            return np.asarray(pipe.predict(df)).ravel()
        return predict_fn, "pipeline", False

    scaler = joblib.load(scaler_path) if scaler_path.exists() else None

    if model_path.exists():
        model = joblib.load(model_path)
        def predict_fn(df):
            X = df.values
            if scaler is not None:
                X = scaler.transform(X)
            return np.asarray(model.predict(X)).ravel()
        return predict_fn, ("model+scaler" if scaler is not None else "model_only"), (scaler is None)

    raise FileNotFoundError(
        f"Could not find 'pipeline_{model_type}.joblib' or 'model_{model_type}.joblib' next to this file."
    )

# -----------------------------
# Tkinter App
# -----------------------------
class BWApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Prediction of Sheep Body Weight (Kg)")
        self.geometry("580x440")
        self.resizable(False, False)

        self.feats = load_feature_order()
        self.available_models = discover_available_models()

        self._build_ui()

    def _build_ui(self):
        pad = 10

        header = ttk.Label(self, text="🐄 Body Weight Predictor", font=("Courier New", 18, "bold"))
        header.pack(pady=(14, 4))

        # Developer line (smaller font)
        dev_label = ttk.Label(
            self,
            text="Developers: Farhat Iqbal, Zil e Huma, and Muhammad Ali \n",
            font=("Courier New", 10),
            foreground="#555",   # optional softer gray
            justify="center"
        )
        dev_label.pack(pady=(0, 2))
        
        # Instruction line (larger font)
        instr_label = ttk.Label(
            self,
            text="Enter body measurements of the sheep below:",
            font=("Courier New", 12, "bold"),
            justify="center"
        )
        instr_label.pack(pady=(0, 10))
        frm_top = ttk.Frame(self)
        frm_top.pack(fill="x", padx=pad)

        # Inputs grid
        self.entries = {}
        style = ttk.Style()
        style.configure("Bold.TLabelframe.Label", font=("Courier New", 12, "bold"))
        frm_inputs = ttk.LabelFrame(self, text="Measurements", style="Bold.TLabelframe")
        frm_inputs.pack(fill="both", expand=False, padx=pad, pady=(12, 8))

        # Two-column layout of entry fields
        for idx, (code, label) in enumerate(self.feats):
            r = idx // 2
            c = (idx % 2) * 2  # label in c, entry in c+1
            ttk.Label(frm_inputs, text=label).grid(row=r, column=c, sticky="w", padx=(10, 6), pady=6)
            var = tk.StringVar()
            ent = ttk.Entry(frm_inputs, textvariable=var, width=16)
            ent.grid(row=r, column=c+1, sticky="w", padx=(0, 10), pady=6)
            self.entries[code] = var

        # Result + info
        frm_actions = ttk.Frame(self)
        frm_actions.pack(fill="x", padx=pad, pady=(8, 0))
        self.info_var = tk.StringVar(value="")
        self.result_var = tk.StringVar(value="")  # Start with a blank result
        
        style = ttk.Style()
        style.configure("Big.TButton", font=("Segoe UI", 11))
        predict_btn = ttk.Button(frm_actions, text="Predict", command=self.on_predict, style="Big.TButton")
        predict_btn.grid(row=0, column=0, sticky="w")

        clear_btn = ttk.Button(frm_actions, text="Clear", command=self.on_clear, style="Big.TButton")
        clear_btn.grid(row=0, column=1, sticky="e")

        self.bind("<Return>", lambda e: self.on_predict())

        ttk.Label(frm_actions, textvariable=self.info_var, foreground="#666").grid(row=0, column=2, sticky="e")
        frm_actions.columnconfigure(1, weight=1)

        frm_out = ttk.LabelFrame(self, text="Predicted Body Weight (Kg)", style="Bold.TLabelframe")
        frm_out.pack(fill="x", padx=pad, pady=(10, 12))

        self.result_label = ttk.Label(
            frm_out, textvariable=self.result_var, font=("Courier New", 16, "bold"),
            width=12, relief="solid", anchor="center",foreground='#C00000'
        )
        self.result_label.pack(padx=10, pady=12)

    def collect_inputs(self):
        """Validate and return a dict code->float; raises ValueError for invalid."""
        vals = {}
        for code, _ in self.feats:
            s = self.entries[code].get().strip()
            if s == "":
                raise ValueError(f"Please provide a value for {code}.")
            try:
                v = float(s)
            except Exception:
                raise ValueError(f"{code} must be a number.")
            if v < 0:
                raise ValueError(f"{code} must be non-negative.")
            vals[code] = v
        return vals

    def on_predict(self):
        model_type = "ExtraTrees"  # Only ExtraTrees

        try:
            predict_fn, mode, warn = load_predictor(model_type)
        except Exception as e:
            messagebox.showerror("Load Error", str(e))
            self.info_var.set("Load error.")
            return

        try:
            vals = self.collect_inputs()
        except ValueError as ve:
            messagebox.showwarning("Invalid input", str(ve))
            return

        # Build single-row DataFrame with correct column order
        ordered = {code: [vals[code]] for code, _ in self.feats}
        X_df = pd.DataFrame(ordered)

        try:
            y = predict_fn(X_df)
            pred = float(y[0])
            self.result_var.set(f"{pred:.2f}")
            self.info_var.set("" + (" (No scaler!)" if warn else ""))
        except Exception as e:
            messagebox.showerror("Prediction Error", str(e))
            self.info_var.set("Prediction failed.")

    def on_clear(self):
        """Clear all the input fields and reset the result."""
        for entry in self.entries.values():
            entry.set("")
        self.result_var.set("")
        self.info_var.set("")

# -----------------------------
# Entry point
# -----------------------------
if __name__ == "__main__":
    app = BWApp()
    app.mainloop()
