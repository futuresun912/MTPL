"""Load raw regression tasks. See DATASETS.md for protocols and caveats."""
import csv
import hashlib
import io
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
from scipy.io import loadmat


_GITHUB = "https://raw.githubusercontent.com/"
_UCI = "https://archive.ics.uci.edu/"
_GPML = "https://gaussianprocess.org/gpml/data/"
_SOURCES = {
    "sarcos_01.mat": (
        _GITHUB + "JiankunWang912/MTPL/02ba30ea02e8d24f35b724d3f07bb581d63009e3/data/SARCOS/sarcos_01.mat",
        "20d68afab8f8efae7348552db0818ad51d61b017f97e20766b0c5a8067943ee6"),
    "sarcos_inv.mat": (
        _GPML + "sarcos_inv.mat",
        "b8a249733253ba6097372fedee7696833fcf30de42037d5b4a7227f21a6d1d97"),
    "sarcos_inv_test.mat": (
        _GPML + "sarcos_inv_test.mat",
        "161a59b5c3b4f4b404584323f181607b2acbe620eb134dc720760dc3f38f5cec"),
    "school.mat": (
        _GITHUB + "jiayuzhou/MALSAR/master/data/school.mat",
        "57fb3238fdd03a9aa17276e2ce18d9bbb5d128c3261e794fe6233b58b6909068"),
    "conjointAnalysisComputerBuyers.mat": (
        _GITHUB + "probml/pmtk3/master/data/conjointAnalysisComputerBuyers/conjointAnalysisComputerBuyers.mat",
        "6e6b5f98f438c7d15ed6c7adab44322c9345f52263a4f3026322019f184679b5"),
    "parkinsons_updrs.data": (
        _UCI + "ml/machine-learning-databases/parkinsons/telemonitoring/parkinsons_updrs.data",
        "f2c7d5025dec4e92e7feae367a5f7ccf58789a10ac6b54bdf15976c599f9dd39"),
    "isolet.zip": (
        _UCI + "static/public/54/isolet.zip",
        "fe2e0d45f1057d112e051d309070992fc178e7f6922cc7b4e8b2bd310303a053"),
    "sales.zip": (
        _UCI + "static/public/396/sales+transactions+dataset+weekly.zip",
        "dededa20f199af8f2bb96184bb1696befda902849a700bde283fe763afc90ba9"),
    "realEstate_trans.csv": (
        _GITHUB + "drabastomek/practicalDataAnalysisCookbook/master/Data/Chapter01/realEstate_trans.csv",
        "c3184c575d8260bc6f59958e732ecf34450c5d9589c9221e8f0e9c79fbf9167d"),
    "wq_openml.arff": (
        "https://www.openml.org/data/v1/download/21230448/wq.arff",
        "0ad0f9f74d1835e710c8bfdc8e4e1cb6991ca0bb4dda945f607f736e5eb93abe"),
    "rf1.arff": (
        _GITHUB + "tsoumakas/mulan/43f6389095ad71984264db4387a8074b22bc7d4a/data/multi-target/rf1.arff",
        "32b3662ed75b53801f623ce0c798680393c57fa033b78820cbef211c9f0620db"),
}


def _source(root, filename):
    url, digest = _SOURCES[filename]
    dst = Path(root) / filename
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file():
        if hashlib.sha256(dst.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch in cached file {dst}")
        return dst
    with urlopen(url, timeout=120) as resp:
        data = resp.read()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Checksum mismatch downloading {url}")
    with NamedTemporaryFile(dir=dst.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, dst)
    return dst


def _isolet(archive):
    """Split the ordered speakers into the five original sets before fitting PCA."""
    with ZipFile(archive) as z:
        tasks = []
        for filename in ("isolet1+2+3+4.data.Z", "isolet5.data.Z"):
            # These are UNIX compress .Z members inside the UCI zip.
            payload = z.read(filename)
            try:
                import unlzw3
                raw = unlzw3.unlzw(payload)
            except ImportError:
                raw = subprocess.run(["gzip", "-dc"], input=payload,
                                     stdout=subprocess.PIPE, check=True).stdout
            data = np.loadtxt(io.BytesIO(raw), delimiter=",")
            if filename.startswith("isolet1"):
                tasks.extend(np.split(data, [1560, 3120, 4680]))
            else:
                tasks.append(data)
    return [(a[:, :617], a[:, 617]) for a in tasks]


def _tasks(name, root):
    def read(filename):
        return _source(root, filename)

    if name == "Computer":
        a = loadmat(read("conjointAnalysisComputerBuyers.mat"))
        # "designMarix" is the actual PMTK variable. Column 0 is the bias.
        return [(a["designMarix"][:, 1:], y) for y in a["likeBuy"]]
    if name == "School":
        a = loadmat(read("school.mat"), simplify_cells=True)
        return [(x[:, :-1], y) for x, y in zip(a["X"], a["Y"])]
    if name in ("Parkinsons", "Parkinsons_total"):
        a = np.loadtxt(read("parkinsons_updrs.data"), skiprows=1, delimiter=",")
        target = 4 if name == "Parkinsons" else 5
        return [(b[:, 6:], b[:, target]) for b in (a[a[:, 0] == i] for i in range(1, 43))]
    if name in ("SARCOS", "SARCOS_demo"):
        a = loadmat(read("sarcos_01.mat"), simplify_cells=True)
        def join(key, task):
            return np.concatenate([a[s][key][task] for s in ("trSet", "vaSet", "teSet")])
        return [(join("X", j), join("Y", j)) for j in range(7)]
    if name == "SARCOS_full":
        a = np.vstack([loadmat(read(key + ".mat"))[key] for key in ("sarcos_inv", "sarcos_inv_test")])
        return [(a[:, :21], a[:, j]) for j in range(21, 28)]
    if name == "Isolet":
        return _isolet(read("isolet.zip"))
    if name == "Sales":
        with ZipFile(read("sales.zip")) as z:
            with z.open("Sales_Transactions_Dataset_Weekly.csv") as src:
                a = np.loadtxt(src, skiprows=1, delimiter=",", usecols=range(55, 107))
        windows = np.lib.stride_tricks.sliding_window_view(a, 6, axis=1)
        return [(w[:, :5], w[:, 5]) for w in windows]
    if name == "Housing":
        # Each of the five sale dates defines a task. Keep prices in dollars.
        by_day = {}
        columns = ("zip", "beds", "baths", "sq__ft", "latitude", "longitude", "price")
        with read("realEstate_trans.csv").open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                by_day.setdefault(row["sale_date"], []).append([float(row[k]) for k in columns])
        return [(a[:, :6], a[:, 6]) for a in map(np.asarray, by_day.values())]
    if name == "WQ":
        # The paper predicts the 16 chemical properties from 14 bioindicators.
        a = np.loadtxt(read("wq_openml.arff"), comments="@", delimiter=",")
        return [(a[:, 16:], a[:, j]) for j in range(16)]
    if name == "RF1":
        a = np.genfromtxt(read("rf1.arff"), comments="@", delimiter=",", missing_values="?")
        # Early records lack older lags. Use the closest available reading
        # for the same gauge in the same row. Targets start at column 64.
        lag = a[:, :64].reshape(-1, 8, 8)
        for k in range(1, 8):
            np.copyto(lag[:, k], lag[:, k-1], where=np.isnan(lag[:, k]))
        return [(lag.reshape(-1, 64), a[:, j]) for j in range(64, 72)]
    raise ValueError(f"Unknown dataset: {name}")


def load(name, root):
    """Return (list of n by d arrays, list of n-vectors), unscaled and without bias."""
    pairs = _tasks(name, root)
    xs, ys = [], []
    for X, y in pairs:
        x = np.array(X, dtype=float, order="C", copy=True)
        y = np.array(y, dtype=float, copy=True).ravel()
        if x.ndim != 2 or x.shape[0] != len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Invalid design matrix or target in {name}")
        xs.append(x)
        ys.append(y)
    return xs, ys
