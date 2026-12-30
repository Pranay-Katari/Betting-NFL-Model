"""Isolate XGBoost's OpenMP runtime from PyTorch on macOS."""

import sys
import numpy as np
from xgboost import XGBClassifier, XGBRegressor

if __name__ == "__main__":
    source, target, prefix, seed = sys.argv[1:]
    data = np.load(source)
    options = dict(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.04,
        min_child_weight=5,
        reg_lambda=10,
        n_jobs=1,
        random_state=int(seed),
    )
    clf = XGBClassifier(**options).fit(data["x"], data["c"])
    reg = XGBRegressor(**options).fit(data["x"], data["y"])
    clf.save_model(prefix + "-completion.ubj")
    reg.save_model(prefix + "-yards.ubj")
    np.save(
        target,
        np.c_[clf.predict_proba(data["query"])[:, 1], reg.predict(data["query"])],
    )
