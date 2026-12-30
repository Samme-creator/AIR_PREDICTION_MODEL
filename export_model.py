# Paste as a new last cell in your notebook and run it. It creates model.json.
import json, numpy as np

prep, gbm = final_model.named_steps["prep"], final_model.named_steps["model"]
num = prep.named_transformers_["num"]
cats = prep.named_transformers_["cat"].categories_

trees = [[[ [float(n["value"])] if n["is_leaf"] else
            [int(n["feature_idx"]), float(n["num_threshold"]), int(n["left"]), int(n["right"])]
            for n in p.nodes] for p in it] for it in gbm._predictors]

model = {
    "num": num_features, "cat": cat_features,
    "median": num.named_steps["imp"].statistics_.tolist(),
    "center": num.named_steps["scale"].center_.tolist(),
    "scale": num.named_steps["scale"].scale_.tolist(),
    "cats": [list(map(str, c)) for c in cats],
    "classes": list(le.classes_),
    "base": np.ravel(gbm._baseline_prediction).tolist(),
    "trees": trees,
    "season": {int(k): str(v) for k, v in data.groupby("month")["season"].first().items()},
    "weekend": {int(k): int(v) for k, v in data.groupby(data["timestamp"].dt.dayofweek)["is_weekend"].first().items()},
}

# Check that the exported trees give the same answers as scikit-learn
Z = prep.transform(X_test.iloc[:200])
def score(x, k):
    total = model["base"][k]
    for it in trees:
        t, i = it[k], 0
        while len(t[i]) > 1:
            f, th, l, r = t[i]
            i = l if x[f] <= th else r
        total += t[i][0]
    return total
mine = [int(np.argmax([score(x, k) for k in range(len(model["base"]))])) for x in Z]
assert (np.array(mine) == final_model.predict(X_test.iloc[:200])).all(), "Export does not match"

with open("model.json", "w") as f:
    json.dump(model, f, separators=(",", ":"))
print("model.json saved and verified")
try:
    from google.colab import files
    files.download("model.json")
except ImportError:
    pass
