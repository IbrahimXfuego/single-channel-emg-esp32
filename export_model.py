"""Generate the compact forest and numerical constants for vote600.cpp."""
from pathlib import Path
import struct
import json
import numpy as np
from scipy.signal import firwin

EXPORT = Path(__file__).resolve().parent / "model_exports"


def header_array(kind, name, values):
    a = np.asarray(values)
    def literal(item):
        if isinstance(item, list):
            return "{" + ", ".join(map(literal, item)) + "}"
        return f"{float(item):.9e}f" if kind == "float" else str(int(item))
    dimensions = "".join(f"[{n}]" for n in a.shape)
    return f"inline constexpr {kind} {name}{dimensions} = {literal(a.tolist())};"


def export(m):
    EXPORT.mkdir(exist_ok=True)
    forest = bytearray()
    roots = []
    for estimator in m["tree"].estimators_:
        tree = estimator.tree_
        roots.append(len(forest)//8)
        for i, feature in enumerate(tree.feature):
            if tree.children_left[i] < 0:
                if np.count_nonzero(tree.value[i]) != 1:
                    raise ValueError("Firmware needs pure leaves. Check duplicate training features.")
                forest.extend(struct.pack("<fHBB",0,0,255,tree.value[i].argmax()))
            else:
                assert tree.children_left[i] == i+1
                threshold = np.float32(tree.threshold[i])
                if threshold > tree.threshold[i]:
                    threshold = np.nextafter(threshold, np.float32(-np.inf))
                forest.extend(struct.pack("<fHBB",threshold,tree.children_right[i]-i,feature,0))
    assert len(roots)==120
    (EXPORT/"vote600.bin").write_bytes(forest)
    angles = -2*np.pi*np.arange(1000)/1000
    arrays = dict(fir=firwin(101,.2,window=("kaiser",5.0)), cosine=np.cos(angles), sine=np.sin(angles),
                  mu=m["window_scaler"].mean_, sigma=m["window_scaler"].scale_,
                  bandMu=m["band_scaler"].mean_, bandSigma=m["band_scaler"].scale_,
                  lda=m["lda"].coef_, ldaBias=m["lda"].intercept_,
                  first=m["layer"][0], bias=m["layer"][1],
                  head=m["head"].coef_, headBias=m["head"].intercept_)
    lines = ["#pragma once", "namespace frozen {", header_array("uint32_t","roots",roots)]
    lines.extend(header_array("float",k,v) for k,v in arrays.items())
    lines.append("inline constexpr const char* labels[] = {" + ", ".join(map(json.dumps,m["labels"])) + "};")
    lines.append("}")
    header = "\n".join(lines)
    (EXPORT/"vote600.hpp").write_text(header,encoding="ascii")
    print("Generated",len(forest),"forest bytes in",EXPORT)
