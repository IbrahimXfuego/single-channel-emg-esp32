"""Fit a five-command vote on 500 Hz trials and generate PlatformIO model assets."""
import argparse
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from export_model import export

LABELS = np.array(["close","open","point","rest","thumbs_up"])


def features(holds):
    """Input is baseline-subtracted. Keep filter context around the central 2 s."""
    raw,filtered = [],[]
    for row in holds:
        if row.ndim!=1 or len(row)<1120 or not np.isfinite(row).all():
            raise ValueError("Expected finite trials with at least 1120 samples each")
        mid = len(row)//2
        raw.append(row[mid-500:mid+500])
        down = resample_poly(row,1,5)
        center = len(down)//2
        filtered.append(down[center-100:center+100])
    x = np.maximum(np.stack(raw),0.)
    power = np.abs(np.fft.rfft(x-x.mean(1,keepdims=True)))[:,1:]**2
    bands = np.log1p(power.reshape(len(x),10,50).mean(2))
    signal = np.stack(filtered)
    windows = np.lib.stride_tricks.sliding_window_view(signal,60,axis=1)[:,::10]
    return bands,envelope_features(windows.reshape(-1,60),100)


def fit(holds,labels,layer=None):
    classes, counts = np.unique(labels,return_counts=True)
    if (labels.shape != (len(holds),) or not np.array_equal(classes,LABELS)
            or min(counts)<2):
        raise ValueError("Supply at least two trials per command and one label per hold")
    bands,windows = features(holds)
    bs,ws = StandardScaler(),StandardScaler()
    z,x = bs.fit_transform(bands),ws.fit_transform(windows)
    y = np.repeat(labels,15)
    tree = ExtraTreesClassifier(n_estimators=120,class_weight="balanced",random_state=42).fit(x,y)
    lda = LinearDiscriminantAnalysis(solver="lsqr",shrinkage="auto",priors=np.full(5,.2)).fit(z,labels)
    if layer is None:
        nn = MLPClassifier(hidden_layer_sizes=(16,),alpha=.01,random_state=42,
                           max_iter=3000,learning_rate_init=.01).fit(x,y)
        layer = nn.coefs_[0],nn.intercepts_[0]
    first,bias = layer
    if first.shape!=(7,16) or bias.shape!=(16,):
        raise ValueError("Incompatible hidden layer")
    head = LogisticRegression(max_iter=2000,class_weight="balanced").fit(np.maximum(x@first+bias,0),y)
    return dict(labels=LABELS,tree=tree,lda=lda,head=head,window_scaler=ws,band_scaler=bs,layer=layer)


def predict(model,holds):
    bands,windows = features(holds)
    x = model["window_scaler"].transform(windows)
    z = model["band_scaler"].transform(bands)
    first,bias = model["layer"]
    neural = model["head"].predict_proba(np.maximum(x@first+bias,0)).reshape(-1,15,5).mean(1)
    forest = model["tree"].predict_proba(x).reshape(-1,15,5).mean(1)
    return LABELS[(forest+neural+model["lda"].predict_proba(z)).argmax(1)]


def synthetic(seed):
    rng = np.random.default_rng(seed)
    y = np.repeat(LABELS,6)
    t = np.arange(1500)/500
    waves = [(30+10*i)*(1+.35*np.sin(2*np.pi*(i+2)*t)) for i in range(5)]
    return np.repeat(waves,6,axis=0)+rng.normal(size=(30,len(t))),y


def load(path):
    with np.load(path,allow_pickle=False) as data:
        holds = data["holds"].astype(float)
        if "lengths" in data:
            lengths = data["lengths"]
            if (lengths.shape!=(len(holds),) or lengths.dtype.kind not in "iu"
                    or np.any(lengths<1120) or np.any(lengths>holds.shape[1])):
                raise ValueError("Invalid unpadded trial lengths")
            holds = [row[:size] for row,size in zip(holds,lengths)]
        return holds,data["labels"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo",action="store_true")
    source.add_argument("--train",type=Path)
    parser.add_argument("--test",type=Path)
    parser.add_argument("--layer",type=Path)
    args = parser.parse_args()
    if args.demo and (args.layer or args.test):
        parser.error("Keep synthetic and experimental runs separate")
    if args.test and args.test.resolve()==args.train.resolve():
        parser.error("Use disjoint recording files")
    layer = None
    if args.layer:
        with np.load(args.layer,allow_pickle=False) as f:
            layer = f["first"],f["bias"]
    model = fit(*(synthetic(42) if args.demo else load(args.train)),layer)
    if args.test or args.demo:
        holds,labels = synthetic(43) if args.demo else load(args.test)
        pred = predict(model,holds)
        if labels.shape!=pred.shape or not np.isin(labels,LABELS).all():
            raise ValueError("Invalid test labels")
        if args.demo:
            print("Synthetic smoke test only. No measured EMG data.")
            np.testing.assert_array_equal(pred,labels)
        print("Correct trials:",int((pred==labels).sum()),"/",len(pred))
    export(model)


def envelope_features(windows, rate):
    """Rate-aware features for low-pass EMG envelope data."""
    diff = np.diff(windows, axis=1)
    half = windows.shape[1] // 2
    return np.column_stack((
        windows.mean(1), np.sqrt(np.square(windows).mean(1)), windows.std(1),
        np.percentile(windows, 90, axis=1), windows.max(1),
        np.abs(diff).mean(1) * rate,
        (windows[:, half:].mean(1) - windows[:, :half].mean(1)) * rate / half,
    ))


if __name__=="__main__":
    main()
