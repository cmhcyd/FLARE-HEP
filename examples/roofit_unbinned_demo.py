"""Optional PyROOT adapter: python -m examples.roofit_unbinned_demo."""
import json
import numpy as np
from flare_hep.utils.modeling_bias import paired_bootstrap, score_window


def run(fit, mass, scores, signal_scores, data_ids, signal_ids, reps=100):
    cuts = {'nominal': (.2, .9), 'tight': (.4, .9)}
    def measure(mult):
        out = {}
        for name, bounds in cuts.items():
            keep = score_window(scores, *bounds, closed='left', nonfinite='raise')
            passed = score_window(signal_scores, *bounds, closed='left', nonfinite='raise')
            eff = mult['mc'] @ passed / mult['mc'].sum()
            # Repeat observations, not a weighted likelihood with altered errors.
            observed = np.repeat(mass[keep], mult['data'][keep])
            if not len(observed) or not eff:
                return None
            value = fit(observed)
            if value is None:
                return None
            out[name] = (value, eff)
        return out
    return paired_bootstrap({'data': data_ids, 'mc': signal_ids}, measure, reps=reps, seed=3686)


if __name__ == '__main__':
    import ROOT as R
    R.RooMsgService.instance().setGlobalKillBelow(R.RooFit.WARNING)
    def fit(values):
        x = R.RooRealVar('x','x',-6.,6.)
        data = R.RooDataSet.from_numpy({'x':values},[x])
        assert data.numEntries() == len(values)
        # Synthetic fixture only. Replace this callback with the analysis fit.
        peak = R.RooGaussian('peak','peak',x,R.RooFit.RooConst(0.),R.RooFit.RooConst(.6))
        flat = R.RooUniform('flat','flat',R.RooArgSet(x))
        frac = R.RooRealVar('frac','frac',.5,0.,1.)
        pdf = R.RooAddPdf('model','model',[peak,flat],[frac])
        result = pdf.fitTo(data,Save=True,PrintLevel=-1)
        if result.status() == 0 and result.covQual() == 3:
            return frac.getVal()*len(values)
        return None
    rng = np.random.default_rng(3686)
    mass = np.r_[rng.normal(0,.6,500),rng.uniform(-6,6,1000)]
    scores = np.r_[rng.beta(3,2,500),rng.beta(2,4,1000)]
    report = run(fit,mass,scores,rng.beta(3,2,3000),np.arange(1500),np.arange(3000))
    assert report['valid'] >= 95 and report['selections']['tight']['delta_error'] > 0
    print(json.dumps(report,allow_nan=False))
