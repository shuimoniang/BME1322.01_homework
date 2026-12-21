"""SkinGuard v6. Offline first decision, using already verified probabilities and evidence."""
from math import exp, log, log1p, isfinite

GROUPS = ("12","34","56")
def sigmoid(x):
    if x < 0:
        e=exp(x)
        return e/(1+e)
    return 1/(1+exp(-x))

def log_odds(p):
    if not 0 < p < 1:
        raise ValueError("Expected a probability strictly inside (0,1)")
    return log(p)-log1p(-p)

def link(model,x):
    a,=model["weights"]
    return sigmoid(a*x+model["intercept"])

def gray(p):
    return .35 <= p <= .65

def decide(config, resnet, vit, memberships, comparisons, *, validated_text=None):
    """comparisons = four (training class, cosine) pairs.
    validated_text is the audited ordinal signal on the 0..100 scale or None.
    It is never an arbitrary free-form LLM response.
    """
    if len(memberships)!=3 or min(memberships)<0 or not abs(sum(memberships)-1)<1e-8:
        raise ValueError("Expected three estimated group probabilities")
    if not 0<resnet<1 or not 0<vit<1:
        raise ValueError("Bad model inputs")
    weights=config["w"]
    if len(weights)!=3 or not all(.45<=v<=.55 for v in weights) or not abs(sum(weights)-1.5)<1e-8:
        raise ValueError("Bad group weights")
    w=sum(u*v for u,v in zip(memberships,weights))
    if not .45-1e-8<=w<=.55+1e-8:
        raise ValueError("Model weight out of bounds")
    group=GROUPS[max(range(3),key=memberships.__getitem__)]
    if len(comparisons)!=4 or sorted(c for c,s in comparisons)!=[0,0,1,1] or not all(-1.000001<=s<=1.000001 for c,s in comparisons):
        raise ValueError("Expected two positive and two negative references")
    diff=sum(s if c else -s for c,s in comparisons)/2
    q=link(config["gap"],diff)
    m=w*resnet+(1-w)*vit
    b=link(config["platt"]["chosen"],log_odds(m))
    lock=config["locks"]["chosen_5"]
    delta=lock["cal"]["delta"][group]
    cut=lock["cut"]
    def calibrate(value):
        return sigmoid(log_odds(value)-delta)
    base=.95*b+.05*q
    visual=calibrate(base)
    p=visual
    t=0.
    reason="no_admitted_text"
    if validated_text is not None:
        if type(validated_text)!=int or validated_text not in (10,25,50,75,90):
            raise ValueError("Unexpected text score")
        if validated_text!=50:
            candidate=calibrate(.93*b+.05*q+.02*validated_text/100.)
            if (candidate>=cut)==(visual>=cut) and gray(candidate)==gray(visual):
                p=candidate
                t=.02
                reason="admitted"
            else:
                reason="boundary"
    if not all(isfinite(v) for v in (p,visual,w,m,b,q,delta,cut)):
        raise ValueError("Non-finite result")
    return dict(w=w,group=group,M=m,B=b,Q=q,gap=diff,base=base,visual=visual,
                T=validated_text,weights=[round(.95-t,2),.05,t],offset=delta,
                p=p,positive=p>=cut,cut=cut,gray=gray(p),reason=reason)
