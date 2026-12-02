"""Training-fitted additive channels and reproducible member views."""
import numpy as np


def settings(route):
    c,rest=route[1:].split("m");m,rest=rest.split("s");s,p=rest.split("p")
    return tuple(map(int,(c,m,s,p)))


def extra_channels(enc,x,q):
    a=enc._array(x);b=enc._array(q)
    counts=[];flags=[]
    if len(enc.numeric_indices_):
        na=np.isnan(a[:,enc.numeric_indices_].astype(float));nq=np.isnan(b[:,enc.numeric_indices_].astype(float))
        rate=na.mean(0);ids=np.flatnonzero((rate>=.02)&(rate<=.98))
        if len(ids)>50:ids=np.sort(ids[np.argsort(-rate[ids],kind="stable")[:50]])
        flags.extend((na[:,j],nq[:,j]) for j in ids)
    if enc.ordinal_ is not None:
        ca=enc.ordinal_.transform(a[:,enc.category_indices_]).astype(int)
        cb=enc.ordinal_.transform(b[:,enc.category_indices_]).astype(int)
        for j in range(ca.shape[1]):
            v,u=ca[:,j],cb[:,j]
            invalid=v<0
            if invalid.any() and not invalid.all():flags.append((invalid,u<0))
            n=len(np.unique(v[~invalid]))
            if n<=20:continue
            # OrdinalEncoder can reserve a gap for a missing level.
            unk=max(len(enc.ordinal_.categories_[j]),int(v.max())+1)
            lookup=np.log1p(np.bincount(np.where(invalid,unk,v),minlength=unk+1))
            tx=lookup[np.where(invalid,unk,v)];tq=lookup[np.where(u<0,unk,u)]
            if np.all(tx==tx[0]):continue
            mu,scale=tx.mean(),tx.std()+1e-6
            counts.append((n,np.clip((tx-mu)/scale,-100,100),np.clip((tq-mu)/scale,-100,100)))
    return counts,flags


class MemberFeatures:
    def __init__(self, X, query, categorical_indices, *, threshold, width):
        from .views import encode, feature_arrays

        parts, encoder = encode(X, query, categorical_indices)
        self.extras = extra_channels(encoder, X, query)
        self.x, self.q, self.mask, continuous = feature_arrays(parts, threshold)
        self.continuous = np.arange(len(self.mask)) < continuous
        self.cap = width

    def prepare(self, route, *, members):
        count,missing,sign,order=settings(route)
        cols=[(a,b) for n,a,b in self.extras[0] if count and n>count]
        if missing:cols.extend(self.extras[1])
        x,q,mask=self.x,self.q,self.mask
        if cols:
            x=np.column_stack([x]+[a for a,_ in cols]).astype(np.float32)
            q=np.column_stack([q]+[b for _,b in cols]).astype(np.float32)
            mask=np.r_[mask,np.zeros(len(cols),bool)]
        width=len(mask)
        limit=min(self.cap or width,width)
        keep=np.arange(width) if limit==width else np.sort(np.random.default_rng(1).permutation(width)[:limit])
        w=width if order==2 else limit
        rng=np.random.default_rng(31027)
        base,offset=rng.permutation(w),rng.permutation(w)
        for i in range(members):
            ids=keep
            if order:
                latin=base[(i-offset)%w]
                ids=latin[:limit] if order==2 else keep[latin]
            a=np.ascontiguousarray(x[:,ids]);b=np.ascontiguousarray(q[:,ids])
            if sign:
                signs=np.ones(width,np.float32)
                continuous=np.flatnonzero(self.continuous)
                signs[continuous]=np.random.default_rng([31991,i]).choice([-1.,1.],size=len(continuous))
                a=a*signs[ids];b=b*signs[ids]
            yield a,b,mask[ids]
