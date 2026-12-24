"""Auditable finite-sample implementations of arXiv:2510.26301v2.

Labels always mean y=1 prefers phi0 over phi1, z=phi0-phi1.
The logistic objective is a SUM plus lambda*||theta||^2/2.
Pooling adds ONE lambda/kappa identity, never a sum of regularizers.
"""
import math
import time
from dataclasses import dataclass
import numpy as np
import torch

KAPPA = 1.0 / (2.0 + math.exp(2.0) + math.exp(-2.0))
DTYPE = torch.float64

def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()

def logistic_fit(z, y, lam, weights=None, initial=None, max_iter=250, tol=2e-6):
    """Fit independent weighted ridge-logistic models together on the GPU.

    weights is [observations, models]. Each column may pool different users.
    Normalizing each model's objective by its sample count only rescales it;
    it does not change lambda's meaning in the unnormalized objective.
    """
    z=z.to(dtype=DTYPE)
    y=y.to(dtype=DTYPE)
    if weights is None: weights=torch.ones((len(z),1),dtype=DTYPE,device=z.device)
    else: weights=weights.to(dtype=DTYPE)
    counts=weights.sum(0).clamp_min(1)
    n_models=weights.shape[1]
    theta=torch.zeros((n_models,z.shape[1]),dtype=DTYPE,device=z.device)
    if initial is not None: theta.copy_(initial.reshape_as(theta))
    theta.requires_grad_(True)
    calls=0
    def closure():
        nonlocal calls
        calls+=1
        with torch.no_grad():
            logits=z@theta.T
            losses=((torch.nn.functional.softplus(logits)-y[:,None]*logits)*weights).sum(0)
            loss=((losses+0.5*lam*theta.square().sum(1))/counts).sum()
            theta.grad=(((torch.sigmoid(logits)-y[:,None])*weights).T@z+lam*theta)/counts[:,None]
        return loss
    start=time.perf_counter()
    # Restarting the limited-memory history helps the hardest pooled models.
    for attempt in range(3):
        opt=torch.optim.LBFGS([theta],lr=1.0,max_iter=max_iter,
            tolerance_grad=tol/10,tolerance_change=1e-14,history_size=30,line_search_fn='strong_wolfe')
        opt.step(closure)
        closure()
        residual=theta.grad.abs().amax(dim=1)
        if float(residual.max())<=tol: break
    sync()
    if not torch.isfinite(theta).all() or float(residual.max())>tol:
        raise RuntimeError(f'Logistic optimizer failed: normalized gradient {float(residual.max()):.3g}')
    return theta.detach(), {'closure_calls':calls,'max_normalized_gradient':float(residual.max()),
                            'seconds':time.perf_counter()-start}

def info_matrix(z, lam, kappa=KAPPA):
    return z.T@z+(lam/kappa)*torch.eye(z.shape[1],dtype=z.dtype,device=z.device)

def hessian_info(z,theta,lam):
    p=torch.sigmoid(z@theta)
    return z.T@((p*(1-p))[:,None]*z)+lam*torch.eye(z.shape[1],dtype=z.dtype,device=z.device)

def confidence_beta(n, d, lam, users, delta=.05, kappa=KAPPA):
    n=torch.as_tensor(n,dtype=DTYPE)
    return (math.sqrt(lam*kappa)+2*torch.sqrt(d*torch.log1p(4*kappa*n/(lam*d))+2*math.log(2*users/delta)))/kappa

def confidence_radii(grams, counts, lam, users, delta=.05, kappa=KAPPA):
    eig=torch.linalg.eigvalsh(grams).clamp_min(0)
    beta=confidence_beta(counts,grams.shape[-1],lam,users,delta,kappa).to(grams.device)
    return beta/torch.sqrt(eig[:,0]+lam/kappa)

def appendix_gamma(theta, ci, target, policy, alpha=1.0):
    """Appendix A exactly, including zero threshold when M(u) is empty."""
    dist=torch.linalg.vector_norm(theta-theta[target],dim=1)
    margin=alpha*(ci+ci[target])
    separated=(dist-margin)>0
    separated[target]=False
    if not bool(separated.any()): return 0.0
    values=dist-margin if policy=='under' else dist+margin
    return float(values[separated].min())

def neighbors(theta, ci, gamma, alpha=1.0):
    d=torch.cdist(theta,theta)
    g=torch.as_tensor(gamma,dtype=theta.dtype,device=theta.device)
    if g.ndim: g=g[:,None]
    membership=d+alpha*(ci[:,None]+ci[None,:])<g
    membership.fill_diagonal_(True)
    return membership

def sherman_morrison(inv,z):
    v=inv@z
    return inv-torch.outer(v,v)/(1+z@v)

def active_index(z, inv, available=None, candidate_count=None, generator=None):
    ids=torch.arange(len(z),device=z.device) if available is None else available
    if candidate_count is not None and candidate_count<len(ids):
        ids=ids[torch.randperm(len(ids),device=z.device,generator=generator)[:candidate_count]]
    scores=torch.sum((z[ids]@inv)*z[ids],dim=1)
    j=torch.argmax(scores)
    return int(ids[j]),float(scores[j]),len(ids)

def paper_average(history, final_lam_min):
    """Equation (15): terminal estimate and TERMINAL minimum eigenvalue."""
    h=torch.stack(history)
    n,d=h.shape
    weight=d*final_lam_min
    return (weight*h[-1]+h.sum(0))/(weight+n)

def bottleneck_dimension(eigenvalues,budget):
    """Smallest k with lambda[k+1]-lambda[1] >= ceil(N/k), lambda[d+1]=inf."""
    values=eigenvalues.detach().cpu().numpy() if torch.is_tensor(eigenvalues) else np.asarray(eigenvalues)
    for k in range(1,len(values)):
        if values[k]-values[0]>=math.ceil(budget/k): return k
    return len(values)

def coverage(gram, count, lam, directions=None, budgets=(32,128,500)):
    eig=torch.linalg.eigvalsh(gram)
    # Floating-point negatives at the PSD numerical floor are recorded separately.
    clean=eig.clamp_min(0)
    ridge=lam/KAPPA
    threshold=max(float(clean[-1])*1e-10,1e-12)
    p=clean/clean.sum().clamp_min(1e-30)
    result={'n':int(count),'ridge':ridge,'raw_eigenvalues':eig.detach().cpu().tolist(),
        'regularized_eigenvalues':(eig+ridge).detach().cpu().tolist(),
        'normalized_eigenvalues':(eig/max(int(count),1)).detach().cpu().tolist(),
        'raw_lambda_min':float(eig[0]),'regularized_lambda_min':float(eig[0])+ridge,
        'numerical_rank':int((clean>threshold).sum()),
        'effective_rank':float(torch.exp(-(p*torch.log(p.clamp_min(1e-30))).sum())),
        'd_star':{str(n):bottleneck_dimension(eig+ridge,n) for n in budgets}}
    if directions is not None:
        inv=torch.linalg.inv(gram+ridge*torch.eye(len(eig),dtype=gram.dtype,device=gram.device))
        result['directional_norms']=torch.sqrt(torch.einsum('nd,df,nf->n',directions,inv,directions).clamp_min(0)).cpu().tolist()
    return result

def binary_metrics(z,y,theta):
    logits=z@theta
    prob=torch.sigmoid(logits)
    return {'n':len(y),'accuracy':float(((logits>=0)==y.bool()).double().mean()),
        'nll':float((torch.nn.functional.softplus(logits)-y*logits).mean()),
        'brier':float((prob-y).square().mean())}

def enumerate_policies(phi):
    """Exact deterministic policy class for <=16 contexts with two actions."""
    c=phi.shape[0]
    assert phi.shape[1]==2 and c<=16
    bits=((torch.arange(2**c,device=phi.device)[:,None]>>torch.arange(c,device=phi.device))&1).long()
    means=phi[torch.arange(c,device=phi.device)[None,:],bits].mean(1)
    return bits,means

def pessimistic_policy(means,theta,gram,lam,n,users,w=None,beta_scale=1.0):
    """Optimize the norm of EXPECTED features, not expectation of pointwise norms."""
    if w is None: w=torch.zeros_like(theta)
    x=means-w
    m=gram+(lam/KAPPA)*torch.eye(len(theta),dtype=theta.dtype,device=theta.device)
    chol=torch.linalg.cholesky(m)
    projected=torch.linalg.solve_triangular(chol,x.T,upper=False)
    norm=torch.linalg.vector_norm(projected,dim=0)
    beta=float(confidence_beta(n,len(theta),lam,users))*beta_scale
    values=x@theta-beta*norm
    idx=int(values.argmax())
    return idx,{'beta':beta,'directional_norm':float(norm[idx]),'objective':float(values[idx])}

def flatten_users(zs,ys):
    owner=torch.cat([torch.full((len(z),),u,device=z.device,dtype=torch.long) for u,z in enumerate(zs)])
    return torch.cat(zs),torch.cat(ys),owner

class FitCache:
    def __init__(self,zs,ys,lam):
        self.zs,self.ys,self.lam=zs,ys,lam
        self.z,self.y,self.owner=flatten_users(zs,ys)
        self.grams=torch.stack([z.T@z for z in zs])
        self.counts=torch.tensor([len(z) for z in zs],device=self.z.device,dtype=DTYPE)
        self.models={}
        self.fit_log=[]
        self.diagnostic_cache={}
        self.inverse_cache={}

    def fit(self,sets,batch_size=24):
        keys=[tuple(sorted(set(s))) for s in sets]
        missing=list(dict.fromkeys(k for k in keys if k not in self.models))
        for offset in range(0,len(missing),batch_size):
            batch=missing[offset:offset+batch_size]
            mask=torch.zeros((len(batch),len(self.zs)),device=self.z.device,dtype=DTYPE)
            for i,key in enumerate(batch): mask[i,list(key)]=1
            weights=mask[:,self.owner].T
            estimates,log=logistic_fit(self.z,self.y,self.lam,weights)
            self.fit_log.append(log)
            for key,t in zip(batch,estimates): self.models[key]=t
        return torch.stack([self.models[k] for k in keys])

    def stats(self,members):
        ids=list(members)
        return self.grams[ids].sum(0),int(self.counts[ids].sum())

    def diagnostics(self,members,directions=None):
        key=tuple(sorted(members))
        if key not in self.diagnostic_cache:
            gram,count=self.stats(key)
            self.diagnostic_cache[key]=coverage(gram,count,self.lam)
        result=dict(self.diagnostic_cache[key])
        if directions is not None:
            if key not in self.inverse_cache:
                gram,_=self.stats(key)
                self.inverse_cache[key]=torch.linalg.inv(gram+(self.lam/KAPPA)*torch.eye(gram.shape[0],device=gram.device,dtype=gram.dtype))
            result['directional_norms']=torch.sqrt(torch.einsum('nd,df,nf->n',directions,self.inverse_cache[key],directions).clamp_min(0)).cpu().tolist()
        return result

def memberships_from_mask(mask):
    return [torch.where(row)[0].cpu().tolist() for row in mask]

def method_memberships(method, own, grams, counts, lam, parameter, seed=0,ci_precomputed=None,delta=.05):
    """All methods receive the same fitted individual logistic estimates."""
    u,d=own.shape
    if method=='individual': return [[i] for i in range(u)],{}
    if method=='pooled': return [list(range(u)) for _ in range(u)],{}
    if method=='knn':
        unit=own/own.norm(dim=1,keepdim=True).clamp_min(1e-12)
        rank=(unit@unit.T).argsort(dim=1,descending=True)
        return [sorted(set([i]+rank[i,:min(int(parameter)+1,u)].cpu().tolist())) for i in range(u)],{}
    if method in ('kmeans','dbscan'):
        from sklearn.cluster import KMeans,DBSCAN
        a=own.cpu().numpy()
        if method=='kmeans':
            labels=KMeans(n_clusters=min(int(parameter),u),random_state=seed,n_init=10).fit_predict(a)
            extra={'clusters':min(int(parameter),u)}
        else:
            distances=torch.pdist(own).cpu().numpy()
            eps=max(float(np.quantile(distances,float(parameter))),1e-8)
            labels=DBSCAN(eps=eps,min_samples=2).fit_predict(a)
            extra={'eps':eps,'min_samples':2}
        return [[i] if labels[i]<0 else np.flatnonzero(labels==labels[i]).tolist() for i in range(u)],extra
    if method in ('off_c2lub_adapted','off_c2lub_cutoff_diagnostic'):
        # Sample-count confidence rule of saved OffNCLUB, retaining its null graph
        # and one-hop pooling, replacing numerical-reward least squares by logistic MLE.
        c1=1.0/d
        ci=(torch.sqrt(d*torch.log1p(counts/(lam*d))+2*math.log(2*u/delta))+math.sqrt(lam))/torch.sqrt(lam+c1*counts)
        extra={'C1':c1,'adaptation':'practical saved OffNCLUB rule with logistic fit and one ridge; conservative theoretical N_min cutoff omitted; original guarantees not claimed',
               'reference':'https://arxiv.org/abs/2505.19043',
               'theoretical_N_min':16/(c1*c1)*math.log(8*u*d/(c1*c1*delta))}
        if method=='off_c2lub_cutoff_diagnostic':
            ci=(torch.sqrt(d*torch.log1p(counts/(lam*d))+2*math.log(2*u/delta))+math.sqrt(lam))/torch.sqrt(c1*counts/2)
            extra['adaptation']='published sample-count CI and N_min gate with nominal isotropic C1=1/d; logistic fit and one pooled ridge; diagnostic, not an original-theorem guarantee'
    else:
        ci=confidence_radii(grams,counts,lam,u,delta=delta) if ci_precomputed is None else ci_precomputed
        extra={}
    if method in ('appendix_under','appendix_over'):
        policy='under' if method.endswith('under') else 'over'
        gamma=[appendix_gamma(own,ci,i,policy) for i in range(u)]
    elif method in ('off_c2pl','off_c2lub_adapted','off_c2lub_cutoff_diagnostic'):
        upper=torch.cdist(own,own)+ci[:,None]+ci[None,:]
        upper_values=upper[torch.triu(torch.ones((u,u),dtype=torch.bool,device=own.device),diagonal=1)]
        gamma=float(torch.quantile(upper_values,float(parameter)))
    else: raise ValueError(method)
    extra.update({'gamma':gamma,'confidence_radii':ci.cpu().tolist(),'alpha':1.0,'kappa':KAPPA})
    mask=neighbors(own,ci,gamma)
    if method=='off_c2lub_cutoff_diagnostic':
        sufficient=counts>=extra['theoretical_N_min']
        mask=mask&sufficient[:,None]&sufficient[None,:]
        mask.fill_diagonal_(True)
        extra['diagnostic_only']=True
    return memberships_from_mask(mask),extra
