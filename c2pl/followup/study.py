"""Follow-up mechanisms, shared validation, and exact count-compressed experiments.

The inherited core numerical algorithms are unchanged. Dataset changes, empirical
confidence variants, validation protocols and active-output ablations are explicit.
"""
import hashlib
import math
import time
from itertools import product
import numpy as np
import torch
from core import (DTYPE, KAPPA, FitCache, logistic_fit, confidence_radii,
                  method_memberships, memberships_from_mask, neighbors,
                  appendix_gamma, binary_metrics, coverage, enumerate_policies,
                  pessimistic_policy, paper_average, hessian_info, sync)

QUANTILES = [.02, .1, .3, .6, .9]
LAMBDAS = [.01, .1, 1., 10.]
METHODS = {'individual':[None], 'pooled':[None], 'knn':[2,4,8,12,16],
           'kmeans':[2,3,4,6,8], 'dbscan':QUANTILES,
           'off_c2pl':QUANTILES, 'off_c2lub_adapted':QUANTILES,
           'appendix_under':[None], 'appendix_over':[None],
           'appendix_under_calibrated':[.01,.03,.1,.3,1.],
           'appendix_over_calibrated':[.01,.03,.1,.3,1.]}

def unit(x):
    return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-14)

def tensor(x,device):
    return torch.as_tensor(x,dtype=DTYPE,device=device)

class WeightedCache(FitCache):
    """Exact weighted Bernoulli objective; fractional y denotes positive/count."""
    def __init__(self,users,lam):
        self.zs=[u['train']['z'] for u in users]
        self.ys=[u['train']['y'] for u in users]
        self.ws=[u['train']['weights'] for u in users]
        self.lam=lam
        self.z=torch.cat(self.zs); self.y=torch.cat(self.ys); self.weight=torch.cat(self.ws)
        self.owner=torch.cat([torch.full((len(z),),i,device=z.device,dtype=torch.long) for i,z in enumerate(self.zs)])
        self.grams=torch.stack([z.T@(w[:,None]*z) for z,w in zip(self.zs,self.ws)])
        self.counts=torch.stack([w.sum() for w in self.ws])
        self.models={}; self.fit_log=[]; self.diagnostic_cache={}; self.inverse_cache={}

    def fit(self,sets,batch_size=24):
        keys=[tuple(sorted(set(s))) for s in sets]
        missing=list(dict.fromkeys(k for k in keys if k not in self.models))
        for offset in range(0,len(missing),batch_size):
            batch=missing[offset:offset+batch_size]
            mask=torch.zeros((len(batch),len(self.zs)),device=self.z.device,dtype=DTYPE)
            for i,key in enumerate(batch): mask[i,list(key)]=1
            weights=mask[:,self.owner].T*self.weight[:,None]
            fit,log=logistic_fit(self.z,self.y,self.lam,weights)
            self.fit_log.append(log)
            for key,theta in zip(batch,fit): self.models[key]=theta
        return torch.stack([self.models[k] for k in keys])

def margin(z,theta,nonlinear,strength):
    value=z@theta
    if strength: value=value+2*strength*torch.sin(1.5*math.sqrt(z.shape[-1])*(z@nonlinear))
    return value

def probabilities(margins,link):
    return torch.sigmoid(margins) if link=='logistic' else .5*(1+torch.erf(margins/math.sqrt(2)))

def evaluation_features(n,d,k,g,device):
    z=unit(torch.randn(n,d,generator=g,device=device,dtype=DTYPE))
    focus=torch.zeros_like(z)
    focus[:,:k]=torch.randn(n,k,generator=g,device=device,dtype=DTYPE)
    return unit(.5*z+.5*unit(focus))

def make_data(cfg,seed,device):
    if cfg['family']=='active_factorial':
        from legacy_experiments import make_synthetic
        assert device=='cuda','The confirmation-compatible active generator uses CUDA.'
        original={**cfg,'epsilon':cfg['target_epsilon'],'coverage':'shared'}
        data=make_synthetic(original,seed)
        data.update(config=cfg,targets=[0],compressed=False,
                    assigned_variance_ratios=[cfg['target_epsilon']]*len(data['users']))
        pair=torch.pdist(data['theta']); data['center_gap']=float(pair[pair>1e-10].min())
        for user in data['users']:
            user['train']['weights']=torch.ones_like(user['train']['y'])
            user['policy_margins']=user['policy_reward_difference']
            user['axis_margin']=float(user['theta'][0])
            for split in ['val','test']:
                user[split]['margin']=user[split]['z']@user['theta']
                user[split]['prob']=torch.sigmoid(user[split]['margin'])
        return data
    d=int(cfg['d']); users=int(cfg.get('users',40)); clusters=int(cfg.get('clusters',4))
    weak=int(cfg.get('weak',max(1,d//8))); n=int(cfg['n'])
    g=torch.Generator(device=device).manual_seed(93000001+int(seed))
    nr=np.random.default_rng(71000003+int(seed))
    if cfg.get('centers','anchored')=='antipodal':
        assert clusters==2
        v=unit(torch.randn(d,generator=g,device=device,dtype=DTYPE))
        centers=torch.stack([v,-v])*.95
    else:
        assert d-weak>=clusters
        anchor=torch.linalg.qr(torch.randn(d-weak,clusters,generator=g,device=device,dtype=DTYPE))[0].T
        focused=unit(torch.randn(clusters,weak,generator=g,device=device,dtype=DTYPE))
        centers=torch.cat([.6*focused,.8*anchor],dim=1)*.95
    cluster_gap=float(torch.pdist(centers).min())
    labels=torch.arange(users,device=device)%clusters
    theta=centers[labels].clone()
    jitter=float(cfg.get('jitter_ratio',0.))*cluster_gap
    jitter_direction=unit(torch.randn(users,d,generator=g,device=device,dtype=DTYPE))
    if jitter:
        theta=theta+jitter*jitter_direction
        theta=theta/torch.maximum(theta.norm(dim=1,keepdim=True)/.95,torch.ones_like(theta[:,:1]))
    nonlinear=unit(torch.randn(clusters,d,generator=g,device=device,dtype=DTYPE))
    targets=list(range(clusters))
    target_eps=float(cfg.get('target_epsilon',1.))
    poor_eps=float(cfg.get('poor_epsilon',.001))
    eps=[1.]*users
    if cfg.get('family')=='activation':
        eps=[target_eps]*users
    elif cfg.get('family')=='active_factorial':
        eps=[target_eps]*users
    else:
        # One target block and one validation-donor block share the target spectrum.
        eps[:2*clusters]=[target_eps]*(2*clusters)
        blocks=list(range(2,users//clusters))
        # The order is fixed before choosing how many blocks are poor: paired sweeps.
        blocks=nr.permutation(blocks).tolist()
        bad_count=round(float(cfg.get('poor_fraction',.5))*len(blocks))
        for block in blocks[:bad_count]: eps[block*clusters:(block+1)*clusters]=[poor_eps]*clusters
    data={'users':[],'theta':theta,'cluster_ids':labels.tolist(),'targets':targets,
          'config':cfg,'center_gap':cluster_gap,'assigned_variance_ratios':eps,
          'compressed':bool(cfg.get('compressed',False)),'synthetic':True}
    for i in range(users):
        w=torch.ones(d,device=device,dtype=DTYPE); w[:weak]=eps[i]; w=w/w.sum()
        if cfg.get('complementary',False) and i>=clusters:
            shift=((i//clusters)*weak)%d; w=torch.roll(w,shift)
        strength=float(cfg.get('nonlinear',0.)); link=cfg.get('link','logistic')
        if data['compressed']:
            assert d<=10,'Exact support compression is restricted to small dimensions.'
            support=tensor(np.array(list(product([-1.,1.],repeat=d))),device)*w.sqrt()
            count=nr.multinomial(n,np.full(len(support),1./len(support)))
            p=probabilities(margin(support,theta[i],nonlinear[i%clusters],strength),link).cpu().numpy()
            positive=nr.binomial(count,p)
            keep=count>0
            z=support[tensor(keep,device).bool()]
            y=tensor(positive[keep]/count[keep],device); weights=tensor(count[keep],device)
        else:
            z=(torch.randint(0,2,(n,d),generator=g,device=device)*2-1).to(DTYPE)*w.sqrt()
            p=probabilities(margin(z,theta[i],nonlinear[i%clusters],strength),link)
            y=(torch.rand(n,generator=g,device=device,dtype=DTYPE)<p).to(DTYPE)
            weights=torch.ones(n,device=device,dtype=DTYPE)
        user={'id':i,'theta':theta[i],'train':{'z':z,'y':y,'weights':weights},
              'population_eigenvalues':w.sort().values.cpu().tolist()}
        for split,size in [('val',int(cfg.get('val_n',128))),('test',int(cfg.get('test_n',1024)))]:
            zz=evaluation_features(size,d,weak,g,device)
            mm=margin(zz,theta[i],nonlinear[i%clusters],strength)
            pp=probabilities(mm,link)
            yy=(torch.rand(size,generator=g,device=device,dtype=DTYPE)<pp).to(DTYPE)
            user[split]={'z':zz,'y':yy,'prob':pp,'margin':mm}
        pz=evaluation_features(8,d,weak,g,device)
        user['policy_phi']=torch.stack([pz/2,-pz/2],dim=1)
        user['policy_margins']=margin(pz,theta[i],nonlinear[i%clusters],strength)
        axis=torch.zeros(1,d,device=device,dtype=DTYPE); axis[0,0]=1.
        user['axis_margin']=float(margin(axis,theta[i],nonlinear[i%clusters],strength)[0])
        if cfg.get('family')=='active_factorial' and i in targets[:int(cfg.get('active_targets',1))]:
            pool=unit(torch.randn(int(cfg.get('pool_n',2048)),d,generator=g,device=device,dtype=DTYPE))
            if cfg.get('pool_axes',True): pool=torch.cat([pool,torch.eye(d,device=device,dtype=DTYPE).repeat(4,1)])
            pp=probabilities(margin(pool,theta[i],nonlinear[i%clusters],strength),link)
            yy=(torch.rand(len(pool),generator=g,device=device,dtype=DTYPE)<pp).to(DTYPE)
            user['pool']={'z':pool,'y':yy}
        data['users'].append(user)
    return data

def validation_weights(data,grams):
    u=len(data['users']); targets=data['targets']; device=grams.device
    macro=torch.ones(u,device=device,dtype=DTYPE); macro[targets]=0; macro/=macro.sum()
    counts=tensor([float(x['train']['weights'].sum()) for x in data['users']],device)
    quality=torch.linalg.eigvalsh(grams)[:,0].clamp_min(1e-15)/counts
    center=torch.log(quality[targets]).median()
    distance=(torch.log(quality)-center)/math.log(3.)
    # Stabilize normalization; only relative donor weights matter.
    logits=-.5*distance.square(); logits[targets]=-torch.inf
    focused=torch.softmax(logits,dim=0)
    assert torch.isfinite(focused).all() and float(focused[targets].sum())==0.
    return {'macro':macro,'coverage_matched':focused},quality

def validation_nll(data,estimates):
    values=[]
    for u,t in zip(data['users'],estimates):
        z=u['val']['z']; y=u['val']['y']; logits=z@t
        values.append((torch.nn.functional.softplus(logits)-y*logits).mean())
    return torch.stack(values)

def predict_metrics(user,theta):
    split=user['test']; z=split['z']; y=split['y']; truep=split['prob']
    logits=z@theta; prob=torch.sigmoid(logits)
    nll=(torch.nn.functional.softplus(logits)-y*logits).mean()
    expected=(torch.nn.functional.softplus(logits)-truep*logits).mean()
    entropy=-(truep*torch.log(truep.clamp_min(1e-14))+(1-truep)*torch.log((1-truep).clamp_min(1e-14))).mean()
    expected_accuracy=torch.where(logits>=0,truep,1-truep).mean()
    return {'nll':float(nll),'expected_nll':float(expected),'excess_nll':float(expected-entropy),
            'accuracy':float(((logits>=0)==y.bool()).double().mean()),
            'expected_accuracy':float(expected_accuracy),'brier':float((prob-y).square().mean())}

def average_rows(rows,ids=None):
    selected=rows if ids is None else [rows[i] for i in ids]
    keys=[k for k,v in selected[0].items() if isinstance(v,(int,float)) and not isinstance(v,bool)]
    return {k:float(np.mean([x[k] for x in selected])) for k in keys}

def membership(method,own,cache,parameter,seed,ci,data,delta):
    if method=='oracle_clusters':
        labels=data['cluster_ids']
        return [[j for j in range(len(labels)) if labels[j]==labels[i]] for i in range(len(labels))],{'oracle':True}
    if method.endswith('_calibrated'):
        policy='under' if 'under' in method else 'over'; scale=float(parameter)
        gamma=[appendix_gamma(own,ci,i,policy,alpha=scale) for i in range(len(own))]
        sets=memberships_from_mask(neighbors(own,ci,gamma,alpha=scale))
        return sets,{'alpha':scale,'gamma':gamma,'empirical_variant':True,
                     'guarantee':'Outside alpha>=1 assumptions when scale<1; empirical coverage measured'}
    return method_memberships(method,own,cache.grams,cache.counts,cache.lam,parameter,seed,ci_precomputed=ci,delta=delta)

def offline(data,seed):
    cfg=data['config']; users=data['users']; u=len(users); d=len(data['theta'][0]); targets=data['targets']
    specs={**METHODS,'oracle_clusters':[None]}
    if cfg.get('threshold_quantiles'):
        for name in ['off_c2pl','off_c2lub_adapted','dbscan']: specs[name]=cfg['threshold_quantiles']
    if cfg.get('method_subset'): specs={name:specs[name] for name in cfg['method_subset']}
    candidates={m:[] for m in specs}; caches={}; first_weights=None; quality=None
    for lam in cfg.get('lambdas',LAMBDAS):
        cache=WeightedCache(users,lam); caches[lam]=cache
        own=cache.fit([[i] for i in range(u)])
        delta=min(.05,.5*d*lam/(4*KAPPA*float(cache.counts.min())+d*lam)) if cfg.get('delta_mode')=='theorem' else .05
        ci=confidence_radii(cache.grams,cache.counts,lam,u,delta=delta)
        if first_weights is None: first_weights,quality=validation_weights(data,cache.grams)
        # Fit each candidate set only once, even if several methods/protocols reuse it.
        pending=[]; all_sets=[]
        for method,params in specs.items():
            for param in params:
                sets,extra=membership(method,own,cache,param,seed,ci,data,delta)
                extra['delta']=delta
                pending.append((method,param,sets,extra,len(all_sets)))
                all_sets.extend(sets)
        all_estimates=cache.fit(all_sets)
        for method,param,sets,extra,offset in pending:
            estimates=all_estimates[offset:offset+u]
            val=validation_nll(data,estimates)
            candidate={'lam':float(lam),'parameter':param,'members':sets,'details':extra,
                       'validation':{p:float(val@w) for p,w in first_weights.items()},'theta':estimates}
            candidates[method].append(candidate)
    chosen={}; results=[]; spectra={}
    protocols=cfg.get('protocols',['macro','coverage_matched'])
    for protocol in protocols:
        for method,options in candidates.items():
            best=min(options,key=lambda c:(c['validation'][protocol],c['lam'],str(c['parameter'])))
            chosen[(protocol,method)]=best
            cache=caches[best['lam']]
            own=cache.fit([[i] for i in range(u)])
            delta=best['details']['delta']
            ci=confidence_radii(cache.grams,cache.counts,best['lam'],u,delta=delta)
            alpha=float(best['details'].get('alpha',1.))
            estimator_error=(own-data['theta']).norm(dim=1)
            rows=[]
            for i,(user,sets,theta) in enumerate(zip(users,best['members'],best['theta'])):
                gram,count=cache.stats(sets); before,_=cache.stats([i])
                metrics=predict_metrics(user,theta)
                bits,means=enumerate_policies(user['policy_phi'])
                pid,details=pessimistic_policy(means,theta,gram,best['lam'],count,u)
                margins=user['policy_margins']
                metrics['policy_gap']=float(torch.where(bits[pid].bool(),margins.clamp_min(0),(-margins).clamp_min(0)).mean())
                greedy=(user['policy_phi']@theta).argmax(1)
                metrics['greedy_gap']=float(torch.where(greedy.bool(),margins.clamp_min(0),(-margins).clamp_min(0)).mean())
                # Symmetric one-context policy class: both pessimistic penalties are equal.
                am=user['axis_margin']; metrics['axis_policy_gap']=max(-am,0.) if float(theta[0])>=0 else max(am,0.)
                metrics['parameter_error']=float((theta-user['theta']).norm())
                metrics['neighbors']=len(sets)-1
                metrics['no_neighbors']=float(len(sets)==1)
                metrics['contamination']=sum(float(cache.counts[j]) for j in sets if data['cluster_ids'][j]!=data['cluster_ids'][i])/count
                metrics['within_cluster_spread']=float(torch.stack([(data['theta'][j]-data['theta'][i]).norm() for j in sets]).mean())
                metrics['directional_norm']=details['directional_norm']
                metrics['ci_covers_truth']=float(estimator_error[i]<=alpha*ci[i])
                for stage,ids,h in [('before',[i],before),('after',sets,gram)]:
                    key=f'{best["lam"]}:'+','.join(map(str,sorted(ids)))
                    if key not in spectra:
                        spec=cache.diagnostics(ids)
                        # Persist one copy per distinct matrix/regularizer, rather than per method.
                        spectra[key]=spec
                    spec=spectra[key]
                    metrics['raw_min_'+stage]=spec['raw_lambda_min']
                    metrics['normalized_min_'+stage]=spec['raw_lambda_min']/max(spec['n'],1)
                    metrics['d_star_'+stage]=spec['d_star']['500']
                rows.append(metrics)
            record={'protocol':protocol,'method':method,'selected':{k:best[k] for k in ['lam','parameter','validation','details']},
                    'macro':average_rows(rows),'targets':average_rows(rows,targets),'per_user':rows,
                    'members':best['members'],'search':[{k:c[k] for k in ['lam','parameter','validation']} for c in options],
                    'confidence_min':float(ci.min()),'confidence_max':float(ci.max()),
                    'confidence_empirical_coverage':float((estimator_error<=alpha*ci).double().mean()),
                    'theorem_alpha_condition':alpha>=1.,
                    'theorem_delta_condition':delta<=d*best['lam']/(4*KAPPA*float(cache.counts.min())+d*best['lam'])}
            results.append(record)
    metadata={'targets':targets,'validation_weights':{p:w.cpu().tolist() for p,w in first_weights.items()},
              'training_quality':quality.cpu().tolist(),'center_gap':data['center_gap'],
              'assigned_variance_ratios':data['assigned_variance_ratios'],
              'training_counts':[int(u['train']['weights'].sum()) for u in users],
              'stored_training_rows':[len(u['train']['z']) for u in users],
              'compressed':data['compressed'],'max_gradient':max(log['max_normalized_gradient'] for c in caches.values() for log in c.fit_log),
              'fits':sum(len(c.models) for c in caches.values()),
              'primary_evaluation':'Targets: expected held-out preference NLL; policy gaps separately reported. True probabilities are never used for validation or selection.'}
    return {'methods':results,'spectra':spectra,'metadata':metadata},chosen,caches

def active_factorial(data,chosen,caches,cfg,seed):
    """Cross acquisition with averaging, sharing the exact same query trajectory."""
    protocol=cfg.get('active_protocol','coverage_matched')
    best=chosen[(protocol,'off_c2pl')]; cache=caches[best['lam']]; lam=best['lam']
    rounds=int(cfg.get('rounds',500)); checkpoints={0,1,4,8,16,32,64,128,256,500,rounds}
    methods=[]; device=cache.z.device
    for target in data['targets'][:int(cfg.get('active_targets',1))]:
        user=data['users'][target]; pool=user['pool']['z']; labels=user['pool']['y']; d=pool.shape[1]
        ids=best['members'][target]
        z0=torch.cat([data['users'][j]['train']['z'] for j in ids])
        y0=torch.cat([data['users'][j]['train']['y'] for j in ids])
        w0=torch.cat([data['users'][j]['train']['weights'] for j in ids])
        assert bool((w0==1).all()),'Active factorial currently uses uncompressed observations.'
        for acquisition in ['gram','hessian','random']:
            g=torch.Generator(device=device).manual_seed(seed*1000+target+31000007)
            theta=best['theta'][target].clone(); gram=z0.T@z0
            inv=torch.linalg.inv(gram+(lam/KAPPA)*torch.eye(d,device=device,dtype=DTYPE))
            score=(pool@inv*pool).sum(1); alive=torch.ones(len(pool),device=device,dtype=torch.bool)
            selected=[]; pre=[]; post=[]; curves={name:[] for name in ['paper_weighted','post_mean','pre_mean','last']}
            current_z=z0; current_y=y0; selection_s=0.; refit_s=0.
            for t in range(rounds+1):
                if t in checkpoints:
                    cov=coverage(gram,len(z0)+t,lam)
                    outputs={'paper_weighted':paper_average(post,cov['regularized_lambda_min']) if t else theta,
                             'post_mean':torch.stack(post).mean(0) if t else theta,
                             'pre_mean':torch.stack(pre).mean(0) if t else theta,'last':theta}
                    for name,estimate in outputs.items():
                        metrics=predict_metrics(user,estimate); mm=user['policy_margins']
                        decision=(user['policy_phi']@estimate).argmax(1)
                        metrics['policy_gap']=float(torch.where(decision.bool(),mm.clamp_min(0),(-mm).clamp_min(0)).mean())
                        curves[name].append({'round':t,**metrics,'raw_lambda_min':cov['raw_lambda_min'],
                                             'd_star':cov['d_star']['500']})
                if t==rounds: break
                pre.append(theta.clone()); sync(); start=time.perf_counter()
                available=torch.where(alive)[0]
                if acquisition=='random': index=int(available[torch.randint(len(available),(1,),generator=g,device=device)])
                else:
                    if acquisition=='hessian':
                        h_inv=torch.linalg.inv(hessian_info(current_z,theta,lam))
                        score=(pool@h_inv*pool).sum(1)
                    index=int(score.masked_fill(~alive,-torch.inf).argmax())
                z=pool[index]; v=inv@z; denominator=1+z@v
                inv-=torch.outer(v,v)/denominator
                if acquisition=='gram': score-=(pool@v).square()/denominator
                gram+=torch.outer(z,z); alive[index]=False; selected.append(index)
                sync(); selection_s+=time.perf_counter()-start
                current_z=torch.cat([z0,pool[selected]]); current_y=torch.cat([y0,labels[selected]])
                fitted,log=logistic_fit(current_z,current_y,lam,initial=theta,max_iter=100)
                theta=fitted[0]; post.append(theta.clone()); refit_s+=log['seconds']
                if t%32==31:
                    inv=torch.linalg.inv(gram+(lam/KAPPA)*torch.eye(d,device=device,dtype=DTYPE))
                    if acquisition=='gram': score=(pool@inv*pool).sum(1)
            assert len(selected)==len(set(selected))==rounds
            methods.append({'target':target,'acquisition':acquisition,'curves':curves,
                            'queries':selected,'selection_seconds':selection_s,'refit_seconds':refit_s,
                            'initial_count':len(z0),'lambda':lam,'pool_size':len(pool)})
    return methods

def run_experiment(cfg,seed,device):
    start=time.perf_counter(); data=make_data(cfg,seed,device)
    result,chosen,caches=offline(data,seed)
    if cfg['family']=='active_factorial': result['active']=active_factorial(data,chosen,caches,cfg,seed)
    sync(); result['seconds']=time.perf_counter()-start
    return result
