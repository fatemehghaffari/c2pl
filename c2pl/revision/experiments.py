"""GPU experiments; all choices and raw metrics are serialized per seed."""
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import torch
from core import (DTYPE,KAPPA,FitCache,logistic_fit,coverage,confidence_radii,
    method_memberships,binary_metrics,enumerate_policies,pessimistic_policy,
    paper_average,sherman_morrison,bottleneck_dimension,sync,hessian_info,neighbors,memberships_from_mask)

METHODS={
    'individual':[None], 'pooled':[None], 'knn':[2,4,8], 'kmeans':[2,4,8],
    'dbscan':[.1,.3,.6], 'off_c2pl':[.1,.3,.6],
    'appendix_under':[None], 'appendix_over':[None], 'off_c2lub_adapted':[.1,.3,.6],
    'off_c2lub_cutoff_diagnostic':[.3]}
LAMBDAS=[.01,.1,1.,10.]

def rng(seed,device='cuda'):
    return torch.Generator(device=device).manual_seed(int(seed))

def unit(x): return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-14)

def draw_features(n,d,weights,g):
    # Independent Rademacher signs give EXACT constant length and prescribed
    # population spectrum diag(weights), including for severely weak dimensions.
    signs=torch.randint(0,2,(n,d),generator=g,device=weights.device,dtype=torch.int64)*2-1
    return signs.to(DTYPE)*weights.sqrt()

def test_features(n,d,weak,g):
    z=unit(torch.randn(n,d,generator=g,device='cuda',dtype=DTYPE))
    focus=torch.zeros_like(z)
    focus[:,:weak]=torch.randn(n,weak,generator=g,device='cuda',dtype=DTYPE)
    return unit(.5*z+.5*unit(focus))

def reward_difference(z,theta,nonlinear=None,strength=0.):
    value=z@theta
    if strength: value=value+2*strength*torch.sin(1.5*math.sqrt(z.shape[-1])*(z@nonlinear))
    return value

def make_synthetic(cfg,seed):
    g=rng(1000003+seed)
    d,u,j=int(cfg['d']),int(cfg.get('users',40)),int(cfg.get('clusters',8))
    weak=int(cfg.get('weak',4)); epsilon=float(cfg.get('epsilon',.01))
    centers=unit(torch.randn(j,d,generator=g,device='cuda',dtype=DTYPE))
    focused=unit(torch.randn(j,weak,generator=g,device='cuda',dtype=DTYPE))
    centers[:,:weak]=0
    centers=.6*unit(centers)
    centers[:,:weak]=.8*focused
    theta=centers[torch.arange(u,device='cuda')%j].clone()
    jitter=float(cfg.get('jitter',0.))
    if jitter: theta=unit(theta+jitter*unit(torch.randn(u,d,generator=g,device='cuda',dtype=DTYPE)))
    theta=.95*theta
    nonlinear=unit(torch.randn(j,d,generator=g,device='cuda',dtype=DTYPE))
    strength=float(cfg.get('nonlinear',0.))
    result={'users':[],'theta':theta,'cluster_ids':(torch.arange(u,device='cuda')%j).tolist(),
        'population_spectra':[],'config':cfg,'synthetic':True,
        'validation_rule':'global macro NLL over donor users 1..U-1; no target-user-0 validation labels used'}
    for i in range(u):
        w=torch.ones(d,device='cuda',dtype=DTYPE)
        shift=0 if cfg.get('coverage','shared')=='shared' else ((i//j)*weak)%d
        indices=(torch.arange(weak,device='cuda')+shift)%d
        w[indices]=epsilon; w=w/w.sum()
        result['population_spectra'].append(w.sort().values.cpu().tolist())
        n=int(cfg.get('target_n',cfg.get('n',1000))) if i==0 else int(cfg.get('n',1000))
        z=draw_features(n,d,w,g)
        valz=test_features(int(cfg.get('val_n',64)),d,weak,g)
        testz=test_features(int(cfg.get('test_n',512)),d,weak,g)
        poolz=unit(torch.randn(int(cfg.get('pool_n',1024)),d,generator=g,device='cuda',dtype=DTYPE))
        # Add repeated coordinate comparisons to a finite realizable pool. Each row
        # has its own independent feedback; querying a row twice is prohibited.
        if cfg.get('pool_axes',True):
            axes=torch.eye(d,device='cuda',dtype=DTYPE).repeat(4,1)
            poolz=torch.cat([poolz,axes])
        pz=test_features(8,d,weak,g)
        user={'id':str(i),'theta':theta[i],'nonlinear_vector':nonlinear[i%j],
              'policy_phi':torch.stack([pz/2,-pz/2],dim=1),'weak_indices':indices.tolist()}
        for key,zz in [('train',z),('val',valz),('test',testz),('pool',poolz)]:
            margin=reward_difference(zz,theta[i],nonlinear[i%j],strength)
            prob=torch.sigmoid(margin)
            if cfg.get('link','logistic')=='probit': prob=.5*(1+torch.erf(margin/math.sqrt(2)))
            y=(torch.rand(len(zz),generator=g,device='cuda',dtype=DTYPE)<prob).to(DTYPE)
            user[key]={'z':zz,'y':y}
        user['policy_reward_difference']=reward_difference(pz,theta[i],nonlinear[i%j],strength)
        result['users'].append(user)
    return result

def make_reddit(cfg,seed,root):
    filename=cfg.get('feature_file','reddit_legacy_normalized.pt')
    obj=torch.load(root/'data'/filename,map_location='cpu',weights_only=False)
    minimum=int(cfg.get('min_train',100))
    users=[u for u in obj['users'] if len(u['train']['y'])>=minimum and len(u['val']['y'])>=20 and len(u['test']['y'])>=20]
    limit=cfg.get('users')
    if limit: users=users[:int(limit)]
    assert len(users)>=4
    train_phi=[]; selected=[]
    g=rng(seed+7000001,device='cpu')
    for user in users:
        order=torch.randperm(len(user['train']['y']),generator=g)
        n=min(int(cfg.get('n',1000)),len(order))
        ids=order[:n]
        remaining=order[n:n+int(cfg.get('pool_n',2048))]
        phi=user['train']['phi'][ids].to(device='cuda',dtype=DTYPE)
        train_phi.append(phi)
        selected.append((user,ids,remaining))
    d=int(cfg['d'])
    allphi=torch.cat(train_phi).reshape(-1,768)
    mean=allphi.mean(0)
    if d<768:
        cov=allphi.T@allphi-len(allphi)*torch.outer(mean,mean)
        _,basis=torch.linalg.eigh(cov)
        basis=basis[:,-d:]
    else: basis=torch.eye(768,device='cuda',dtype=DTYPE)
    basis_hash=hashlib.sha256(basis.cpu().numpy().tobytes()).hexdigest()
    result={'users':[],'synthetic':False,'config':cfg,
        'preprocessing':{'feature_file':filename,'basis_sha256':basis_hash,
            'pca_fit':'selected offline TRAIN action embeddings only; apply rotation without translation (translation cancels in comparisons)',
            'offline_action_count':len(allphi),'prompt_split':obj['protocol']['protocol']}}
    for phi,(original,ids,remaining) in zip(train_phi,selected):
        user={'id':original['worker']}
        for split in ['train','val','test','pool']:
            source='train' if split=='pool' else split
            idx=ids if split=='train' else (remaining if split=='pool' else torch.arange(len(original[source]['y'])))
            a=original[source]['phi'][idx].to(device='cuda',dtype=DTYPE)@basis
            y=original[source]['y'][idx].to(device='cuda',dtype=DTYPE)
            user[split]={'z':a[:,0]-a[:,1],'y':y}
        result['users'].append(user)
    return result

def macro_metrics(data,estimates,split,exclude_target=False):
    rows=[binary_metrics(u[split]['z'],u[split]['y'],t) for u,t in zip(data['users'],estimates)]
    selected=rows[1:] if exclude_target else rows
    return {k:float(np.mean([r[k] for r in selected])) for k in ['nll','accuracy','brier']},rows

def offline_experiment(data,seed,lambdas=LAMBDAS):
    users=data['users']; u=len(users); d=users[0]['train']['z'].shape[1]
    zs=[x['train']['z'] for x in users]; ys=[x['train']['y'] for x in users]
    candidates={name:[] for name in METHODS}; caches={}
    if data['synthetic']:
        candidates.update({'oracle_clusters':[],'oracle_gap_threshold':[]})
    start=time.perf_counter()
    for lam in lambdas:
        cache=FitCache(zs,ys,lam); caches[lam]=cache
        own=cache.fit([[i] for i in range(u)])
        ci=confidence_radii(cache.grams,cache.counts,lam,u)
        specs=[]; all_sets=[]
        for method,parameters in METHODS.items():
            for parameter in parameters:
                members,extra=method_memberships(method,own,cache.grams,cache.counts,lam,parameter,seed,ci_precomputed=ci)
                specs.append((method,parameter,members,extra,len(all_sets)))
                all_sets.extend(members)
        if data['synthetic']:
            labels=data['cluster_ids']
            oracle_sets=[[v for v in range(u) if labels[v]==labels[i]] for i in range(u)]
            true_distances=torch.pdist(data['theta'])
            gap=float(true_distances[true_distances>1e-10].min())
            gap_sets=memberships_from_mask(neighbors(own,ci,gap))
            for name,members,extra in [('oracle_clusters',oracle_sets,{'diagnostic_only':True,'access':'true generating cluster labels'}),
                ('oracle_gap_threshold',gap_sets,{'diagnostic_only':True,'access':'true minimum nonzero parameter gap','gamma':gap})]:
                specs.append((name,None,members,extra,len(all_sets))); all_sets.extend(members)
        estimates=cache.fit(all_sets)
        for method,parameter,members,extra,offset in specs:
            fitted=estimates[offset:offset+u]
            score,rows=macro_metrics(data,fitted,'val',exclude_target=data['synthetic'])
            candidates[method].append({'lam':lam,'parameter':parameter,'members':members,
                'details':extra,'validation':score,'theta':fitted})
    selected={}; output={}
    for method,configs in candidates.items():
        best=min(configs,key=lambda c:(c['validation']['nll'],c['lam'],str(c['parameter'])))
        selected[method]=best
        score,rows=macro_metrics(data,best['theta'],'test')
        cache=caches[best['lam']]
        output[method]={'selected':{k:v for k,v in best.items() if k not in ['theta','members']},
            'test_macro':score,'test_per_user':rows,
            'search':[{k:c[k] for k in ['lam','parameter','validation']} for c in configs],
            'neighbor_counts':[len(s)-1 for s in best['members']],
            'no_neighbor_fraction':sum(len(s)==1 for s in best['members'])/u,
            'lemma_parameter_checks':{'lambda_condition':best['lam'] <= 2*math.log(2*u/.05)+d*math.log1p(4*KAPPA*min(len(z) for z in zs)/(d*best['lam'])),
                'delta_condition':.05 <= d*best['lam']/(4*KAPPA*min(len(z) for z in zs)+d*best['lam'])},
            'users':[]}
        for i,(user,members,theta) in enumerate(zip(users,best['members'],best['theta'])):
            gram,count=cache.stats(members)
            row={'id':user['id'],'members':members,'estimate_norm':float(theta.norm())}
            if data['synthetic']:
                bits,means=enumerate_policies(user['policy_phi'])
                pid,details=pessimistic_policy(means,theta,gram,best['lam'],count,u)
                margins=user['policy_reward_difference']
                # True utility evaluated AFTER selection; never used for tuning.
                regrets=torch.where(bits[pid].bool(),margins.clamp_min(0),(-margins).clamp_min(0))
                greedy=(user['policy_phi']@theta).argmax(1)
                row['policy_gap']=float(regrets.mean())
                row['greedy_gap']=float(torch.where(greedy.bool(),margins.clamp_min(0),(-margins).clamp_min(0)).mean())
                row['policy_details']=details
                row['parameter_error']=float((theta-user['theta']).norm())
                cid=data['cluster_ids'][i]
                bad=[v for v in members if float((users[v]['theta']-user['theta']).norm())>1e-10]
                row['cross_cluster_sample_count']=sum(len(zs[v]) for v in members if data['cluster_ids'][v]!=cid)
                row['heterogeneous_sample_count']=sum(len(zs[v]) for v in bad)
                row['heterogeneous_fraction']=row['heterogeneous_sample_count']/count
                row['actual_neighbor_parameter_distances']=[float((users[v]['theta']-user['theta']).norm()) for v in members]
                optimal=(margins<0).long()
                optimum_mean=user['policy_phi'][torch.arange(8,device='cuda'),optimal].mean(0)
                directions=torch.stack([means[pid],optimum_mean])
            else: directions=None
            # Spectra for EVERY user, before and after pooling; no test-label use.
            row['coverage_before']=cache.diagnostics([i],directions)
            row['coverage_after']=cache.diagnostics(members,directions)
            output[method]['users'].append(row)
        if data['synthetic']:
            output[method]['policy_gap']=float(np.mean([r['policy_gap'] for r in output[method]['users']]))
            output[method]['greedy_gap']=float(np.mean([r['greedy_gap'] for r in output[method]['users']]))
    sync()
    fitting_logs=[log for cache in caches.values() for log in cache.fit_log]
    meta={'seconds':time.perf_counter()-start,'users':u,'dimension':d,
        'train_counts':[len(z) for z in zs],'validation_counts':[len(x['val']['y']) for x in users],
        'validation_target0_excluded':data['synthetic'],'test_counts':[len(x['test']['y']) for x in users],
        'max_candidates_per_method':max(len(v) for v in candidates.values()),
        'selection_metric':'macro validation logistic NLL; no test labels or true parameters used',
        'pessimism':'paper beta, alpha=1 and theoretical kappa; greedy estimator diagnostic separately reported',
        'fit_count':sum(len(c.models) for c in caches.values()),
        'fit_max_normalized_gradient':max(x['max_normalized_gradient'] for x in fitting_logs)}
    return {'methods':output,'metadata':meta},selected,caches

def active_experiment(data,selected,caches,cfg,seed):
    best=selected['off_c2pl']; lam=best['lam']; cache=caches[lam]
    targets=cfg.get('active_targets',[0])
    rounds=int(cfg.get('rounds',128)); checkpoints=set([0,1,4,8,16,32,64,128,256,500,rounds])
    results=[]
    for target in targets:
        user=data['users'][target]
        pool=user['pool']['z']; labels=user['pool']['y']; d=pool.shape[1]
        if len(pool)<rounds:
            results.append({'target':target,'skipped':'insufficient disjoint query pool','pool_size':len(pool)})
            continue
        members=best['members'][target]
        offz=torch.cat([data['users'][i]['train']['z'] for i in members])
        offy=torch.cat([data['users'][i]['train']['y'] for i in members])
        for method in ['ada_exact','random_same_start','apo_same_start','apo_no_offline','ada_candidates_128']:
            method_lam=(1/64) if method=='apo_no_offline' else lam
            g=rng(seed*1000+target+11000001)
            z0=offz if method!='apo_no_offline' else offz[:0]
            y0=offy if method!='apo_no_offline' else offy[:0]
            theta=best['theta'][target].clone() if len(z0) else torch.zeros(d,device='cuda',dtype=DTYPE)
            gram=z0.T@z0
            inv=torch.linalg.inv(gram+(method_lam/KAPPA)*torch.eye(d,device='cuda',dtype=DTYPE))
            scores=torch.sum((pool@inv)*pool,dim=1)
            alive=torch.ones(len(pool),device='cuda',dtype=torch.bool)
            chosen=[]; history=[]; pre_history=[]; curve=[]; selection_s=0.; fit_s=0.; approximation=[]
            current_z=z0; current_y=y0
            start=time.perf_counter()
            for t in range(rounds+1):
                if t in checkpoints:
                    cov=coverage(gram,len(z0)+t,method_lam)
                    if t==0: averaged=theta
                    elif method.startswith('apo'): averaged=torch.stack(pre_history).mean(0)
                    else: averaged=paper_average(history,cov['regularized_lambda_min'])
                    row={'round':t,'coverage':cov,'test':binary_metrics(user['test']['z'],user['test']['y'],averaged)}
                    if data['synthetic']:
                        margins=user['policy_reward_difference']
                        decision=(user['policy_phi']@averaged).argmax(1)
                        row['policy_gap']=float(torch.where(decision.bool(),margins.clamp_min(0),(-margins).clamp_min(0)).mean())
                    curve.append(row)
                if t==rounds: break
                sync(); step=time.perf_counter()
                pre_history.append(theta.clone())
                if method.startswith('apo'):
                    # Original APO uses a model-dependent Hessian, recomputed at
                    # the current estimate. Merely weighting query scores by
                    # p(1-p) would be a different acquisition rule.
                    h_inv=torch.linalg.inv(hessian_info(current_z,theta,method_lam))
                    scores=torch.sum((pool@h_inv)*pool,dim=1)
                available=torch.where(alive)[0]
                if method=='random_same_start':
                    idx=int(available[torch.randint(len(available),(1,),generator=g,device='cuda')].item())
                else:
                    candidates=available
                    if method=='ada_candidates_128' and len(candidates)>128:
                        candidates=candidates[torch.randperm(len(candidates),generator=g,device='cuda')[:128]]
                    idx=int(candidates[scores[candidates].argmax()])
                    if method=='ada_candidates_128': approximation.append(float(scores[idx]/scores[available].max()))
                z=pool[idx]
                v=inv@z; denominator=1+z@v
                scores=scores-(pool@v).square()/denominator
                inv=inv-torch.outer(v,v)/denominator
                gram=gram+torch.outer(z,z)
                alive[idx]=False; chosen.append(idx)
                sync(); selection_s+=time.perf_counter()-step
                current_z=torch.cat([z0,pool[chosen]]); current_y=torch.cat([y0,labels[chosen]])
                theta_batch,log=logistic_fit(current_z,current_y,method_lam,initial=theta,max_iter=100)
                theta=theta_batch[0]; history.append(theta.clone()); fit_s+=log['seconds']
                if t%32==31:
                    # Refresh inverse and scores periodically to bound accumulated numerical error.
                    inv=torch.linalg.inv(gram+(method_lam/KAPPA)*torch.eye(d,device='cuda',dtype=DTYPE))
                    scores=torch.sum((pool@inv)*pool,dim=1)
            sync()
            results.append({'target':target,'method':method,'lam':method_lam,'members':members if len(z0) else [],
                'initial_offline_samples':len(z0),'query_pool_size':len(pool),'queried_rows':chosen,
                'seconds':time.perf_counter()-start,'selection_seconds':selection_s,'refit_seconds':fit_s,
                'candidate_quality':approximation,'curve':curve,
                'apo_note':'Hessian uncertainty and arithmetic mean of pre-query estimates; ridge-MLE finite-pool adaptation (original constrained estimator replaced by shared ridge solver); no-offline lambda fixed at 1/64 without offline tuning; warm-start comparator shares offline fit and lambda'})
    return results
