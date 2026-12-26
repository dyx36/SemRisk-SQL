"""Frozen 105-dimension feature contract and label-free official-pool extraction."""
import signal,time,os
from pathlib import Path
import numpy as np
import constraints as c
import local_evidence as old
import contrast_elements as new
from common import *
FEATURE_NAMES=old.FEATURE_NAMES+new.FEATURE_NAMES+tuple(f"peer_centered_{g}_{s}" for g in new.GROUPS for s in ("supported","contradicted"))
def assemble(old_features,components):
 n=len(components)
 assert n > 0 and len(old_features)==n
 a=np.asarray(components,dtype=np.float32);assert a.shape==(n,44)
 v=a[:,:39].reshape(n,13,3);s=v[:,:,0];t=v[:,:,1]
 centered=np.stack((s-s.mean(0,keepdims=True),t-t.mean(0,keepdims=True)),axis=-1).reshape(n,26)
 out=np.concatenate((old_features,a,centered),axis=1);assert out.shape==(n,105)
 return out
def ensure_dev():
 verify_source();qs=list(jsonlines(RUN/'data/questions_dev.jsonl'));rows=list(jsonlines(RUN/'data/candidates_dev.jsonl'))
 assert len(qs)==1534 and len(FEATURE_NAMES)==105
 n,remainder=divmod(len(rows),len(qs))
 if not n or remainder:raise ValueError('Expected a uniform nonempty candidate pool')
 for j,row in enumerate(rows):
  if row['question_id']!=qs[j//n]['question_id'] or row['candidate_index']!=j%n:
   raise ValueError('Candidate order does not match questions')
 pool_id=sha(RUN/'data/candidates_dev.jsonl')
 ready=RUN/'dev_features_ready.json'
 if ready.exists() and read(ready).get('pool_sha256')==pool_id:return
 SOURCE=os.getenv('SEMRISK_FEATURE_CACHE_DIR')
 if not SOURCE:raise ValueError('Set SEMRISK_FEATURE_CACHE_DIR to the source directory')
 SOURCE=Path(SOURCE).expanduser()
 prior_features=np.load(SOURCE/'dev_features.npy');old_ready=read(SOURCE/'dev_features_ready.json')
 assert len(prior_features)==len(rows)
 assert sha(SOURCE/'dev_features.npy')==old_ready['matrix_sha256'];schemas={};matrix=[]
 for k,q in enumerate(qs):
  out=RUN/'component_observations'/('dev_'+str(q['question_id'])+'.json')
  if not out.exists() or read(out).get('pool_sha256')!=pool_id:
   if q['db_id'] not in schemas:schemas[q['db_id']]=read(RUN/'data/schemas'/('dev_'+q['db_id']+'.json'))
   schema=schemas[q['db_id']];source=SOURCE/'contracts'/('dev_'+str(q['question_id'])+'.json');contract=read(source)
   assert contract['question_sha256']==digest(q) and contract['schema_sha256']==digest(schema)
   raw=c.parse_partial_object(contract['raw_response']['choices'][0]['message'].get('content') or '')
   req,audit=new.requirements(raw,q,schema,set(contract['visible_column_ids']));cache={};features=[]
   for i,row in enumerate(rows[k*n:(k+1)*n]):
    assert row['question_id']==q['question_id'] and row['candidate_index']==i
    key=row['sql_sha256']
    if key not in cache:
     def alarm(*args):raise TimeoutError('parser_budget_10s')
     previous=signal.signal(signal.SIGALRM,alarm);signal.alarm(10)
     try:cache[key]=new.observe_document(c.analyze_candidate(row['sql'],{'tables':schema['tables'],'foreign_keys':schema['foreign_keys']}),req)[0]
     except (TimeoutError,RecursionError):cache[key]=[float(j<39 and j%3==2) for j in range(44)]
     finally:signal.alarm(0);signal.signal(signal.SIGALRM,previous)
    features.append(cache[key])
   write(out,dict(pool_sha256=pool_id,question_id=q['question_id'],components=features,source_contract_sha256=sha(source),labels_used=False))
  values=read(out)['components'];matrix.extend(assemble(prior_features[k*n:(k+1)*n],values))
  if (k+1)%100==0 or k==0:event('CONTRAST_DEV_FEATURE_PROGRESS',questions=k+1,total=1534)
 a=np.asarray(matrix,dtype=np.float32);assert a.shape==(len(rows),105) and np.isfinite(a).all()
 np.save(RUN/'dev_features.npy',a)
 # Existing compiler-invalid flags and index are copied by SHA from the original pool.
 write(RUN/'dev_features_ready.json',dict(questions=1534,candidates=len(rows),pool_sha256=pool_id,features=FEATURE_NAMES,matrix_sha256=sha(RUN/'dev_features.npy'),index_sha256=sha(RUN/'dev_index.jsonl'),labels_used=False))
 event('CONTRAST_DEV_FEATURES_COMPLETE')
