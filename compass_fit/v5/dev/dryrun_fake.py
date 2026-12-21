"""Crash-test the pipeline on FAKE trials (random-walk heading, random fluorescence). No real TE values are used."""
import os, sys, numpy as np
os.environ["COMPASS_FIT_V5_OUT"]="/tmp/v5_dry"; sys.path.insert(0,'.')
import run_experiment_v5 as R
real,_ = R.v3.load_eb_trials()
rng=np.random.default_rng(1)
fake=[]
for i,(fly,split) in enumerate([(101,'train'),(102,'train'),(103,'train'),(201,'test'),(202,'test'),(203,'test')]):
    for tri in range(2):
        tmpl=real[i]; T=400
        t=np.arange(T)*0.092
        ang=np.angle(np.exp(1j*np.cumsum(rng.normal(0,0.15,T))))
        epg=rng.random((T,tmpl['epg'].shape[1]))
        fake.append(dict(tmpl, fly=f'Fly {fly}', trial=f'Trial{tri+1}', split=split, t=t, angle=ang, epg=epg, pen=epg.copy()))
R.v3.load_eb_trials=lambda: (fake, {f:R.v1.fly_alignment([x for x in fake if x['fly']==f]) for f in {x['fly'] for x in fake}})
R.require_freeze=lambda: ("dry","dry")
R.SEEDS=[0,1]; R.TAU_GRID=(0.05,0.1)
R.main()
