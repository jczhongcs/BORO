from __future__ import annotations
import hashlib
import math
import numpy as np
from .project import load_study

ARRAY_KEYS=frozenset({"initial_weight","initial_bias","train_x","train_y","validation_x","validation_y"})


def fingerprints(data):
    return {name:{"shape":list(value.shape),"dtype":str(value.dtype),
                  "sha256":hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
            for name,value in data.items()}


def validate_data(data,seed):
    study=load_study()
    if isinstance(seed,bool) or seed not in study["seeds"]:
        raise ValueError("Use one of the five selected data seeds")
    if set(data)!=ARRAY_KEYS or any(not isinstance(a,np.ndarray) for a in data.values()):
        raise ValueError("Data must contain exactly the six declared NumPy arrays")
    if any(not np.isfinite(a).all() for a in data.values()):
        raise ValueError("Nonfinite training/validation array")
    if fingerprints(data)!=study["data"]["array_fingerprints"][str(seed)]:
        raise ValueError("Generated arrays differ from the original training inputs")
    return data


def _orthogonal(rng,dimension):
    q,r=np.linalg.qr(rng.normal(size=(dimension,dimension)))
    signs=np.sign(np.diag(r))
    signs[signs==0]=1.
    return q*signs


def _draw_split(rng,config,means,rotation,n_samples):

    labels=rng.binomial(1,config["prevalence"],size=n_samples).astype(np.int64)
    overlap_probability=np.where(labels==1,config["positive_overlap_fraction"],
                                  config["negative_overlap_fraction"])
    overlap=rng.binomial(1,overlap_probability).astype(bool)
    informative=np.empty((n_samples,2),dtype=np.float64)
    for label,name in ((0,"negative"),(1,"positive")):
        for is_overlap,suffix in ((False,"easy"),(True,"overlap")):
            mask=(labels==label)&(overlap==is_overlap)
            informative[mask]=rng.normal(loc=means[f"{name}_{suffix}"],scale=config["informative_sd"],
                                         size=(int(mask.sum()),2))
    nuisance=rng.normal(loc=0.,scale=config["nuisance_sd"],
                        size=(n_samples,config["n_features"]-2))
    latent=np.concatenate([informative,nuisance],axis=1)
    observed=latent@rotation
    return observed.astype(np.float32),labels.astype(np.float32)


def generate_data(seed, include_test=False):

    study=load_study()
    if isinstance(seed,bool) or seed not in study["seeds"]:
        raise ValueError("Use one of the five selected data seeds")
    seed=int(seed)
    config=study["data"]
    world_rng=np.random.default_rng(config["world_seed"])
    sample_rng=np.random.default_rng(seed)
    easy_axis=world_rng.normal(size=2)
    easy_axis/=np.linalg.norm(easy_axis)
    secondary_axis=np.array([-easy_axis[1],easy_axis[0]])
    easy_jitter=world_rng.uniform(.90,1.10)
    overlap_jitter=world_rng.uniform(.90,1.10)
    secondary_sign=world_rng.choice((-1.,1.))
    means={
        "positive_easy":(config["easy_separation"]*easy_jitter*easy_axis
                         -secondary_sign*config["easy_secondary_conflict"]*secondary_axis),
        "negative_easy":(-config["easy_separation"]*easy_jitter*easy_axis
                         +secondary_sign*config["easy_secondary_conflict"]*secondary_axis),
        "positive_overlap":(config["overlap_location"]*overlap_jitter*easy_axis
                            +secondary_sign*config["secondary_separation"]*secondary_axis),
        "negative_overlap":(config["overlap_location"]*overlap_jitter*easy_axis
                            -secondary_sign*config["secondary_separation"]*secondary_axis)}
    rotation=_orthogonal(world_rng,config["n_features"])
    train_x,train_y=_draw_split(sample_rng,config,means,rotation,config["n_train"])
    validation_x,validation_y=_draw_split(sample_rng,config,means,rotation,config["n_validation"])
    if include_test:
        test_x,test_y=_draw_split(sample_rng,config,means,rotation,config["n_test"])
    train_mean=train_x.mean(axis=0,dtype=np.float64)
    train_sd=train_x.std(axis=0,dtype=np.float64)
    train_sd=np.where(train_sd<1e-6,1.,train_sd)
    train_x=((train_x-train_mean)/train_sd).astype(np.float32)
    validation_x=((validation_x-train_mean)/train_sd).astype(np.float32)
    init_rng=np.random.default_rng(1_000_000+seed)
    bound=1./math.sqrt(config["n_features"])
    data={"initial_weight":init_rng.uniform(-bound,bound,size=config["n_features"]).astype(np.float32),
          "initial_bias":np.asarray(init_rng.uniform(-bound,bound),dtype=np.float32),
          "train_x":train_x,"train_y":train_y,"validation_x":validation_x,"validation_y":validation_y}
    validate_data(data,seed)
    if include_test:
        test={"test_x":((test_x-train_mean)/train_sd).astype(np.float32),"test_y":test_y}
        if fingerprints(test)!=config["test_array_fingerprints"][str(seed)]:
            raise ValueError("Generated test array fingerprint mismatch")
        data.update(test)
    return data


generate_dataset=generate_data
