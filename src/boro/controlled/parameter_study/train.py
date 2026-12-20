from __future__ import annotations
import argparse
import copy
import csv
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import random
import re
import warnings
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from .data import ARRAY_KEYS,generate_data,validate_data
from .loss import BOROLoss,require_finite,NumericalFailure
from .metrics import metric_bundle
from .project import load_study,path,result_rows
from .randomness import epoch_permutation,history_indices

OUTPUT="results/controlled/parameter_study_reproduced.csv"
OUTPUT_FIELDS=("run_id","config_id","seed","method","epochs","test_r95")


def check_versions(actual, expected, mode="strict"):
    """Accept only pinned releases. Compatibility permits Torch build tags."""
    if mode not in ("strict", "compatible"):
        raise ValueError("Expected runtime mode strict or compatible")
    for name, value in actual.items():
        if value == expected[name]:
            continue
        compatible = (
            mode == "compatible" and name in {"torch", "torchvision"}
            and re.fullmatch(re.escape(expected[name]) + r"\+(?:cpu|cu[0-9]+)", value)
        )
        if not compatible:
            raise RuntimeError(f"Expected {name}={expected[name]}, found {value} ({mode} mode)")
        warnings.warn(f"Using {name}={value} on CPU in compatible mode", RuntimeWarning)


def configure_runtime(study=None, mode="strict"):
    study=load_study() if study is None else study
    expected=study["runtime"]
    actual={"python":platform.python_version(),"torch":str(torch.__version__),
            "numpy":np.__version__,"torchvision":importlib.metadata.version("torchvision"),
            "scikit_learn":importlib.metadata.version("scikit-learn"),
            "scipy":importlib.metadata.version("scipy")}
    check_versions(actual, expected, mode)
    if expected["device"]!="cpu" or expected["dtype"]!="float32" or expected["threads"]!=4:
        raise ValueError("The selected study uses CPU float32 and four threads")
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True,warn_only=True)
    if torch.get_default_dtype()!=torch.float32:raise ValueError("Default Torch dtype must be float32")
    return actual


def configuration(config_id,study=None):
    study=load_study() if study is None else study
    matches=[c for c in study["configurations"] if c["config_id"]==config_id]
    if len(matches)!=1:raise ValueError("Unknown or duplicate selected configuration: "+str(config_id))
    item=copy.deepcopy(matches[0])
    if item["method"]=="BORO":
        item["loss_kwargs"]=copy.deepcopy(study["boro"]["loss_defaults"])
        item["loss_kwargs"].update(item["loss_overrides"])
        item["protocol"]=copy.deepcopy(study["boro"])
        item["protocol"]["margin_optimizer"]["lr"]=item["margin_learning_rate"]
    elif item["method"]=="Focal":
        item["protocol"]=copy.deepcopy(study["focal"])
    else:raise ValueError("Unknown method")
    return item


def run_id(config_id,seed):
    study=load_study()
    if isinstance(seed,bool) or seed not in study["seeds"]:raise ValueError("Unknown selected data seed")
    item=configuration(config_id,study)
    if item["method"]=="Focal":return f"F_{seed}_FOCAL"
    prefix="ML" if config_id.startswith("ML") else ("HS" if config_id.startswith("HS") else "D")
    return f"{prefix}_{seed}_{config_id}"


class LinearScoreHead(nn.Module):
    def __init__(self,input_dimension):
        super().__init__()
        self.linear=nn.Linear(input_dimension,1)
    def forward(self,x):
        return self.linear(x).squeeze(1)


def make_optimizer(model,objective,protocol):
    m=protocol["model_optimizer"]
    q=protocol["margin_optimizer"]
    return torch.optim.AdamW([
        {"params":list(model.parameters()),"lr":m["lr"],"weight_decay":m["weight_decay"]},
        {"params":[objective.margin],"lr":q["lr"],"weight_decay":q["weight_decay"]}
    ],betas=tuple(m["betas"]),eps=m["eps"])


def _tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()




def capture_rng():
    return {"python":random.getstate(),"numpy":np.random.get_state(),"torch":torch.get_rng_state().clone()}


class Trainer:

    def __init__(self,config_id,seed,data=None,*,runtime="strict"):
        self.study=load_study()
        configure_runtime(self.study, runtime)
        self.resolved=configuration(config_id,self.study)
        self.config_id=config_id
        self.seed=int(seed)
        self.run_id=run_id(config_id,seed)
        self.method=self.resolved["method"]
        self.protocol=self.resolved["protocol"]
        self.data=generate_data(seed) if data is None else validate_data(data,seed)
        random.seed(self.seed);np.random.seed(self.seed);torch.manual_seed(self.seed)
        self.x=torch.from_numpy(self.data["train_x"])
        self.y=torch.from_numpy(self.data["train_y"])
        self.model=LinearScoreHead(self.x.shape[1])
        with torch.no_grad():
            self.model.linear.weight.copy_(torch.from_numpy(self.data["initial_weight"].reshape(1,-1)))
            self.model.linear.bias.copy_(torch.from_numpy(np.asarray(self.data["initial_bias"]).reshape(-1)))
        if self.method=="BORO":
            self.objective=BOROLoss(**self.resolved["loss_kwargs"])
            self.objective.margin.requires_grad_(self.resolved["margin_trainable"])
            self.objective.initialize_history(self.y,seed=0)
            self.optimizer=make_optimizer(self.model,self.objective,self.protocol)
            self.margin_trainable=self.resolved["margin_trainable"]
            self.initial_margin=self.objective.margin.detach().clone()
        else:
            from functools import partial
            from torchvision.ops import sigmoid_focal_loss
            self.objective=partial(sigmoid_focal_loss,**self.protocol["loss"])
            p=self.protocol["optimizer"]
            self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=p["lr"],weight_decay=p["weight_decay"],
                betas=tuple(p["betas"]),eps=p["eps"],foreach=None,fused=None)
            self.margin_trainable=None
            self.initial_margin=None
        self.loss=self.objective
        self.epoch=1
        self.cursor=0
        self.global_update=0
        self.last_refreshed_epoch=0
        self.loop_phase="batches"
        self.permutation=epoch_permutation(self.seed,self.epoch,len(self.y))
        self.last_history_indices=None
        self.step_records=[]
        self.epoch_records=[]
        self.last_step_diagnostics=None
        self.validation_scores=None
        self.validation=None
        self._epoch_weighted_loss=0.
        self._epoch_seen=0
        self.assert_margin_policy()

    def assert_margin_policy(self):
        if self.method!="BORO":return
        margin=self.objective.margin
        groups=self.optimizer.param_groups
        expected=self.resolved["margin_learning_rate"]
        if len(groups)!=2 or groups[0]["lr"]!=.001 or groups[1]["lr"]!=expected or groups[1]["params"][0] is not margin or margin.requires_grad is not self.margin_trainable:
            raise RuntimeError("Native optimizer geometry/margin policy changed")
        if not torch.isfinite(margin).all() or float(margin.detach())<0:raise NumericalFailure("Invalid margin")
        if not self.margin_trainable:
            if margin.detach().cpu().numpy().tobytes()!=self.initial_margin.cpu().numpy().tobytes() or margin.grad is not None or margin in self.optimizer.state:
                raise RuntimeError("Fixed margin changed, acquired a gradient or acquired Adam state")

    def next_batch_ids(self):
        if self.loop_phase!="batches":return None
        return self.permutation[self.cursor:self.cursor+self.protocol["batch_size"]].clone()

    def step(self):
        if self.loop_phase!="batches":raise RuntimeError("Explicit epoch refresh is required")
        ids=self.next_batch_ids()
        if ids.numel()==0:raise RuntimeError("Empty update")
        self.optimizer.zero_grad(set_to_none=True)
        self.model.train()
        scores=self.model(self.x[ids])
        require_finite("input_scores",scores)
        if self.method=="BORO":
            idx=history_indices(self.objective.prev_labels,
                {"positive":self.objective.max_prev_positives,"negative":self.objective.max_prev_negatives},
                self.seed,self.global_update)
            self.objective.set_history_indices(idx)
            self.last_history_indices={key:value.clone() for key,value in idx.items()}
        used_margin=float(self.objective.margin.detach()) if self.method=="BORO" else None
        scalar=self.objective(scores,self.y[ids])
        require_finite("loss",scalar)
        scalar.backward()
        parameters=list(self.model.named_parameters())
        if self.method=="BORO":parameters+=[("margin",self.objective.margin)]
        for name,parameter in parameters:require_finite("gradient:"+name,parameter.grad)
        self.optimizer.step()
        if self.method=="BORO":
            margin_before_projection=float(self.objective.margin.detach())
            self.objective.clamp_margin_()
        for name,parameter in parameters:require_finite("updated_parameter:"+name,parameter)
        for state in self.optimizer.state.values():
            for value in state.values():require_finite("optimizer_state",value)
        self.global_update+=1
        if self.method=="BORO":
            branch="initial" if self.objective.tau_p is None else ("warm" if self.objective.history_update_count<3 else "band")
            row={"epoch":self.epoch,"global_update":self.global_update,"batch_size":len(ids),
                 "batch_id_hash":_tensor_hash(ids),"history_positive_id_hash":_tensor_hash(idx["positive"]),
                 "history_negative_id_hash":_tensor_hash(idx["negative"]),"loss":float(scalar.detach()),
                 "margin":float(self.objective.margin.detach()),"margin_before_projection":margin_before_projection,
                 "branch":branch}
            self.last_step_diagnostics={"margin_used_in_loss":used_margin,
                "margin_gradient":None if self.objective.margin.grad is None else float(self.objective.margin.grad.detach()),
                "margin_gradient_count":int(self.objective.margin.grad is not None),
                "margin_trainable":self.margin_trainable,"model_learning_rate":self.optimizer.param_groups[0]["lr"],
                "nominal_margin_group_lr":self.optimizer.param_groups[1]["lr"],
                "effective_margin_learning_rate":self.optimizer.param_groups[1]["lr"] if self.margin_trainable else None}
            self.assert_margin_policy()
        else:
            row={"epoch":self.epoch,"global_update":self.global_update,"batch_size":len(ids),
                 "batch_id_hash":_tensor_hash(ids),"loss":float(scalar.detach())}
            self.last_step_diagnostics={}
            self._epoch_weighted_loss+=float(scalar.detach())*len(ids)
            self._epoch_seen+=len(ids)
        self.step_records.append(row)
        self.cursor+=len(ids)
        if self.cursor==len(self.y):self.loop_phase="awaiting_history_refresh"
        return row

    def refresh_epoch(self):
        if self.loop_phase!="awaiting_history_refresh" or self.last_refreshed_epoch>=self.epoch:
            raise RuntimeError("Epoch refresh phase mismatch")
        self.model.eval()
        if self.method=="BORO":
            with torch.no_grad():scores=self.model(self.x)
            require_finite("full_train_refresh",scores)
            self.objective.update_history(scores,self.y)
            record={"epoch":self.epoch,"global_update":self.global_update,
                "history_count":self.objective.history_update_count,"raw_tau":self.objective.raw_tau_p,
                "tau":self.objective.tau_p,"margin":float(self.objective.margin.detach()),
                "train_score_mean":float(scores.mean()),"train_score_sd":float(scores.std(unbiased=False))}
        with torch.no_grad():
            self.validation_scores=self.model(torch.from_numpy(self.data["validation_x"])).cpu().numpy().copy()
        require_finite("validation_scores",torch.from_numpy(self.validation_scores))
        self.validation=metric_bundle(self.data["validation_y"],self.validation_scores)
        if self.method=="BORO":record["validation"]=self.validation
        else:
            if self._epoch_seen!=len(self.y):raise RuntimeError("Incomplete Focal epoch")
            record={"epoch":self.epoch,"updates":self.global_update,
                "mean_train_loss":self._epoch_weighted_loss/self._epoch_seen,
                "validation_primary_r95":self.validation["primary_r95"],"batch_schedule_sha256":_tensor_hash(self.permutation)}
        self.epoch_records.append(record)
        self.last_refreshed_epoch=self.epoch
        if self.epoch==self.protocol["epochs"]:
            self.loop_phase="finished"
        else:
            self.epoch+=1;self.cursor=0
            self.permutation=epoch_permutation(self.seed,self.epoch,len(self.y))
            self.loop_phase="batches"
            self._epoch_weighted_loss=0.;self._epoch_seen=0
        return record

    def run_updates(self,total_updates):
        while self.global_update<total_updates:
            if self.loop_phase=="awaiting_history_refresh":self.refresh_epoch()
            if self.loop_phase=="finished":raise ValueError("Requested updates exceed the fixed budget")
            self.step()
        return self

    def run(self,on_step=None,on_epoch=None):
        while self.loop_phase!="finished":
            if self.loop_phase=="batches":
                row=self.step()
                if on_step is not None:on_step(self,row)
            else:
                row=self.refresh_epoch()
                if on_epoch is not None:on_epoch(self,row)
        expected=self.protocol["epochs"]*math.ceil(len(self.y)/self.protocol["batch_size"])
        if self.global_update!=expected:raise RuntimeError("Incomplete fixed update budget")
        return {"run_id":self.run_id,"config_id":self.config_id,"seed":self.seed,"method":self.method,
                "epochs":self.protocol["epochs"],"validation_r95":self.validation["primary_r95"]}

    def snapshot(self):
        history=None
        if self.method=="BORO":
            history={name:(getattr(self.objective,name).clone() if isinstance(getattr(self.objective,name),torch.Tensor) else getattr(self.objective,name))
                     for name in ("prev_scores","prev_labels","raw_tau_p","tau_p","history_update_count")}
        return {"model":copy.deepcopy(self.model.state_dict()),"loss":copy.deepcopy(self.objective.state_dict()) if self.method=="BORO" else {},
            "optimizer":copy.deepcopy(self.optimizer.state_dict()),"history":history,
            "loop":{"epoch":self.epoch,"cursor":self.cursor,"global_update":self.global_update,
                    "last_refreshed_epoch":self.last_refreshed_epoch,"loop_phase":self.loop_phase,"permutation":self.permutation.clone()},
            "rng":capture_rng(),"step_records":copy.deepcopy(self.step_records),"epoch_records":copy.deepcopy(self.epoch_records),
            "last_history_indices":copy.deepcopy(self.last_history_indices),"model_training":self.model.training}


def train_one(config_id,seed,data=None,on_step=None,on_epoch=None):
    return Trainer(config_id,seed,data).run(on_step=on_step,on_epoch=on_epoch)


def main():
    parser=argparse.ArgumentParser(description='Reproduce the fixed-budget training and test metrics for the two figures.')
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all",action="store_true",help="Explicitly reproduce all selected runs")
    choice.add_argument("--run-id",help="Reproduce one selected native run ID")
    parser.add_argument("--verify",action="store_true",help="Require exact equality to supplied test R95")
    parser.add_argument("--runtime", choices=("strict", "compatible"), default="strict",
                        help="Compatible mode also accepts +cpu and +cuNNN Torch build suffixes.")
    parser.add_argument("--output", type=Path, default=path(OUTPUT),
                        help="CSV path for this run. Existing run IDs cannot be replaced.")
    args=parser.parse_args()
    study=load_study()
    selected=[(run_id(c["config_id"],seed),c["config_id"],seed)
              for c in study["configurations"] for seed in study["seeds"]]
    if not args.all:
        selected=[entry for entry in selected if entry[0]==args.run_id]
        if len(selected)!=1:parser.error("Unknown selected run ID")
    golden={r["run_id"]:r for r in result_rows()} if args.verify else {}
    destination = args.output.expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("a+",newline="",encoding="utf-8") as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as exc:raise RuntimeError("Another reproduction process owns this output") from exc
        handle.seek(0);reader=csv.DictReader(handle);existing=list(reader)
        if reader.fieldnames is not None and reader.fieldnames!=list(OUTPUT_FIELDS):raise ValueError("Unexpected reproduction output schema")
        known={entry[0] for entry in [(run_id(c["config_id"],s),c["config_id"],s) for c in study["configurations"] for s in study["seeds"]]}
        old_ids=[r["run_id"] for r in existing]
        if len(old_ids)!=len(set(old_ids)) or not set(old_ids)<=known:raise ValueError("Invalid existing reproduction run IDs")
        collisions=set(old_ids)&{entry[0] for entry in selected}
        if collisions:raise FileExistsError("Refusing to overwrite reproduced run IDs: "+", ".join(sorted(collisions)))
        handle.seek(0,os.SEEK_END)
        writer=csv.DictWriter(handle,fieldnames=OUTPUT_FIELDS,lineterminator="\n")
        if handle.tell()==0:writer.writeheader();handle.flush()
        data_cache={}
        for identity,cid,seed in selected:
            if seed not in data_cache:data_cache[seed]=generate_data(seed,include_test=True)
            data=data_cache[seed]
            trainer=Trainer(cid,seed,{k:data[k] for k in ARRAY_KEYS},runtime=args.runtime)
            trainer.run()
            trainer.model.eval()
            with torch.no_grad():
                test_scores=trainer.model(torch.from_numpy(data["test_x"])).cpu().numpy()
            require_finite("test_scores",torch.from_numpy(test_scores))
            row={"run_id":identity,"config_id":cid,"seed":seed,"method":trainer.method,
                 "epochs":trainer.protocol["epochs"],
                 "test_r95":metric_bundle(data["test_y"],test_scores)["primary_r95"]}
            if args.verify and row["test_r95"]!=golden[identity]["test_r95"]:
                raise RuntimeError("Reproduced test R95 differs from supplied result: "+identity)
            writer.writerow(row);handle.flush();os.fsync(handle.fileno())
            print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)


if __name__=="__main__":main()
