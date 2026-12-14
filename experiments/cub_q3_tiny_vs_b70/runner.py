from __future__ import annotations
import argparse, csv, fcntl, gc, hashlib, json, os, shutil, subprocess, sys, time, uuid, zipfile
from pathlib import Path

REPO_PIN = "9f8ba9b427b4f3ee0454504e231f1f42c8c21011"
NATIVE_SHA = "131ae8ed62739372bb20541ad1e2a3b8af233b4f349ed9ca00dc89c8467cb63c"
WEIGHTS = {
    "tiny": "21b726bb286e037f00a23fb4699fa9bda9c75b6a615bd57ce3013cec1b528d54",
    "base": "801f2ba95801bdcc9a8b77e293d38b35b355dbc813ef609cd82e18c3a185e8da",
}
PAIRS = {1: (20261014, 1), 2: (20261015, 2)}
SEEDS = (42, 43, 44)
SEGMENTS = ((0, 30, 0, 40), (30, 50, 40, 20), (50, 70, 60, 20))
VERSIONS = {"torch":"2.11.0+cu130","torchvision":"0.26.0+cu130","numpy":"2.1.3","Pillow":"11.3.0"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def seal(path, obj):
    if path.exists() and read(path) != obj:
        raise RuntimeError(f"계약이 바뀌었습니다: {path}")
    if not path.exists():
        write(path, obj)


def pin_weights(inputs, cache, kind):
    source = inputs / "teacher_weights" / f"dinov3_convnext_{kind}.pth"
    target = cache / source.name
    if not target.exists():
        if not source.is_file():
            raise FileNotFoundError(source)
        part = target.with_suffix(".part")
        shutil.copyfile(source, part)
        if sha(part) != WEIGHTS[kind]:
            raise ValueError(f"DINO {kind} pretrained SHA 불일치")
        part.replace(target)
    if sha(target) != WEIGHTS[kind]:
        raise ValueError(f"DINO {kind} local SHA 불일치")
    return target


def atomic_checkpoint(path, obj):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    temp.replace(path)


def completed(path, config=None):
    flag = path / "RQ_COMPLETE.json"
    if not flag.is_file():
        return None
    obj = read(flag)
    if config is not None and obj.get("contract") != config:
        raise ValueError(f"저장된 작업의 계약이 다릅니다: {path}")
    for name, expected in obj["files"].items():
        if sha(path / name) != expected:
            raise ValueError(f"완료 파일 SHA 불일치: {path / name}")
    return obj


def finish(path, names, **metadata):
    write(path / "RQ_COMPLETE.json", {**metadata, "files": {n: sha(path/n) for n in names}})


def current_env():
    import importlib.metadata as im
    import torch, torchvision
    seen = {k: im.version(k) for k in VERSIONS}
    result = {"versions":seen, "python":list(sys.version_info[:2]),
              "gpu":torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              "cuda":torch.version.cuda}
    if seen != VERSIONS or result["python"] != [3,13] or result["gpu"] != "NVIDIA L4" or result["cuda"] != "13.0":
        raise RuntimeError(f"PINNED_RUNTIME_MISMATCH: {result}; 예상 L4/Python3.13/CUDA13.0/{VERSIONS}")
    torchvision.ops.nms(torch.tensor([[0.,0.,1.,1.]]), torch.tensor([.5]), .5)
    return result


def setup_native(a):
    root = a.cache / "native"
    if not (root/"FROZEN_SOURCE.json").exists():
        archive = a.base/"TeacherSizeKD_TeamCUB_851a48b_v1/packages/CUB_FROZEN_RUN_v1.zip"
        if sha(archive) != NATIVE_SHA:
            raise ValueError("팀 Tiny ZIP SHA 불일치")
        temp = root.with_name("native."+uuid.uuid4().hex)
        temp.mkdir()
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or any(not (temp/n).resolve().is_relative_to(temp) for n in z.namelist()):
                raise ValueError("팀 Tiny ZIP 구조 불일치")
            z.extractall(temp)
        temp.replace(root)
    manifest = read(root/"FROZEN_SOURCE.json")
    if any(sha(root/k) != v for k,v in manifest["sha256"].items()):
        raise ValueError("팀 Tiny 코드 SHA 불일치")
    sys.path.insert(0, str(root))
    from nskd.io import code_identity
    if code_identity() != manifest["code_id"]:
        raise ValueError("팀 Tiny code ID 불일치")
    return root


def tiny(a):
    import torch
    root = setup_native(a)
    from nskd import io, pipeline, models, train, data, team_cub
    ck = a.shard/"tiny"
    cfg = read(root/"configs/experiment.json")
    cfg.update(dataset="cub200", num_classes=200, teacher_seed=PAIRS[a.pair][0])
    if (cfg["head_epochs"], cfg["teacher_finetune_epochs"]) != (5,40):
        raise ValueError("팀 Tiny recipe 불일치")
    manifest = team_cub.build_manifest(a.data, require_images=True)
    sets = {s:data.ImageDataset(a.data, manifest[s], data.make_transforms(cfg, s=="train"),
                bottom_crop_pixels=manifest["preprocessing"]["bottom_crop_pixels"]) for s in ("train","val")}
    w = pin_weights(a.inputs, a.cache, "tiny")
    seed = cfg["teacher_seed"]
    io.seed_everything(seed)
    model = models.build_teacher("tiny", 200, w)
    pipeline.assert_native_teacher(model, "tiny")
    source = {"native_size":"tiny", "backbone_sha256":WEIGHTS["tiny"], "upstream":cfg["teacher_source_commit"],
              "backbone_digest":io.model_state_identity({k:v for k,v in model.state_dict().items() if not k.startswith("head.")})}
    ct = pipeline.contract(cfg, manifest, "cub200/teacher_tiny", seed, source)
    if completed(ck, ct):
        return
    rows = train.fit(model, sets["train"], sets["val"], ck, 45, seed, cfg, ct, models.model_spec(model),
                    backbone_lr=cfg["teacher_backbone_lr"],head_lr=cfg["teacher_head_lr"],
                    head_warmup_epochs=5, device="cuda")
    if len(rows)!=45 or read(ck/"status.json")["state"]!="complete":
        raise RuntimeError("Tiny 미완료")
    val = io.checkpoint_read(ck/"best.pt")
    if val["contract"] != ct or io.model_state_identity(val["model_state"]) != val["model_digest"]:
        raise ValueError("Tiny best 불일치")
    finish(ck, ["best.pt","history.json"], contract=ct, model_digest=val["model_digest"])


def engine(a, kind):
    sys.path.insert(0, str(a.repo))
    from experiments.cub_taylor_kd.bootstrap import load_runtime
    return load_runtime(kind, repo_root=a.repo, drive_project_root=a.base)


def setup(a):
    import torch
    package = engine(a, "teacher")
    from lightio.runtime_bootstrap import cub_runtime_bindings
    from lightio.readiness import ensure_data
    from phaseb.native import ROOT
    env = current_env()
    cfg, current, match = cub_runtime_bindings()
    pin = read(ROOT/"configs/readonly_inputs.json")["datasets"]["cub200"]
    match(pin["baseline_execution_runtime"], current())
    for kind in WEIGHTS:
        pin_weights(a.inputs,a.cache,kind)
    sets, receipt = ensure_data(str(a.inputs), a.cache/"data", a.data)
    if tuple(len(sets[k]) for k in ("train","val")) != (4794,1200):
        raise ValueError("train/Val 건수 불일치")
    h = read(a.repo/"docs/results/cub_taylor_ce_kl_from_b0/hard_classes.json")
    hard = list(h["class_ids"])
    if len(set(hard))!=40 or not set(hard) <= set(range(200)):
        raise ValueError("고정 Hard40 목록 불일치")
    seal(a.shard/"PROTOCOL.json", {"runtime":env,"repo":REPO_PIN,"native_zip_sha256":NATIVE_SHA,
         "weights":WEIGHTS,"hard40":hard,"split_id":pin["split_id"],"teacher_seeds":list(PAIRS[a.pair]),
         "student_seeds":list(SEEDS),"runner_sha256":sha(__file__)})
    write(a.cache/"DATA.json",{"root":receipt["data_root"]})


def dense(a):
    import random, numpy as np, torch
    from torch import nn
    from torch.utils.data import DataLoader
    from lightio.github_source import pair_dataset
    from phaseb.native import module
    w = pin_weights(a.inputs,a.cache,"base")
    models = module("cub200","models")
    ni = module("cub200","io")
    seed = PAIRS[a.pair][1]
    ck = a.shard/"dense"
    cfg = {"seed":seed,"epochs":20,"batch_size":8,"backbone_lr":1e-5,"head_lr":1e-4,"weight_decay":.01,
           "scheduler":None,"weights_sha256":WEIGHTS["base"],"runtime":current_env()}
    if completed(ck,cfg):
        return
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model = models.build_teacher("base",200,w)
    torch.manual_seed(seed)
    model.head = nn.Linear(model.embed_dim,200)
    model.to("cuda")
    opt = torch.optim.AdamW([{"params":[p for n,p in model.named_parameters() if not n.startswith("head.")],"lr":1e-5},
                            {"params":model.head.parameters(),"lr":1e-4}],weight_decay=.01)
    amp = torch.amp.GradScaler("cuda")
    gen = torch.Generator().manual_seed(seed)
    sets = contexts(a,False)[1]
    tl = DataLoader(pair_dataset(sets["train"]),batch_size=8,shuffle=True,num_workers=0,pin_memory=True,generator=gen)
    vl = DataLoader(pair_dataset(sets["val"]),batch_size=8,shuffle=False,num_workers=0,pin_memory=True)
    history=[]
    last=ck/"last.pth"
    best = None
    if last.exists():
        d=torch.load(last,map_location="cpu",weights_only=True)
        if d["config"]!=cfg or ni.model_state_identity(d["model_state"])!=d["digest"]:
            raise ValueError("Dense 재개 SHA/계약 불일치")
        model.load_state_dict(d["model_state"],strict=True)
        opt.load_state_dict(d["optimizer"]);amp.load_state_dict(d["amp"]);gen.set_state(d["generator"])
        ni.restore_rng(d["rng"]);history=d["history"];best=d["best"]
        del d
    def epoch(loader, learning):
        model.train(learning);n=good=0;losses=0.
        for x,y in loader:
            x,y=x.to("cuda",non_blocking=True),y.to("cuda",non_blocking=True)
            if learning: opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(learning):
                with torch.autocast("cuda",dtype=torch.float16,enabled=learning):
                    logits=model(x);loss=nn.functional.cross_entropy(logits,y)
                if not bool(torch.isfinite(loss)): raise FloatingPointError("Nonfinite Dense loss")
                if learning: amp.scale(loss).backward();amp.step(opt);amp.update()
            n+=len(y);good+=int((logits.detach().argmax(1)==y).sum());losses+=float(loss.detach())*len(y)
        if learning: opt.zero_grad(set_to_none=True)
        return losses/n,good/n
    for i in range(len(history)+1,21):
        tick=time.perf_counter();tr,ta=epoch(tl,True);ce,oa=epoch(vl,False)
        row={"epoch":i,"train_loss":tr,"train_accuracy":ta,"validation_loss":ce,"validation_accuracy":oa,
             "seconds":time.perf_counter()-tick}
        history.append(row); print("Dense",row,flush=True)
        st={k:v.detach().cpu() for k,v in model.state_dict().items()}
        digest=ni.model_state_identity(st)
        # Per-epoch named best candidate avoids a partially written best/last pair on restart.
        if best is None or (-oa,ce,i)<tuple(best["score"]):
            name=f"candidate_{i:02d}.pth"
            atomic_checkpoint(ck/name,{"model_state":st,"model_digest":digest,"model_spec":models.model_spec(model),"row":row})
            best={"name":name,"score":[-oa,ce,i],"digest":digest}
        atomic_checkpoint(last,{"config":cfg,"history":history,"model_state":st,"digest":digest,
            "optimizer":opt.state_dict(),"amp":amp.state_dict(),"rng":ni.rng_state(),"generator":gen.get_state(),"best":best})
        write(ck/"history.json",history)
    # Recover a missing history.json write if last.pth was already committed.
    write(ck/"history.json",history)
    src=ck/best["name"]
    value=torch.load(src,map_location="cpu",weights_only=True)
    if ni.model_state_identity(value["model_state"])!=best["digest"]:
        raise ValueError("Dense best tensor digest differs")
    atomic_checkpoint(ck/"best.pth",value)
    finish(ck,["best.pth","history.json"], contract=cfg, model_digest=best["digest"])


def contexts(a,test):
    from phaseb.pipeline import context
    p,m,s=context("cub200",{},{"cub200":str(a.data)},test=test)
    return m,s

def prune(a):
    import io, torch
    from dataclasses import asdict
    from lightio import store
    from lightio.backend import LocalBackend,atomic_bytes,require_name
    from lightio.identity import identity,NAMESPACE
    from lightio.lease import WriterLease
    from lightio.contracts import OPTIONS,verify_delivery
    from lightio.extension import ExtensionRecipe,branch_options,bootstrap_factory,metrics_factory
    from lightio.eval_policy import evaluation_native,EVALUATION_BATCH_SIZE
    from lightio.kernel import load_kernel,strict_verifier
    from lightio.runtime_bootstrap import cub_runtime_bindings
    from lightio.taylor import TaylorCalibrator
    from lightio.recovery_loss import RecoveryLoss
    from lightio.github_source import export_checkpoint,restore_export
    from followup_iterative_v2.surgery import dense_layout
    from phaseb.native import module
    class MountedBackend(LocalBackend):
        """New mount-only adapter, with readback receipts, not a Drive API receipt."""
        fixture = False
        def get(self,name,expected_id=None):
            require_name(name)
            if expected_id is not None and expected_id != "mounted:"+name:
                raise ValueError("Mounted object identity changed")
            p=self.directory/name
            return p.read_bytes() if p.is_file() else None
        def put(self,name,data):
            require_name(name); self._active()
            target=self.directory/name
            atomic_bytes(target,data)
            ref={"file":name,"file_id":"mounted:"+name,"sha256":hashlib.sha256(data).hexdigest(),
                 "bytes":len(data),"fixture":False,"remote_verification":"mounted_drive_full_sha256_readback"}
            self.verify_ref(ref)
            return ref
        def verify_ref(self,ref):
            require_name(ref["file"])
            p=self.directory/ref["file"]
            if ref["file_id"]!="mounted:"+p.name or p.stat().st_size!=ref["bytes"] or sha(p)!=ref["sha256"]:
                raise ValueError("Mounted checkpoint bytes differ")
            return True
    # Only explicit output directories under the RQ3 pair are writable.
    cfg,_,_=cub_runtime_bindings()
    cfg={**cfg,"evaluation_batch_size":EVALUATION_BATCH_SIZE}
    hard=read(a.shard/"PROTOCOL.json")["hard40"]
    _,sets=contexts(a,False)
    ni,tr,models=(module("cub200",k) for k in ("io","train","models"))
    tr=evaluation_native(tr)
    ck=a.shard/"dense"
    done=completed(ck)
    if not done: raise RuntimeError("Dense must complete first")
    value=ni.checkpoint_read(ck/"best.pth")
    sd=value["model_state"];spec=value["model_spec"]
    def factory():
        m=models.build_from_spec(spec);m.load_state_dict(sd,strict=True);return m
    if ni.model_state_identity(sd)!=done["model_digest"]:raise ValueError("Dense model digest mismatch")
    manifest,_=contexts(a,False)
    if [x["label"] for x in manifest["classes"]] != list(range(200)):
        raise ValueError("CUB class order differs")
    classes=[x["name"] for x in manifest["classes"]]
    baseline={"class_names":classes,"restoration_DINO_commit":models.UPSTREAM_COMMIT,
              "historical_DINO_commit":models.UPSTREAM_COMMIT,"model_spec":spec,
              "sha256":done["files"]["best.pth"],"dense_source":"independent_seed","seed":PAIRS[a.pair][1]}
    source={"position":"RQ3_independent_Dense", "reference":baseline["sha256"], "pair":a.pair}
    payload={"model_state":sd,"model_digest":done["model_digest"],"layout":dense_layout(factory())}
    code=verify_delivery(a.package)
    conditions=sha(a.package/"assets/GITHUB_B0_CONDITIONS.json")
    for start,target,offset,budget in SEGMENTS:
        arm=f"TAYLOR_CEKL_TO{target}"
        target_dir=a.shard/f"b{target}"
        recipe=ExtensionRecipe("cub200","IT",target,budget,20261013,identity(source),conditions,code["code_id"],
                               start_percent=start,stream_offset=offset,tail_arm=arm)
        body={"namespace":NAMESPACE,"role":"RQ3","pair":a.pair,"target":target,"source":source,"recipe":asdict(recipe),
              "checkpoint_options":OPTIONS,"branch":branch_options(source,budget)}
        op={**body,"operational_id":identity(body)}
        local=a.cache/"segments"/op["operational_id"]
        backend=MountedBackend(target_dir,op["operational_id"])
        done_segment=completed(target_dir,op)
        if not done_segment:
            prior_raw=backend.get("OWNER.json")
            prior=json.loads(prior_raw) if prior_raw else None
            # Parent pair claim is checked before children start. An unclean claim across
            # VMs requires explicit exact prior pair token, never inferred from age.
            release=None
            if a.recovered and prior is not None:
                release={"old_runtime_confirmed_absent":True,"old_owner_identity":identity(prior),
                         "operational_id":op["operational_id"]}
            terminal=prior is not None and prior["state"]=="complete"
            if terminal:
                raise RuntimeError("Segment has a terminal owner but no valid result receipt")
            with WriterLease(local,backend,op["operational_id"],resume=prior is not None,prior_release=release) as lease:
                seal(target_dir/"OPERATIONAL_CONTRACT.json",op)
                cal=TaylorCalibrator(sets["train"],ni,200,directory=local)
                teacher=factory().to("cuda").eval()
                objective=RecoveryLoss(teacher)
                verify=strict_verifier(recipe,ni,factory)
                store.register(local,backend=backend,operational_contract=op,verifier=verify)
                bootstrap=bootstrap_factory(recipe,cfg,ni,factory,payload,source,cal.prune)
                try:
                    kernel=load_kernel(bootstrap=bootstrap,metrics=metrics_factory(hard,recipe,objective),
                                       branch_start=0,pruner=cal.prune,recovery_loss=objective)
                    result=kernel.fit_teacher(factory,sets["train"],sets["val"],local,recipe,cfg,ni,tr,lease=lease,device="cuda")
                    live=store.get_store(local)
                    last,_=live.load()
                    if result["completed_epochs"]!=budget or ni.model_state_identity(teacher.state_dict())!=done["model_digest"]:
                        raise RuntimeError("Recovery incomplete or frozen Dense modified")
                    receipt=live.finalize(state="complete")
                    selected=verify(backend.get("selected_teacher.pt",expected_id=receipt["selected_teacher"]["file_id"]))
                    rows=result["history"];val=rows[result["best"]["epoch"]]
                    exported=export_checkpoint(selected,baseline,val,recipe)
                    restored=restore_export(exported,factory,ni)
                    if ni.model_state_identity(restored.state_dict())!=selected["model_digest"]:
                        raise ValueError("Best roundtrip mismatch")
                    archive={k:last[k] for k in ("model_state","model_digest","layout")}
                    atomic_checkpoint(target_dir/"last_model.pt",archive)
                    atomic_checkpoint(target_dir/"best.pth",exported)
                    write(target_dir/"selection.json",{"selected":val,"last":rows[-1],"source":source})
                    finish(target_dir,["last_model.pt","best.pth","history.json","selection.json"],contract=op)
                    lease.finish("complete",budget)
                    del selected,restored,exported,archive,last
                except BaseException:
                    # Parent notebook controls safe re-entry. Durable checkpoint remains intact.
                    try:
                        live=store.get_store(local)
                        if live.pointer() is not None:live.finalize(state="paused")
                        lease.finish("paused",0)
                    except Exception as cleanup:
                        print("Pause receipt not written:",str(cleanup),flush=True)
                    raise
                finally:
                    store.release(local); objective.teacher=None
                    del teacher
                    gc.collect();torch.cuda.empty_cache()
        p=target_dir/"last_model.pt"
        payload=torch.load(p,map_location="cpu",weights_only=True)
        if ni.model_state_identity(payload["model_state"])!=payload["model_digest"]:
            raise ValueError("Intermediate LAST digest mismatch")
        source={"position":f"last{target}","reference":sha(p),"pair":a.pair}
        print(f"B{target} verified; next target starts from LAST",flush=True)


def kd(a):
    import torch
    from phaseb.native import module,ROOT
    from phaseb.pipeline import verify_training_complete
    from lightio.followup_common import native,native_saved
    from lightio.github_source import restore_export
    from lightio.contracts import verify_delivery
    from torch.nn.functional import cross_entropy
    cfg,pin,_=native("cub200")
    expected=(60,16,64,4.,.5,.0003,.0001)
    if tuple(cfg[k] for k in ("student_epochs","batch_size","effective_batch_size","temperature","kd_alpha","student_lr","student_weight_decay"))!=expected:
        raise ValueError("Native KD recipe differs")
    ni,tr,models=(module("cub200",k) for k in ("io","train","models"))
    _,sets=contexts(a,False)
    hard=set(read(a.shard/"PROTOCOL.json")["hard40"])
    code=verify_delivery(a.package)["code_id"]
    bests=[]
    for name in ("tiny","b70"):
        src=a.shard/name
        rec=completed(src)
        if rec is None: raise RuntimeError(f"Missing completed Teacher {name}")
        p=src/("best.pt" if name=="tiny" else "best.pth")
        value=ni.checkpoint_read(p)
        if name=="tiny":
            teacher=models.build_from_spec(value["model_spec"])
            teacher.load_state_dict(value["model_state"],strict=True)
        else:
            teacher=restore_export(value,lambda:models.build_from_spec(value["config"]["source_B0"]["model_spec"]),ni)
        digest=ni.model_state_identity(teacher.state_dict())
        if digest!=value["model_digest"]:
            raise ValueError("Teacher model digest differs")
        params=sum(x.numel() for x in teacher.parameters())
        if params!={"tiny":27973928,"b70":29111798}[name]:
            raise ValueError(f"{name} parameter target differs: {params}")
        te_ref={"sha256":rec["files"][p.name],"model_digest":digest,"params":params}
        bests.append((name,"teacher",p,te_ref))
        for seed in SEEDS:
            folder=a.shard/"students"/name/f"seed_{seed}"
            model,init,init_ref=native_saved("cub200","initial",seed)
            spec=init["model_spec"];del init
            contract={"schema_version":1,"config":cfg,"split_id":pin["split_id"],
                      "job":f"cub200/RQ3/pair_{a.pair}/{name}/seed_{seed}","seed":seed,
                      "source":{"teacher":te_ref,"student_initial":init_ref},"code_id":code}
            if not completed(folder,contract):
                rows=tr.fit(model,sets["train"],sets["val"],folder,60,seed,cfg,contract,spec,teacher=teacher,device="cuda")
                val=verify_training_complete(folder,60,contract,spec)
                if len(rows)!=60 or ni.model_state_identity(teacher.state_dict())!=digest:
                    raise ValueError("KD incomplete or Teacher changed")
                finish(folder,["best.pt","history.json"],contract=contract,model_digest=val["model_digest"],
                       selected_epoch=val["epoch"]+1)
            bests.append((name,f"seed_{seed}",folder/"best.pt",te_ref))
            del model
            gc.collect();torch.cuda.empty_cache()
        del teacher
        gc.collect();torch.cuda.empty_cache()
    # No Test is opened until all six validation-selected Student models for the pair are frozen.
    manifest,s=contexts(a,True)
    ds=s["test"]
    metrics=[]
    out=a.shard/"evaluation"
    names=[]
    for kind,job,path,ref in bests:
        value=ni.checkpoint_read(path)
        if kind=="b70" and job=="teacher":
            model=restore_export(value,lambda:models.build_from_spec(value["config"]["source_B0"]["model_spec"]),ni)
        else:
            model=models.build_from_spec(value["model_spec"])
            model.load_state_dict(value["model_state"],strict=True)
        if ni.model_state_identity(model.state_dict())!=value["model_digest"]:
            raise ValueError("Test model digest differs")
        logits,labels,ids=tr.predict(model.to("cuda").eval(),ds,8 if job=="teacher" else 16,0,"cuda")
        if len(ids)!=5794 or list(map(int,ids))!=[int(x["image_id"]) for x in manifest["test"]] or labels.tolist()!=[x["label"] for x in manifest["test"]]:
            raise ValueError("Test IDs/labels differ")
        pred=logits.argmax(1).tolist();lab=labels.tolist()
        mask=[int(y in hard) for y in lab]
        if sum(mask)!=1164:
            raise ValueError("Hard40 sample count must be 1164")
        correct=[int(y==p) for y,p in zip(lab,pred)]
        ce=cross_entropy(logits.double(),labels,reduction="none").tolist()
        name=f"{kind}_{job}.csv";names.append(name);out.mkdir(parents=True,exist_ok=True)
        target=out/name;tp=target.with_suffix(".tmp")
        with tp.open("w",newline="") as f:
            w=csv.writer(f);w.writerow(["image_id","label","prediction","correct","is_hard","CE"])
            w.writerows(zip(ids,lab,pred,correct,mask,ce))
        tp.replace(target)
        hits=sum(correct);hh=sum(x*y for x,y in zip(correct,mask))
        metrics.append({"pair":a.pair,"teacher":kind,"job":job,"overall_hits":hits,"hard_hits":hh,
                        "overall_pct":100*hits/5794,"hard_pct":100*hh/1164,"teacher_params":ref["params"],
                        "selected_checkpoint_sha256":sha(path)})
        del logits,model
        gc.collect();torch.cuda.empty_cache()
    write(out/"metrics.json",metrics)
    finish(out,names+["metrics.json"],state="complete")


def summarize(result):
    result=Path(result)
    records=[{"pair":"기존 1쌍","overall":100*(4308+4322+4313-4219-4235-4215)/(3*5794),"hard":100*(631+632+626-615-603-600)/(3*1164),"cohort":"historical"}]
    for i in PAIRS:
        p=result/f"pair_{i}"/"evaluation"
        if not completed(p):
            continue
        rows=read(p/"metrics.json")
        ds={}
        for kind in ("tiny","b70"):
            match=[x for x in rows if x["teacher"]==kind and x["job"].startswith("seed_")]
            if {x["job"] for x in match}!={f"seed_{s}" for s in SEEDS} or len(match)!=3:
                raise ValueError("Expected exactly three seed results")
            ds[kind]=[sum(x[k] for x in match)/3 for k in ("overall_pct","hard_pct")]
        records.append({"pair":f"New pair {i}","overall":ds["tiny"][0]-ds["b70"][0],
                        "hard":ds["tiny"][1]-ds["b70"][1],"cohort":"new"})
    return records


def run_child(a):
    a.inputs=a.base/"TeacherSizeKD_NoPruning/inputs"
    a.shard=a.output/f"pair_{a.pair}"
    a.cache=Path("/content/rq3_cache")/a.output.name/f"pair_{a.pair}"
    a.cache.mkdir(parents=True,exist_ok=True)
    if a.action=="setup":
        return setup(a)
    a.data=Path(read(a.cache/"DATA.json")["root"])
    if a.action=="tiny":
        return tiny(a)
    if a.action=="check_native":
        setup_native(a)
        return
    a.package=engine(a,"kd" if a.action in ("kd","check_kd") else "teacher")
    if a.action=="check_kd":
        from lightio.followup_common import native_saved
        for seed in SEEDS:
            model, ck, ref = native_saved("cub200","initial",seed)
            print("STUDENT_INITIAL_VERIFIED",seed,ref["model_digest"],flush=True)
            del model,ck
        return
    return {"dense":dense,"prune":prune,"kd":kd}[a.action](a)


def launch_pair(script, *, base, repo, output, pair, recover_token="", data=None):
    shard=output/f"pair_{pair}"
    if completed(shard/"evaluation"):
        print(f"pair {pair} already verified; skip")
        return
    shard.mkdir(parents=True,exist_ok=True)
    token=uuid.uuid4().hex
    owner=shard/"ACTIVE"
    local=Path("/content/rq3_locks");local.mkdir(exist_ok=True)
    with (local/f"{output.name}_{pair}.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        owner_json=owner/"writer.json"
        recovered=False
        if owner.is_dir():
            prior=read(owner_json)
            if not recover_token or recover_token!=prior["token"]:
                raise RuntimeError(f"pair {pair} active token={prior['token']}. 이전 런타임이 종료됐는지 확인하기 전에는 이어서 실행하지 마세요.")
            os.rename(owner,shard/f"released_{recover_token}")
            recovered=True
        owner.mkdir()
        write(owner_json,{"token":token,"host":os.uname().nodename,"pair":pair})
        print(f"PAIR {pair} writer token={token}",flush=True)
        try:
            for action in ("setup","check_native","check_kd","tiny","dense","prune","kd"):
                cmd=[sys.executable,"-u",str(script),action,"--base",str(base),"--repo",str(repo),
                     "--output",str(output),"--pair",str(pair)]
                if recovered:cmd+=["--recovered"]
                if data:cmd+=["--data",str(data)]
                if read(owner_json)["token"]!=token:raise RuntimeError("Pair ownership changed")
                subprocess.run(cmd,check=True,start_new_session=False)
        except BaseException:
            print(f"PAIR {pair} interrupted; verify old job stopped before recovery. token={token}",flush=True)
            raise
        else:
            if read(owner_json)["token"]==token:
                os.rename(owner,shard/f"released_{token}")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["setup","check_native","check_kd","tiny","dense","prune","kd"])
    for opt in ("base","repo","output","data"):
        p.add_argument("--"+opt,type=Path,required=opt!="data")
    p.add_argument("--pair",type=int,choices=PAIRS,required=True)
    p.add_argument("--recovered",action="store_true")
    run_child(p.parse_args())
