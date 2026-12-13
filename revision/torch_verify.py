"""Cross-check NumPy-trained flow weights with an independent PyTorch CPU replay."""
import argparse
import ast
import gzip
import json
from pathlib import Path
import struct
from zipfile import ZipFile

def prepare(root,inputs):
    import numpy as np
    from learned_proposals import sample
    with gzip.open(inputs,"wt",encoding="utf-8") as f:
        for file in sorted((root/"learned-proposals").glob("model-*.npz")):
            seed=int(file.stem.split("-")[1])
            x,latents,y,_=sample(600,"id",1000*seed+3,True)
            data=np.concatenate((x,np.zeros_like(latents),np.zeros((len(x),1),np.float32),
                                 np.ones((len(x),1),np.float32)),axis=1)
            with np.load(file) as archive:
                weights=[archive[f"arr_{i}"] for i in range(len(archive.files))]
            out=data
            for i in range(0,len(weights),2):
                a,b=weights[i:i+2];out=out@a+b
                if i<len(weights)-2:out=out/(1+np.exp(-np.clip(out,-70,70)))
            f.write(json.dumps([seed,data.tolist(),y.tolist(),out[:,-7:].tolist()])+"\n")

def tensors(file,torch):
    result=[]
    with ZipFile(file) as z:
        for i in range(len(z.namelist())):
            raw=z.read(f"arr_{i}.npy")
            assert raw[:8]==b"\x93NUMPY\x01\x00"
            length=struct.unpack_from("<H",raw,8)[0]
            spec=ast.literal_eval(raw[10:10+length].decode("latin1"))
            assert not spec["fortran_order"] and spec["descr"] in ("<f4","<f8")
            dt=torch.float32 if spec["descr"]=="<f4" else torch.float64
            result.append(torch.frombuffer(bytearray(raw[10+length:]),dtype=dt)
                          .reshape(spec["shape"]).float().clone())
    return result

def verify(root,inputs):
    import torch
    from torch import nn
    torch.set_num_threads(3)
    torch.manual_seed(651)
    x=torch.rand((24,6)); y=(x @ torch.tensor([1.,-.5,.6,.4,-.7,.3])).unsqueeze(1)
    weight=torch.zeros((6,1),requires_grad=True)
    initial=float((x@weight-y).square().mean().detach())
    for _ in range(160):
        if weight.grad is not None:weight.grad.zero_()
        loss=(x@weight-y).square().mean()
        loss.backward()
        with torch.no_grad():weight.add_(weight.grad,alpha=-.15)
    final=float((x@weight-y).square().mean().detach())
    assert final<initial/10
    out=[]
    with gzip.open(inputs,"rt",encoding="utf-8") as f:
        for line in f:
            seed,data,target,expected=json.loads(line)
            arrays=tensors(root/"learned-proposals"/f"model-{seed}.npz",torch)
            layers=[]
            for i in range(0,len(arrays),2):
                w,b=arrays[i:i+2]
                layer=nn.Linear(w.shape[0],w.shape[1])
                with torch.no_grad():
                    layer.weight.copy_(w.T);layer.bias.copy_(b)
                layers.append(layer)
                if i<len(arrays)-2: layers.append(nn.SiLU())
            net=nn.Sequential(*layers).eval()
            with torch.inference_mode(): got=net(torch.tensor(data,dtype=torch.float32))[:,-7:]
            expected=torch.tensor(expected,dtype=torch.float32)
            err=float((got-expected).abs().max())
            assert torch.allclose(got,expected,atol=2e-5,rtol=2e-5),err
            acc=float((got.argmax(-1)==torch.tensor(target)).float().mean())
            out.append(dict(seed=seed,accuracy=acc,max_abs_logit_difference=err))
            if seed==107:torch.save(net.state_dict(),root/"learned-proposals"/"verified-model-107.pt")
    assert len(out)==20
    data=dict(torch_version=str(torch.__version__),cuda_available=torch.cuda.is_available(),
              autograd_start_mse=initial,autograd_end_mse=final,replayed=out)
    (root/"PyTorch_Verification.json").write_text(json.dumps(data,indent=2),encoding="utf-8")
    print("Verified PyTorch CPU autograd and",len(out),"trained checkpoints:",str(torch.__version__))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("prepare","verify"))
    p.add_argument("--root",type=Path,default=Path(__file__).resolve().parent)
    p.add_argument("--inputs",type=Path,required=True)
    a=p.parse_args()
    (prepare if a.phase=="prepare" else verify)(a.root,a.inputs)
