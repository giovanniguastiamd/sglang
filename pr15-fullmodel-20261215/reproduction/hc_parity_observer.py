"""Own graph-updated HC inputs/outputs for a separate numerical probe only."""
import hashlib
import importlib.util
import sys
from pathlib import Path
import torch

class HCParityObserver:
    def __init__(self,context,output,state):
        path=Path('/work/checkouts/A/python/sglang/kernels/ops/gemm/hc_fused_flydsl.py')
        spec=importlib.util.spec_from_file_location('pr15_pristine_hc',path)
        self.baseline=importlib.util.module_from_spec(spec)
        sys.modules[spec.name]=self.baseline
        spec.loader.exec_module(self.baseline)
        self.context,self.output,self.state=context,output,state
        self.current=None
        self.graphs={}
        self.eager=[]
        state['hc_same_input_checks']=[]
        state['hc_same_input_scope']='Candidate outputs returned to full model. Owned GPU input/output clones in probe graphs only; pristine main HC checked after replay, outside all performance processes.'

    def begin_capture(self,size):
        self.current={'bucket':size,'sites':[]}

    def end_capture(self):
        if self.current is not None:
            self.graphs[self.current['bucket']]=self.current['sites']
            self.current=None

    def active(self):
        capturing=torch.cuda.is_current_stream_capturing()
        eager=self.context['purpose']=='measured' and self.context['phase']=='prefill'
        return capturing,eager

    def observe(self,kind,inputs,outputs,weights=None):
        capturing,eager=self.active()
        if not capturing and not eager:return
        row={'kind':kind,'inputs':[x.detach().clone() if isinstance(x,torch.Tensor) else x for x in inputs],
             'outputs':[x.detach().clone() if isinstance(x,torch.Tensor) else x for x in outputs],
             'weights':weights,'rows':int(inputs[0].shape[0]),'width':int(inputs[0].shape[1])}
        if capturing:
            if self.current is not None:self.current['sites'].append(row)
        else:self.eager.append(row)

    def check_case(self,batch_size,forwards):
        torch.cuda.synchronize()
        decodes=[r for r in forwards if r['batch_size']==batch_size and r['is_decode']]
        assert decodes and all(r['used_graph'] for r in decodes)
        buckets={r['replay_bucket'] for r in decodes}
        assert len(buckets)==1
        bucket=next(iter(buckets))
        sites=self.eager+list(self.graphs[bucket])
        self.eager=[]
        assert sites,'No owned HC observations for the replayed graph'
        for index,row in enumerate(sites):
            inputs=row['inputs']
            if row['kind']=='mix':
                reference=self.baseline.hc_fused_mix(inputs[0],row['weights'],inputs[1])
            else:
                reference=self.baseline.hc_apply_inject(*inputs)
            torch.cuda.synchronize()
            same=len(reference)==len(row['outputs'])
            hashes=[]
            for a,b in zip(reference,row['outputs']):
                if a is None or b is None:
                    same=same and a is b
                    continue
                same=same and a.shape==b.shape and a.dtype==b.dtype and bool(torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8)))
                hashes.append(hashlib.sha256(b.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
            check={'batch_size':batch_size,'replay_bucket':bucket,'site':index,
                   'kind':row['kind'],'rows':row['rows'],'width':row['width'],
                   'provided_sumsq':inputs[1] is not None if row['kind']=='mix' else None,
                   'equal_bytes':same,'candidate_output_sha256':hashes}
            self.state['hc_same_input_checks'].append(check)
            if not same:
                torch.save({'inputs':inputs,'actual':row['outputs'],'reference':reference},self.output/'hc-parity-failure.pt')
                raise ValueError('Candidate HC differs on identical model input: '+str(check))
