"""EOS-separated document packing; finite heldout windows and full circular training windows."""
from __future__ import annotations

import torch

from ..tokenization.bpe import digest
from .documents import Windows


class Packed:
    def __init__(self, documents, tokenizer, length):
        if not documents or length<2: raise ValueError('packing requires documents and context >=2')
        self.stream=[1]
        for d in documents:self.stream.extend([*tokenizer.encode(d['text']),2])
        self.token_count=len(self.stream)-1
        self.length=length
        self.source_sha256=digest(sorted((d['id'],d['sha256']) for d in documents))

    def evaluation(self):
        rows=[];labels=[]
        for start in range(0,len(self.stream)-1,self.length):
            part=self.stream[start:start+self.length+1];x,y=part[:-1],part[1:]
            rows.append(x+[0]*(self.length-len(x)));labels.append(y+[0]*(self.length-len(y)))
        return Windows(torch.tensor(rows),torch.tensor(labels),(),self.source_sha256)

    def sample(self, batch_size, rng, labels=None):
        """Uniform circular chunks of TRAIN text; exactly batch_size rows and a masked label budget."""
        offsets=torch.randint(self.token_count,(batch_size,),generator=rng).tolist()
        # Circular wrap is separated by EOS already; BOS only starts the finite evaluation stream.
        corpus=self.stream[1:]
        rows=[];targets=[]
        budget=batch_size*self.length if labels is None else labels
        if not 0<budget<=batch_size*self.length: raise ValueError('invalid packed label quota')
        for offset in offsets:
            sequence=[corpus[(offset+j)%len(corpus)] for j in range(self.length+1)]
            count=min(self.length,budget);budget-=count
            rows.append(sequence[:-1]);targets.append(sequence[1:count+1]+[0]*(self.length-count))
        return torch.tensor(rows,dtype=torch.long),torch.tensor(targets,dtype=torch.long)
