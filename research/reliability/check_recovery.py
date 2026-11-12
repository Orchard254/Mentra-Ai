"""Fresh-process native restoration/prediction verification; no optimizer."""
import argparse
import json
from pathlib import Path

import torch

from mentra.artifacts.checkpoints import load_checkpoint,model_from_checkpoint,verify_checkpoint_recovery


@torch.no_grad()
def predictions(model, prompts):
    result={}
    model.eval()
    for prompt in prompts:
        tokens=torch.tensor([list(prompt.encode())],dtype=torch.long)
        response=[];stopped=False
        for _ in range(5):
            logits,_=model(tokens)
            value=int(logits[0,-1].argmax())
            if value==10:
                stopped=True;break
            response.append(value)
            tokens=torch.cat((tokens,torch.tensor([[value]])),dim=1)
        result[prompt]={'response_bytes':response,'terminated':stopped}
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True);p.add_argument('--reference',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();reference=json.loads(Path(args.reference).read_text());torch.set_num_threads(2)
    checked=verify_checkpoint_recovery(args.checkpoint,reference['file_sha256'],reference['weights_sha256'])
    model=model_from_checkpoint(load_checkpoint(args.checkpoint),torch.device('cpu'))
    actual=predictions(model,list(reference['predictions']))
    if actual!=reference['predictions']:raise RuntimeError('restored predictions differ')
    checked.update(predictions_equal=True,prediction_count=len(actual),fresh_process=True,
                   provider_download='fresh materialization to separate directory',accuracy_claim=False)
    Path(args.output).write_text(json.dumps(checked,indent=2)+'\n')
    print(json.dumps(checked))
