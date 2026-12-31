"""Batched execution of the existing TTS weights, with masked variable lengths.

The layer shapes are unchanged. BatchNorm now sees actual microbatches rather
than one utterance at a time; this numerical change is recorded by lab_run.py.
"""
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence,pad_packed_sequence,pad_sequence


def mask(lengths,steps):
    return torch.arange(steps,device=lengths.device)[None,:]<lengths[:,None]


def masked_conv(stack,sequence,lengths):
    original_steps=sequence.shape[1]
    # Match the original ConvStack's special handling for one-token sequences.
    if bool((lengths==1).any()):
        if sequence.shape[1]<2:sequence=F.pad(sequence,(0,0,0,1))
        one=lengths==1
        second=torch.where(one[:,None],sequence[:,0],sequence[:,1])
        sequence=torch.cat((sequence[:,:1],second[:,None],sequence[:,2:]),dim=1)
    conv_lengths=lengths.clamp_min(2)
    active=mask(conv_lengths,sequence.shape[1])[:,None,:]
    x=sequence.transpose(1,2)*active
    for layer in stack.layers:
        if isinstance(layer,nn.BatchNorm1d) and layer.training:
            # Exclude padding from both normalization and running statistics.
            work=x.float();count=active.sum().clamp_min(1)
            mean=(work*active).sum((0,2))/count
            variance=((work-mean[None,:,None]).square()*active).sum((0,2))/count
            if layer.track_running_stats:
                with torch.no_grad():
                    layer.num_batches_tracked.add_(1)
                    momentum=layer.momentum if layer.momentum is not None else 1/float(layer.num_batches_tracked)
                    correction=count/(count-1).clamp_min(1)
                    layer.running_mean.lerp_(mean.detach(),momentum)
                    layer.running_var.lerp_((variance*correction).detach(),momentum)
            work=(work-mean[None,:,None])*torch.rsqrt(variance[None,:,None]+layer.eps)
            if layer.affine:work=work*layer.weight[None,:,None]+layer.bias[None,:,None]
            x=work.to(x.dtype)
        else:x=layer(x)
        x=x*active
    return x.transpose(1,2)[:,:original_steps]*mask(lengths,original_steps)[:,:,None]


def synthesis_block(block,sequence,lengths):
    x=masked_conv(block.conv,sequence,lengths)
    # Replicate each row's final VALID frame before width-2 max pooling.
    positions=torch.arange(x.shape[1]+1,device=x.device)[None,:]
    indices=torch.minimum(positions,(lengths-1)[:,None])
    padded=x.gather(1,indices[:,:,None].expand(-1,-1,x.shape[-1]))
    x=F.max_pool1d(padded.transpose(1,2),2,stride=1).transpose(1,2)
    x=block.highways(x)*mask(lengths,x.shape[1])[:,:,None]
    packed=pack_padded_sequence(x,lengths.cpu(),batch_first=True,enforce_sorted=False)
    output,_=block.rnn(packed)
    return pad_packed_sequence(output,batch_first=True,total_length=x.shape[1])[0]


def forward_batch(model,phones,voice,target,phone_lengths,mel_lengths):
    encoded=synthesis_block(model.encoder,model.pre(model.embedding(phones)),phone_lengths)
    memory=model.memory(torch.cat((encoded,voice[:,None,:].expand(-1,encoded.shape[1],-1)),dim=-1))
    b,p,_=memory.shape
    active=mask(phone_lengths,p)
    hidden=memory.new_zeros(b,model.first.hidden_size)
    first=(hidden,hidden);second=(hidden,hidden)
    weights=total=memory.new_zeros(b,p)
    # Teacher-forced feedback is known in advance: one GPU operation, rather
    # than hundreds of tiny Prenet calls inside the autoregressive loop.
    previous=model.mel_pre(F.pad(target[:,:-1],(0,0,1,0)))
    frames=[];stops=[]
    def decode_chunk(memory,feedback,first_h,first_c,second_h,second_c,weights,total):
        first=(first_h,first_c);second=(second_h,second_c)
        chunk_frames=[];chunk_stops=[]
        for t in range(feedback.shape[1]):
            query=model.query(torch.cat((second[0],feedback[:,t]),dim=-1))
            location=model.location(torch.stack((weights,total),dim=1)).transpose(1,2)
            energy=model.score((memory+query[:,None,:]+location).tanh()).squeeze(-1)
            weights=energy.masked_fill(~active,float('-inf')).softmax(-1)
            total=total+weights
            context=torch.bmm(weights[:,None,:],memory).squeeze(1)
            first=model.first(torch.cat((context,feedback[:,t]),dim=-1),first)
            second=model.second(first[0],second)
            chunk_frames.append(model.mel(second[0]));chunk_stops.append(model.stop(second[0]).squeeze(-1))
        return (torch.stack(chunk_frames,1),torch.stack(chunk_stops,1),*first,*second,weights,total)
    checkpoint_frames=getattr(model,'decoder_checkpoint_frames',0)
    chunk_size=checkpoint_frames or target.shape[1]
    for start in range(0,target.shape[1],chunk_size):
        inputs=(memory,previous[:,start:start+chunk_size],*first,*second,weights,total)
        if checkpoint_frames and model.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint
            output=checkpoint(decode_chunk,*inputs,use_reentrant=False)
        else:output=decode_chunk(*inputs)
        chunk_frames,chunk_stops,first_h,first_c,second_h,second_c,weights,total=output
        first=(first_h,first_c);second=(second_h,second_c)
        frames.append(chunk_frames);stops.append(chunk_stops)
    raw=torch.cat(frames,dim=1)
    post=raw+model.residual(synthesis_block(model.post,raw,mel_lengths))
    return raw,post,torch.cat(stops,dim=1)


def collate(items):
    phones,voices,mels=zip(*items)
    device=phones[0].device
    return (pad_sequence(phones,batch_first=True),torch.stack(voices),
            pad_sequence(mels,batch_first=True),
            torch.tensor([len(x) for x in phones],device=device),
            torch.tensor([len(x) for x in mels],device=device))


def loss(model,items,stop_weight=1.0):
    phones,voice,target,phone_lengths,mel_lengths=collate(items)
    raw,post,stops=forward_batch(model,phones,voice,target,phone_lengths,mel_lengths)
    valid=mask(mel_lengths,target.shape[1])
    rec=((raw.float()-target).square()+(post.float()-target).square()).mean(-1)
    rec=(rec*valid).sum(-1)/mel_lengths
    gold=torch.zeros_like(stops)
    gold[torch.arange(len(items),device=stops.device),mel_lengths-1]=1
    stop=F.binary_cross_entropy_with_logits(stops.float(),gold.float(),reduction='none')
    stop=(stop*valid).sum(-1)/mel_lengths
    return (rec+stop_weight*stop).mean()


def freeze_for_input_gradients(model):
    """Keep BN/Dropout in eval while retaining cuDNN RNN backward buffers.

The two GRUs have zero internal dropout. Setting ONLY their training flag
does not enable any stochastic layer; all parameters remain frozen.
"""
    model.eval().requires_grad_(False)
    for layer in model.modules():
        if isinstance(layer,nn.RNNBase):
            if layer.dropout!=0:raise ValueError('Cannot use this optimization with RNN internal dropout')
            layer.train(True)
    return model
