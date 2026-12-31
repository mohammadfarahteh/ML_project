"""Explicit architecture profiles and reference-[27]-based acoustic adapter."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence, pad_packed_sequence
import core as C
import fast_tts as B


class Acoustic(nn.Module):
    def __init__(self, source=None, config=None):
        super().__init__()
        from transformers import Wav2Vec2Model, Wav2Vec2Config
        self.net = (Wav2Vec2Model(Wav2Vec2Config.from_dict(config)) if config is not None
                    else Wav2Vec2Model.from_pretrained(source))
        if self.net.config.hidden_size != 768:
            raise ValueError('The paper requires base wav2vec with 768-dimensional outputs')
        self.head = nn.Sequential(nn.Linear(768,384),nn.LeakyReLU(),
                                  nn.Linear(384,384),nn.LeakyReLU(),nn.Linear(384,42))
        self.net.feature_extractor._freeze_parameters()

    def features(self, waves):
        # The pinned SpeechBrain wrapper normalizes the entire output tensor.
        # Keep this explicit: changing actual microbatch changes these statistics.
        result = self.net(waves).last_hidden_state
        return F.layer_norm(result, result.shape)

    def forward(self, waves):
        return self.head(self.features(waves))


class Detector(C.Detector):
    def __init__(self, width=512, profile='table'):
        if profile not in {'table','prose'}:raise ValueError(profile)
        super().__init__(768,width,1 if profile=='table' else 2)
        self.profile = profile
        if profile=='prose':
            self.txt_conv = C.ConvStack(width,width,5)
            self.post = C.ConvStack(width,width,5)
            self.post_pre = C.make_prenet(width,2*width,width)
        else:
            self.post_pre = nn.Identity()

    def forward(self, acoustic_features, sentence):
        speech,_ = self.audio_rnn(self.audio_pre(self.project(acoustic_features)))
        text,_ = self.txt_rnn(self.txt_conv(self.txt_pre(self.chars(sentence))))
        energies = self.score((self.query(speech)[:,None]+self.key(text)[None]).tanh()).squeeze(-1)
        decoded,_ = self.decoder(torch.cat((speech,energies.softmax(-1)@text),-1))
        post,_ = self.post_rnn(self.post(self.post_pre(decoded)))
        return self.phones(post)


def packed_rnn(rnn, inputs, lengths):
    packed=pack_padded_sequence(inputs,lengths.cpu(),batch_first=True,enforce_sorted=False)
    encoded,_=rnn(packed)
    return pad_packed_sequence(encoded,batch_first=True,total_length=inputs.shape[1])[0]


def detector_batch(model, audio, texts):
    lengths=torch.tensor([len(x) for x in audio],device=audio[0].device)
    text_lengths=torch.tensor([len(x) for x in texts],device=audio[0].device)
    speech=packed_rnn(model.audio_rnn,model.audio_pre(model.project(pad_sequence(audio,batch_first=True))),lengths)
    text=model.txt_pre(model.chars(pad_sequence(texts,batch_first=True)))
    text=packed_rnn(model.txt_rnn,B.masked_conv(model.txt_conv,text,text_lengths),text_lengths)
    keys=model.key(text)
    contexts=[]
    for start in range(0,speech.shape[1],64):
        energy=model.score((model.query(speech[:,start:start+64])[:,:,None]+keys[:,None]).tanh()).squeeze(-1)
        energy=energy.masked_fill(~B.mask(text_lengths,text.shape[1])[:,None],float('-inf'))
        contexts.append(energy.softmax(-1)@text)
    decoded=packed_rnn(model.decoder,torch.cat((speech,torch.cat(contexts,1)),-1),lengths)
    post=B.masked_conv(model.post,model.post_pre(decoded),lengths)
    output=model.phones(packed_rnn(model.post_rnn,post,lengths))
    return [output[i,:n] for i,n in enumerate(lengths.tolist())]
