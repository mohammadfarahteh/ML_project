"""Model/data components reconstructed from the supplied pipeline. See README for fidelity limits."""
import argparse
import io
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import wavfile
from scipy.signal import resample_poly
from torch import nn

PHONEME_SET = ("_ aa ae ah ao aw ay b ch d dh eh er ey f g hh ih iy jh k l m n ng "
               "ow oy p r s sh t th uh uw v w y z zh sil err").split()
TEXT_SYMBOLS = " abcdefghijklmnopqrstuvwxyz'-,.?!"
TEST_SPEAKERS = {"NJS", "TXHC", "SVBI", "YKWK", "ZHAA", "HQTV"}
ALL_SPEAKERS = set("ABA ASI BWC EBVS ERMS HJK HKK HQTV LXC MBMPS NCC NJS PNV RRBI SKA SVBI THV TLV TNI TXHC YBAA YDCK YKWK ZHAA".split())
PHONEME_ALIASES = dict(ax="ah", axr="er", ix="ih", ux="uw", dx="t", el="l", em="m",
                       en="n", nx="n", eng="ng", hv="hh", **{"ax-h": "ah"})
for raw_label in ("", "h#", "pau", "epi", "sp", "spn", "pcl", "tcl", "kcl", "bcl", "dcl", "gcl"):
    PHONEME_ALIASES[raw_label] = "sil"


def normalize_phoneme(raw_label):
    raw_label = re.sub(r"[0-9*\s]", "", raw_label.lower())
    raw_label = PHONEME_ALIASES.get(raw_label, raw_label)
    return raw_label if raw_label in PHONEME_SET[1:] else "err"


def encode_text(sentence):
    return torch.tensor([TEXT_SYMBOLS.find(symbol) + 2 for symbol in sentence.strip().lower()] or [1])


@dataclass
class Utterance:
    archive_path: Path
    wav_name: str
    speaker_id: str
    prompt_id: str
    sentence: str
    canonical: list
    spoken: list
    canonical_aligned: list = None
    spoken_aligned: list = None


@lru_cache(maxsize=32)
def open_archive(zip_path):
    return ZipFile(zip_path)


def load_timit_samples(zip_path, demo_mode=False):
    zip_handle = open_archive(zip_path)
    entry_names = sorted(entry for entry in zip_handle.namelist() if entry.endswith(".PHN"))
    if demo_mode:
        speaker_dirs = sorted({entry.rsplit("/", 1)[0] for entry in entry_names})
        entry_names = [next(entry for entry in entry_names if entry.startswith(speaker_dir + "/") and "/SX" in entry)
                       for speaker_dir in speaker_dirs[:4]]
    samples = []
    for entry_name in entry_names:
        base_name = entry_name[:-4]
        phoneme_seq = [normalize_phoneme(text_line.split()[-1]) for text_line in zip_handle.read(entry_name).decode().splitlines()
                       if text_line.split() and text_line.split()[-1] != "q"]
        sentence = zip_handle.read(base_name + ".TXT").decode().split(maxsplit=2)[2].strip()
        speaker_id, prompt_id = base_name.split("/")[-2:]
        samples.append(Utterance(zip_path, base_name + ".WAV.wav", speaker_id, prompt_id, sentence, phoneme_seq, phoneme_seq))
    return samples


def parse_textgrid_phonemes(grid_text, keep_alignment=False):
    tier_text = next((section for section in re.split(r"item\s*\[\d+\]\s*:", grid_text)
                      if re.search(r'name\s*=\s*"phones"', section, re.I)), None)
    if tier_text is None:
        raise ValueError("Missing phones teir")
    canonical, spoken = [], []
    for raw_label in re.findall(r'^\s*text\s*=\s*"([^"]*)"', tier_text, re.M):
        fields = [piece.strip().lower() for piece in raw_label.split(",")]
        if len(fields) == 1:
            canonical.append(normalize_phoneme(raw_label))
            spoken.append(normalize_phoneme(raw_label))
        else:
            expected_label, spoken_label, edit_type = fields[:3]
            if edit_type not in {"s", "a", "d"}:
                raise ValueError(f"Unknown annotation {raw_label!r}")
            if edit_type != "a" or keep_alignment:
                canonical.append(normalize_phoneme(expected_label))
            if edit_type != "d" or keep_alignment:
                spoken.append(normalize_phoneme(spoken_label))
    if not canonical or not spoken:
        raise ValueError("Empty phone teir")
    return canonical, spoken


def load_arctic_samples(root_dir):
    samples = []
    for zip_path in sorted(root_dir.glob("*.zip")):
        speaker_id = zip_path.stem.upper()
        if speaker_id not in ALL_SPEAKERS:
            continue
        zip_handle = open_archive(zip_path)
        entry_lookup = {entry.lower(): entry for entry in zip_handle.namelist() if "__MACOSX" not in entry}
        for entry_name in entry_lookup:
            if not re.search(r"(?:^|/)annotation/[^/]+\.textgrid$", entry_name):
                continue
            parent_prefix, _, base_file = entry_name.rpartition("annotation/")
            prompt_id = base_file.split(".")[0]
            canonical, spoken = parse_textgrid_phonemes(zip_handle.read(entry_lookup[entry_name]).decode("utf-8-sig"))
            can_aligned, spoken_aligned = parse_textgrid_phonemes(zip_handle.read(entry_lookup[entry_name]).decode("utf-8-sig"), True)
            sentence = zip_handle.read(entry_lookup[f"{parent_prefix}transcript/{prompt_id}.txt"]).decode("utf-8-sig").strip()
            samples.append(Utterance(zip_path, entry_lookup[f"{parent_prefix}wav/{prompt_id}.wav"], speaker_id,
                                     prompt_id, sentence, canonical, spoken, can_aligned, spoken_aligned))
    return samples


def partition_arctic(samples, split_mode):
    prompts_by_speaker = defaultdict(set)
    phoneme_counts = defaultdict(Counter)
    for sample in samples:
        prompts_by_speaker[sample.speaker_id].add(sample.prompt_id)
        phoneme_counts[sample.prompt_id].update(sample.canonical)
    if len(prompts_by_speaker) != 24 or not TEST_SPEAKERS <= prompts_by_speaker.keys():
        raise ValueError("Expected the 24 L2-ARCTIC spkr ZIPs, including all six test spkrs")
    shared_prompts = set.intersection(*prompts_by_speaker.values())
    if len(shared_prompts) < 30:
        raise ValueError("Need 30 common annotated prompts for entropy selection")

    def shannon_entropy(histogram):
        total_count = histogram.total()
        return -sum(count / total_count * math.log(count / total_count) for count in histogram.values())

    chosen_prompts, running_counts = [], Counter()
    for _ in range(30):
        best_prompt = max(sorted(shared_prompts), key=lambda candidate: shannon_entropy(running_counts + phoneme_counts[candidate]))
        running_counts.update(phoneme_counts[best_prompt])
        shared_prompts.remove(best_prompt)
        chosen_prompts.append(best_prompt)
    validation_prompts, test_prompts = set(chosen_prompts[1::3]), set(chosen_prompts[2::3])
    blocked_prompts = validation_prompts | test_prompts if split_mode == "unseen" else validation_prompts
    training_samples = [entry for entry in samples if entry.speaker_id not in TEST_SPEAKERS and entry.prompt_id not in blocked_prompts]
    heldout_samples = [entry for entry in samples if entry.speaker_id in TEST_SPEAKERS]
    return training_samples, [entry for entry in heldout_samples if entry.prompt_id in validation_prompts], [entry for entry in heldout_samples if entry.prompt_id in test_prompts]


def decode_waveform(raw_bytes):
    sample_rate, signal_array = wavfile.read(io.BytesIO(raw_bytes))
    if signal_array.dtype == np.uint8:
        signal_array = (signal_array.astype(np.float32) - 128) / 128
    elif np.issubdtype(signal_array.dtype, np.integer):
        signal_array = signal_array.astype(np.float32) / float(-np.iinfo(signal_array.dtype).min)
    if signal_array.ndim == 2:
        signal_array = signal_array.mean(axis=1)
    if sample_rate != 16000:
        common_divisor = math.gcd(sample_rate, 16000)
        signal_array = resample_poly(signal_array, 16000 // common_divisor, sample_rate // common_divisor)
    if len(signal_array) < 400 or not np.isfinite(signal_array).all():
        raise ValueError("Expected at least 25 ms of finite audio")
    return torch.tensor(signal_array, dtype=torch.float32)


def load_waveform(sample):
    return decode_waveform(open_archive(sample.archive_path).read(sample.wav_name))


@lru_cache
def build_mel_filters(mel_bins, fft_size, min_freq, max_freq):
    def hz_to_mel(freq_hz):
        return freq_hz / (200 / 3) if freq_hz < 1000 else 15 + math.log(freq_hz / 1000) * 27 / math.log(6.4)
    mel_points = np.linspace(hz_to_mel(min_freq), hz_to_mel(max_freq), mel_bins + 2)
    freq_hz = np.where(mel_points < 15, mel_points * (200 / 3), 1000 * 6.4 ** ((mel_points - 15) / 27))
    fft_freqs = np.linspace(0, 8000, fft_size // 2 + 1)
    up_slope = (fft_freqs - freq_hz[:-2, None]) / np.diff(freq_hz)[:-1, None]
    down_slope = (freq_hz[2:, None] - fft_freqs) / np.diff(freq_hz)[1:, None]
    filter_weights = np.maximum(0, np.minimum(up_slope, down_slope)) * (2 / (freq_hz[2:] - freq_hz[:-2]))[:, None]
    return torch.tensor(filter_weights, dtype=torch.float32)


def compute_mel_spectrogram(waveform, mel_bins):
    for_speaker = mel_bins == 40
    fft_size, hop_size, min_freq, max_freq = (400, 160, 0, 8000) if for_speaker else (800, 200, 55, 7600)
    if not for_speaker:
        waveform = torch.cat([waveform[:1], waveform[1:] - 0.97 * waveform[:-1]])
    magnitudes = torch.stft(waveform, fft_size, hop_size, window=torch.hann_window(fft_size),
                            return_complex=True, pad_mode="constant").abs()
    filterbank = build_mel_filters(mel_bins, fft_size, min_freq, max_freq)
    if for_speaker:
        return (filterbank @ magnitudes.square()).T
    decibels = 20 * (filterbank @ magnitudes).clamp_min(1e-5).log10() - 20
    return ((decibels + 100) * 0.08 - 4).clamp(-4, 4).T


class SpeakerEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(40, 256, 3, batch_first=True)
        self.linear = nn.Linear(256, 256)

    def forward(self, mel_input):
        window_count = max(1, math.ceil((len(mel_input) - 160) / 80) + 1)
        mel_input = F.pad(mel_input, (0, 0, 0, 160 + 80 * (window_count - 1) - len(mel_input)))
        segments = mel_input.unfold(0, 160, 80).transpose(1, 2)
        _, (final_hidden, _) = self.lstm(segments)
        embeddings = F.normalize(self.linear(final_hidden[-1]).relu(), dim=-1)
        return F.normalize(embeddings.mean(0), dim=0)


class AcousticEncoder(nn.Module):
    def __init__(self, demo_mode, net_config=None, source=None, local_only=False):
        super().__init__()
        self.demo_mode = demo_mode
        if demo_mode:
            self.conv = nn.Conv1d(1, 32, 400, stride=320)
            self.contxt = nn.TransformerEncoderLayer(32, 4, 64, batch_first=True)
            self.feature_dim = 32
        else:
            from transformers import Wav2Vec2Config, Wav2Vec2Model
            if net_config is not None:
                self.net = Wav2Vec2Model(Wav2Vec2Config.from_dict(net_config))
            elif source:
                self.net = Wav2Vec2Model.from_pretrained(source, local_files_only=local_only)
            else:
                raise ValueError("Supply an explicit pretrained wav2vec checkpoint with --acoustic-source. No substitute is selected automatically.")
            self.feature_dim = self.net.config.hidden_size
            if self.feature_dim != 768:
                raise ValueError("Use a base wav2vec 2.0 checkpoint with 768 hidden units")
        self.phone_head = nn.Linear(self.feature_dim, len(PHONEME_SET))

    def forward(self, waveform):
        waveform = F.layer_norm(waveform, waveform.shape)[None, :]
        if self.demo_mode:
            return self.contxt(self.conv(waveform[:, None]).transpose(1, 2))[0]
        return self.net(waveform).last_hidden_state[0]


def make_prenet(in_dim, mid_dim, out_dim):
    return nn.Sequential(nn.Linear(in_dim, mid_dim), nn.ReLU(), nn.Dropout(0.5),
                         nn.Linear(mid_dim, out_dim), nn.ReLU(), nn.Dropout(0.5))


class ConvStack(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers):
        super().__init__()
        layer_list = []
        for idx in range(num_layers):
            layer_list.extend([nn.Conv1d(in_dim if idx == 0 else hidden_dim, hidden_dim, 5, padding=2),
                               nn.BatchNorm1d(hidden_dim), nn.ReLU()])
        self.layers = nn.Sequential(*layer_list)

    def forward(self, sequence):
        hidden_seq = sequence.T.unsqueeze(0)
        if len(sequence) == 1:
            hidden_seq = F.pad(hidden_seq, (0, 1), mode="replicate")
        return self.layers(hidden_seq)[0].T[:len(sequence)]


class Detector(nn.Module):
    def __init__(self, feature_dim, hidden_dim, audio_layers=1):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(feature_dim, 512), nn.Linear(512, 300))
        self.audio_pre = make_prenet(300, hidden_dim, hidden_dim)
        self.audio_rnn = nn.GRU(hidden_dim, hidden_dim // 2, audio_layers, bidirectional=True)
        self.chars = nn.Embedding(64, 2 * hidden_dim)
        self.txt_pre = make_prenet(2 * hidden_dim, 2 * hidden_dim, hidden_dim)
        self.txt_conv = ConvStack(hidden_dim, hidden_dim, 3)
        self.txt_rnn = nn.LSTM(hidden_dim, hidden_dim, bidirectional=True)
        self.key = nn.Linear(2 * hidden_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, hidden_dim)
        self.score = nn.Linear(hidden_dim, 1)
        self.decoder = nn.GRU(3 * hidden_dim, hidden_dim)
        self.post = ConvStack(hidden_dim, hidden_dim, 3)
        self.post_rnn = nn.LSTM(hidden_dim, hidden_dim, bidirectional=True)
        self.phones = nn.Linear(2 * hidden_dim, len(PHONEME_SET))

    def forward(self, acoustic_features, sentence):
        speech_states, _ = self.audio_rnn(self.audio_pre(self.project(acoustic_features)))
        char_embeds = self.txt_pre(self.chars(sentence))
        text_memory, _ = self.txt_rnn(self.txt_conv(char_embeds))
        attn_energy = self.query(speech_states)[:, None] + self.key(text_memory)[None, :]
        attn_weights = self.score(attn_energy.tanh()).squeeze(-1).softmax(-1)
        decoder_states, _ = self.decoder(torch.cat([speech_states, attn_weights @ text_memory], dim=-1))
        post_states, _ = self.post_rnn(self.post(decoder_states))
        return self.phones(post_states)


class Highway(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.value = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim)

    def forward(self, features_in):
        return torch.lerp(features_in, self.value(features_in).relu(), self.gate(features_in).sigmoid())


class SynthesisBlock(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.conv = ConvStack(in_dim, hidden_dim, 5)
        self.highways = nn.Sequential(*(Highway(hidden_dim) for _ in range(4)))
        self.rnn = nn.GRU(hidden_dim, hidden_dim // 2, bidirectional=True)

    def forward(self, sequence):
        hidden_seq = self.conv(sequence).T.unsqueeze(0)
        hidden_seq = F.max_pool1d(F.pad(hidden_seq, (0, 1), mode="replicate"), 2, stride=1)
        return self.rnn(self.highways(hidden_seq[0].T))[0]


class Reconstructor(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.embedding = nn.Linear(len(PHONEME_SET), hidden_dim, bias=False)
        self.pre = make_prenet(hidden_dim, hidden_dim, hidden_dim)
        self.encoder = SynthesisBlock(hidden_dim, hidden_dim)
        self.memory = nn.Linear(hidden_dim + 256, hidden_dim)
        self.mel_pre = make_prenet(80, hidden_dim // 2, hidden_dim // 2)
        self.query = nn.Linear(2 * hidden_dim + hidden_dim // 2, hidden_dim)
        self.location = nn.Conv1d(2, hidden_dim, 31, padding=15, bias=False)
        self.score = nn.Linear(hidden_dim, 1)
        self.first = nn.LSTMCell(hidden_dim + hidden_dim // 2, 2 * hidden_dim)
        self.second = nn.LSTMCell(2 * hidden_dim, 2 * hidden_dim)
        self.mel = nn.Linear(2 * hidden_dim, 80)
        self.stop = nn.Linear(2 * hidden_dim, 1)
        self.post = SynthesisBlock(80, hidden_dim)
        self.residual = nn.Linear(hidden_dim, 80)

    def forward(self, phoneme_probs, speaker_vector, frame_count, target_mel=None):
        encoded_phonemes = self.encoder(self.pre(self.embedding(phoneme_probs)))
        attn_memory = self.memory(torch.cat([encoded_phonemes, speaker_vector.expand(len(encoded_phonemes), -1)], dim=-1))
        prev_frame = attn_memory.new_zeros(80)
        zero_state = attn_memory.new_zeros(self.first.hidden_size)
        first_state = second_state = (zero_state, zero_state)
        attn_weights = attn_total = attn_memory.new_zeros(len(attn_memory))
        mel_list, stop_list = [], []
        for step_idx in range(frame_count):
            prev_context = self.mel_pre(prev_frame)
            attn_query = self.query(torch.cat([second_state[0], prev_context]))
            location_features = self.location(torch.stack([attn_weights, attn_total])[None])[0].T
            attn_weights = self.score((attn_memory + attn_query + location_features).tanh()).flatten().softmax(0)
            attn_total = attn_total + attn_weights
            first_state = self.first(torch.cat([attn_weights @ attn_memory, prev_context]), first_state)
            second_state = self.second(first_state[0], second_state)
            mel_frame = self.mel(second_state[0])
            mel_list.append(mel_frame)
            stop_list.append(self.stop(second_state[0]).squeeze(-1))
            if target_mel is None and stop_list[-1].item() > 0:
                break
            prev_frame = mel_frame if target_mel is None else target_mel[step_idx]
        coarse_mel = torch.stack(mel_list)
        return coarse_mel, coarse_mel + self.residual(self.post(coarse_mel)), torch.stack(stop_list)


def ctc_phoneme_loss(phoneme_logits, label_ids):
    minimum_frames = len(label_ids) + int((label_ids[1:] == label_ids[:-1]).sum())
    if len(phoneme_logits) < minimum_frames:
        raise ValueError(f"CTC target needs {minimum_frames} frames, received {len(phoneme_logits)}")
    log_probabilities = phoneme_logits.log_softmax(-1)[:, None, :]
    return F.ctc_loss(log_probabilities, label_ids, [len(phoneme_logits)], [len(label_ids)])


def extract_phoneme_sequence(phoneme_logits):
    probabilities = phoneme_logits.softmax(-1)
    best_ids = probabilities.argmax(-1)
    is_new = torch.cat([best_ids.new_ones(1, dtype=torch.bool), best_ids[1:] != best_ids[:-1]])
    keep_mask = is_new & (best_ids != 0)
    if not keep_mask.any():
        # An all-blank CTC path has an empty phone sequence. The reconstructor
        # cannot encode zero tokens: use one explicit silence token, with a
        # straight-through surrogate to keep the reconstruction gradient.
        # This fallback is an explicit reconstruction choice, not author code.
        soft = probabilities.mean(0, keepdim=True)
        hard = F.one_hot(torch.tensor([PHONEME_SET.index("sil")], device=soft.device), len(PHONEME_SET)).to(soft)
        return hard + soft - soft.detach()
    one_hot_ids = F.one_hot(best_ids[keep_mask], len(PHONEME_SET)).to(probabilities)
    return one_hot_ids + (probabilities[keep_mask] - probabilities[keep_mask].detach())


def compute_reconstruction_loss(synthesizer, phoneme_probs, speaker_vector, target_mel):
    coarse_mel, refined_mel, stop_logits = synthesizer(phoneme_probs, speaker_vector, len(target_mel), target_mel)
    stop_targets = torch.zeros_like(stop_logits)
    stop_targets[-1] = 1
    return (F.mse_loss(coarse_mel, target_mel) + F.mse_loss(refined_mel, target_mel)
            + F.binary_cross_entropy_with_logits(stop_logits, stop_targets))


def align_sequences(expected_seq, predicted_seq):
    ref_len, pred_len = len(expected_seq), len(predicted_seq)
    distance = np.zeros((ref_len + 1, pred_len + 1), dtype=int)
    distance[:, 0], distance[0, :] = range(ref_len + 1), range(pred_len + 1)
    for ref_idx in range(1, ref_len + 1):
        for pred_idx in range(1, pred_len + 1):
            distance[ref_idx, pred_idx] = min(distance[ref_idx-1, pred_idx-1] + (expected_seq[ref_idx-1] != predicted_seq[pred_idx-1]),
                                              distance[ref_idx-1, pred_idx] + 1, distance[ref_idx, pred_idx-1] + 1)
    aligned_pairs = []
    ref_idx, pred_idx = ref_len, pred_len
    while ref_idx or pred_idx:
        if ref_idx and pred_idx and distance[ref_idx, pred_idx] == distance[ref_idx-1, pred_idx-1] + (expected_seq[ref_idx-1] != predicted_seq[pred_idx-1]):
            ref_idx, pred_idx = ref_idx - 1, pred_idx - 1
            aligned_pairs.append((expected_seq[ref_idx], predicted_seq[pred_idx]))
        elif ref_idx and distance[ref_idx, pred_idx] == distance[ref_idx-1, pred_idx] + 1:
            ref_idx -= 1
            aligned_pairs.append((expected_seq[ref_idx], None))
        else:
            pred_idx -= 1
            aligned_pairs.append((None, predicted_seq[pred_idx]))
    return aligned_pairs[::-1]


def decode_phonemes(phoneme_logits):
    return [PHONEME_SET[idx] for idx, _ in groupby(phoneme_logits.argmax(-1).tolist()) if idx]


def phonemes_to_ids(label_names, torch_device):
    return torch.tensor([PHONEME_SET.index(label_name) for label_name in label_names], device=torch_device)


def run_optimizer_step(samples, loss_fn, optim):
    optim.zero_grad(set_to_none=True)
    running_total = 0.0
    for sample in samples:
        loss_value = loss_fn(sample)
        if not torch.isfinite(loss_value):
            raise ValueError(f"Non-finite loss for {sample.speaker_id}/{sample.prompt_id}")
        (loss_value / len(samples)).backward()
        running_total += loss_value.item()
    optim.step()
    return running_total / len(samples)

