"""Raw audio and generated replay. Labels: bonafide=0, spoof=1."""

from collections import OrderedDict
from dataclasses import dataclass
import csv
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".webm"}
SPEECH_TYPES = [
    "MelGAN",
    "WaveGlow",
    "ParallelWaveGAN",
    "HifiGAN",
    "FullBandMelGAN",
    "StyleMelGAN",
    "FastDiff",
    "BigVGAN",
    "WaveNet",
    "Tacotron2",
    "GlowTTS",
    "GradTTS",
    "FastSpeech2",
    "PortaSpeech",
    "VITS",
    "StarGAN",
    "DiffGANTTS",
    "ProDiffTTS",
    "Tortoise",
    "StyleTTS2",
    "OpenVoice",
    "OpenVoiceTTS",
    "GPTSoVITS",
    "FishSpeech",
    "MeloTTS",
    "ChatTTS",
    "CosyVoice",
    "ParlerTTS",
    "FireRedTTS",
    "SeedVC",
]
SPEECH_MAP = {name.lower(): f"S{i:02d}" for i, name in enumerate(SPEECH_TYPES, 1)}
SPEECH_MAP.update({"hifigan": "S04", "tactotron2": "S10", "-": "S00"})
CFAD_MAP = dict(
    zip(
        [
            "straight",
            "gl",
            "lpcnet",
            "wavenet",
            "pwg",
            "hifigan",
            "mbmelgan",
            "stylegan",
        ],
        [f"C{i:02d}" for i in range(1, 9)],
    )
)


@dataclass(frozen=True)
class Record:
    uid: str
    path: str
    label: int
    attack: str
    dataset: str
    split: str = "train"
    source: str = "observed"


def label_id(text):
    value = str(text).strip().lower()
    if value in {"real", "bonafide", "bona-fide", "genuine", "human", "0"}:
        return 0
    if value in {"fake", "spoof", "synthetic", "1"}:
        return 1
    raise ValueError(f"Unknown authenticity label: {text!r}")


@dataclass(frozen=True)
class GeneratedBlock:
    path: str
    attack: str
    count: int
    source: str


class GeneratedDataset(Dataset):
    """Memory-map generated blocks; never load all replay features into RAM."""

    def __init__(self, blocks):
        self.blocks = list(blocks)
        self.ends = np.cumsum([block.count for block in self.blocks]).tolist()
        self.arrays = OrderedDict()

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        block_index = int(np.searchsorted(self.ends, index, side="right"))
        block = self.blocks[block_index]
        start = self.ends[block_index - 1] if block_index else 0
        if block.path not in self.arrays:
            self.arrays[block.path] = np.load(block.path, mmap_mode="r")
            if len(self.arrays) > 8:
                self.arrays.popitem(last=False)
        array = self.arrays[block.path]
        feature = torch.from_numpy(
            np.array(array[index - start], dtype=np.float32, copy=True)
        )
        return {
            "feature": feature,
            "label": 1,
            "attack": block.attack,
            "source": block.source,
            "id": f"{block.attack}:{index - start}",
        }

    def __getstate__(self):
        state = dict(self.__dict__)
        state["arrays"] = OrderedDict()
        return state


def resolve_audio(root, name, extension=None):
    root = Path(root)
    name = Path(name)
    variants = [name]
    if extension and not name.suffix:
        variants = [name.with_suffix(extension)]
    elif not name.suffix:
        variants = [name.with_suffix(ext) for ext in (".wav", ".flac")]
    elif name.suffix.lower() in AUDIO_EXTENSIONS:
        variants += [
            name.with_suffix(ext)
            for ext in (".flac", ".wav")
            if ext != name.suffix.lower()
        ]
    for base in (root, root / "wav", root / "flac"):
        for relative in variants:
            candidate = base / relative
            if candidate.is_file():
                return str(candidate)
    # A small number of SpeechFake metadata paths repeat their first component.
    if name.parts:
        candidate = root / name.parts[0] / name
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(f"Audio not found under {root}: {name}")


def load_speechfake_records(root, protocol, split, types=None):
    selected = set(types) if types is not None else None
    records = []
    with open(protocol, newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            label = label_id(row["label"])
            raw_type = next(
                (
                    row[key]
                    for key in ("model", "generator", "method", "type", "system")
                    if key in row and row[key].strip()
                ),
                None,
            )
            name = row["file"].strip()
            if not label:
                attack = "S00"
            elif raw_type and raw_type.strip().lower() in SPEECH_MAP:
                attack = SPEECH_MAP[raw_type.strip().lower()]
            else:
                # Match longer names first (OpenVoiceTTS vs OpenVoice).
                candidates = sorted(
                    (key for key in SPEECH_MAP if key != "-" and key in name.lower()),
                    key=len,
                    reverse=True,
                )
                if not candidates:
                    raise ValueError(f"Cannot identify SpeechFake generator: {row}")
                attack = SPEECH_MAP[candidates[0]]
            if selected is not None and attack not in selected:
                continue
            path = resolve_audio(root, name)
            records.append(
                Record(name, path, label, f"speechfake:{attack}", "speechfake", split)
            )
    if selected is not None:
        missing = selected - {record.attack.split(":", 1)[1] for record in records}
        if missing:
            raise ValueError(
                f"No SpeechFake audio for requested types: {sorted(missing)}"
            )
    return records


class AudioDataset(Dataset):
    def __init__(self, records, sample_rate=16000, source="observed"):
        self.records = list(records)
        self.sample_rate = sample_rate
        self.source = source

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import librosa

        record = self.records[index]
        wave, _ = librosa.load(record.path, sr=self.sample_rate, mono=True)
        if not wave.size or not np.isfinite(wave).all():
            raise ValueError(f"Empty/non-finite recording: {record.path}")
        return {
            "audio": wave,
            "label": record.label,
            "attack": record.attack,
            "source": self.source,
            "id": record.uid,
        }


def load_audio_records(name, specification, split="eval"):
    """Read dataset protocols and resolve audio paths and attack labels."""
    initial_formats = {
        "19la": "asv2019",
        "cfad": "cfad_raw",
        "codecfake": "codecfake_raw",
        "asv5": "asv5",
    }
    kind = specification.get("format", initial_formats.get(name))
    root = Path(specification["root"])
    protocol = specification.get("protocol")
    result = []

    def add(uid, filename, label, attack="unknown", dataset=None):
        path = resolve_audio(root, filename)
        result.append(
            Record(str(uid), path, label_id(label), attack, dataset or name, split)
        )

    if kind == "speechfake":
        return load_speechfake_records(root, protocol, split)
    if kind == "codecfake_eval":
        for condition in specification.get(
            "conditions", [f"C{i}" for i in range(1, 8)]
        ):
            for line in (
                (Path(specification["protocol_root"]) / f"{condition}.txt")
                .read_text()
                .splitlines()
            ):
                parts = line.split()
                if parts:
                    add(
                        f"{condition}/{parts[0]}",
                        f"{condition}/{parts[0]}",
                        parts[1],
                        condition,
                    )
    elif kind in {
        "asv2019",
        "asv2021",
        "asv5",
        "cfad_raw",
        "cfad_eval",
        "codecfake_raw",
        "add22",
    }:
        for line in Path(protocol).read_text(encoding="utf-8-sig").splitlines():
            parts = line.split()
            if not parts:
                continue
            if kind == "asv2019":
                add(
                    parts[1],
                    parts[1] + ".wav",
                    parts[4],
                    "19la:" + ("A00" if parts[3] == "-" else parts[3]),
                )
            elif kind == "asv5":
                attack = (
                    "W00" if parts[8] == "bonafide" else parts[7].replace("A", "W", 1)
                )
                add(parts[1], parts[1] + ".flac", parts[8], "asv5:" + attack)
            elif kind == "asv2021":
                if specification.get("subset") and specification["subset"] not in parts:
                    continue
                uid = next(
                    (x for x in parts if x.startswith(("LA_E_", "DF_E_"))), parts[0]
                )
                label = next((x for x in parts if x in {"bonafide", "spoof"}), None)
                if label is None:
                    raise ValueError(f"Missing ASV2021 key: {line}")
                add(uid, uid, label)
            elif kind == "cfad_raw":
                add(
                    parts[0],
                    parts[0],
                    parts[1],
                    "cfad:" + CFAD_MAP.get(parts[2], "C00"),
                )
            elif kind == "cfad_eval":
                filename = parts[2] if len(parts) >= 4 else parts[0]
                add(filename, filename, parts[-1])
            elif kind == "codecfake_raw":
                attack = "F00" if parts[1] == "real" else f"F{int(parts[2]):02d}"
                add(parts[0], parts[0], parts[1], "codecfake:" + attack)
            else:
                add(parts[0], parts[0], parts[1])
    elif kind == "itw":
        with open(protocol, newline="", encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                add(row["file"], row["file"], row["label"])
    elif kind in {"ai4t", "sonar", "cdadd"}:
        if kind == "ai4t":
            groups = [(root / "real_wav", 0), (root / "fake_wav", 1)]
        elif kind == "sonar":
            groups = [
                (path, 0 if path.name == "real_samples" else 1)
                for path in sorted(root.iterdir())
                if path.is_dir()
            ]
        else:
            groups = [(root / "test-clean", None), (root / "dataset_ted", None)]
        for folder, label in groups:
            if not folder.is_dir():
                raise FileNotFoundError(folder)
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                    value = (
                        (0 if path.name == "real.wav" else 1)
                        if label is None
                        else label
                    )
                    add(str(path.relative_to(root)), str(path.relative_to(root)), value)
    else:
        raise ValueError(f"Unsupported dataset format: {kind}")
    if not result:
        raise ValueError(f"No audio recordings for {name}")
    if len({record.uid for record in result}) != len(result):
        raise ValueError(f"Duplicate audio IDs in {name}")
    return result
