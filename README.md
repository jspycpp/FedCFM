# FedCFM

This repository provides the overall framework for training and evaluating audio anti-spoofing systems proposed in **FedCFM: Federated Continual Domain Generalization for Fake Speech Detection via Conditional Flow Matching**.

**Accepted at the 2026 IEEE Spoken Language Technology Workshop (SLT 2026).**

## Environment

```bash
conda create -n fedcfm python=3.10 -y
conda activate fedcfm
pip install -r requirements.txt
```

## Datasets

- [ASVspoof 2019 LA (19LA)](https://datashare.ed.ac.uk/handle/10283/3336)
- [CFAD](https://zenodo.org/records/6635521)
- [CodecFake](https://github.com/xieyuankun/Codecfake)
- [ASVspoof 5](https://zenodo.org/records/14498691)
- [SpeechFake](https://www.modelscope.cn/datasets/inclusionAI/SPEECHFAKE)

## Training

Set the raw audio directories, protocol files, pretrained XLS-R-300M directory and output path in `config.yaml`.

The frozen XLS-R encoder extracts fifth-layer features online during training, including newly arriving SpeechFake audio.

```bash
python main.py --config config.yaml --device cuda:0
```

The final aggregated model is saved as `final_model.pt`.

## Evaluation

```bash
python evaluate.py --config config.yaml \
    --checkpoint /path/to/checkpoints/final_model.pt --device cuda:0
```

This evaluates all datasets configured in `config.yaml`. Add `--datasets 19LA ITW` to select datasets. Scores and EER results are saved under the configured output directory.

## Citation

```bibtex
@inproceedings{yu2026fedcfm,
  title     = {{FedCFM}: Federated Continual Domain Generalization for Fake Speech Detection via Conditional Flow Matching},
  author    = {Yu, Yingjian and Guo, Haiyan and Wang, Tianshun and Xu, Xinzhou and Ge, Zirui and Liu, Chi and Liu, Ziheng},
  booktitle = {2026 IEEE Spoken Language Technology Workshop (SLT)},
  year      = {2026}
}
```
