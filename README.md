

```bash
python -m venv .venv
source .venv/bin/activate

python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```



```bash
python -m pip install -r requirements-tasks.txt
```


## 1. Run correctness tests first

```bash
python -m unittest discover -s tests -v
```


## 2. Prepare separate training and evaluation text



```bash
python prepare_data.py --dataset Salesforce/wikitext --config wikitext-2-raw-v1 \
  --split train --output data/wt2_train.jsonl
python prepare_data.py --dataset Salesforce/wikitext --config wikitext-2-raw-v1 \
  --split test --output data/wt2_test.jsonl
```



## 3. Calibrate once per model

```bash
python run.py calibrate \
  --model meta-llama/Llama-2-7b-hf \
  --data data/calibration_train.jsonl \
  --backend triton --sequences 16 --seq-len 2048 --positions 128 \
  --corrections results/7b_corrections.pt \
  --output results/7b_calibration.json
```



## 4. Perplexity: FP16, CT without correction, CT with correction

```bash
python run.py ppl --model meta-llama/Llama-2-7b-hf \
  --data data/wt2_test.jsonl --mode fp16 --output results/7b_fp16_wt2.json

python run.py ppl --model meta-llama/Llama-2-7b-hf \
  --data data/wt2_test.jsonl --mode ct --output results/7b_ct_wt2.json

python run.py ppl --model meta-llama/Llama-2-7b-hf \
  --data data/wt2_test.jsonl --mode ct-corrected \
  --corrections results/7b_corrections.pt --output results/7b_corrected_wt2.json
```



## 5. MMLU (5-shot), PIQA/ARC-Challenge (zero-shot)

```bash
python run.py tasks --model meta-llama/Llama-2-7b-hf --mode ct-corrected \
  --corrections results/7b_corrections.pt \
  --tasks mmlu,piqa,arc_challenge --output results/7b_tasks.json
```



## 6. Projection timing and scheduling comparison

```bash
python benchmark.py --model-size 7b --output results/7b_latency.json
python benchmark.py --model-size 13b --output results/13b_latency.json
```




## Files

- `scope/oracle.py`: independent NumPy arithmetic and packing oracle.
- `scope/core.py`: PyTorch encoding, packing and reference projection.
- `scope/kernels.py`: experimental packed Triton CT kernel.
- `scope/model.py`: all-seven-projection replacement and optional fusion.
- `scope/experiment.py`: teacher calibration, PPL and metadata.
- `run.py`: calibration, PPL and task command line.
- `prepare_data.py`: dataset text export.
- `benchmark.py`: GPU projection timing.
- `tests/`: mathematical, packing, correction, model and CUDA tests.
- `scripts/run_quality.sh`: training/calibration + 3-mode PPL driver.
- `VALIDATION.txt`: actual local test output and limitations.

## 7. Held-out numerical errors

```bash
python error_metrics.py --model meta-llama/Llama-2-7b-hf \
  --data data/wt2_test.jsonl --corrections results/7b_corrections.pt \
  --output results/7b_heldout_errors.json
```


