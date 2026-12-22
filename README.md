# AI-Generated Text Detection | Deep Learning Project 2

English HC3 binary classification: human (0) versus AI-generated (1), threshold 0.5. Dataset: https://huggingface.co/datasets/Hello-SimpleAI/HC3

## Results
62 training runs, 740 epochs, 47,730 texts, 9,542 test texts. Best held-out accuracy: RoBERTa raw, 99.80% (F1 99.80%). This is an in-distribution benchmark, not proof of authorship.

## Environment
Python 3.11.9; original training/evaluation on Quadro RTX 3000; local inference verified on RTX 2050. In a fresh environment:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m nltk.downloader stopwords wordnet omw-1.4
```
Existing shared FP1 environment: do not reinstall unnecessarily. `kernels==0.19.1` resolves the observed Transformers dependency issue. NLTK is pinned to 3.10.4; the full environment has not been independently reproduced.

## Notebook order
| Notebook | Purpose |
|---|---|
| 01_Data_Preparation | Grouped question split, raw/preprocessed data, vocabularies |
| 02_RNN_LSTM | 12 scratch runs |
| 03_Transformers_Frozen | 40 frozen head runs |
| 04_Transformers_FineTuning | 10 partial fine-tuning runs |
| 05_Evaluation_and_Error_Analysis | Eight held-out configurations, formatting ablation, errors and figures |
| 06_Inference | Actual predictions, custom input, optional my_texts.csv |

The final report is supplied as `Technical_Report.pdf`. Report-generation tools are not required to run the submitted notebooks.

## Reuse existing results
Keep `artifacts/`, `data/`, `cache/` intact. Do not force regeneration or change epochs, dataset or split. Restore all 62 run folders with best.pt, epoch checkpoints, history.json and run_config.json. Keep prepared CSV, split IDs, vocabularies, test prediction arrays, figures and result CSV/JSON files. Run 06 only if refreshing inference; use the backed-up report tools only if regenerating the report. The first transformer inference may download BERT/RoBERTa; cached weights are reused. Frozen base weights are not duplicated in checkpoints. The original training scheduler warning is documented; the helper now avoids scheduler advancement on skipped AMP steps for future training only.

## Protocol and limitations
Seed 42; grouped source-stratified 70/10/20 question split. Exact normalized matches within each field grouped; not a semantic deduplication guarantee. Training-only recurrent vocabularies, 256-token limit, pretrained tokenizers and attention masks. Selection by validation accuracy, tie by lower loss within runs. Raw text outperforms preprocessed text in all four final comparisons. No external generalization benchmark; saved probabilities are not proof of authorship.

## Delivery
Keep notebooks 01–06, textcommon.py, preflight.py, requirements.txt, requirements-lock.txt, README.md, Technical_Report.pdf and artifacts, data and cache for local delivery. For public GitHub exclude environments, dataset/cache, secrets and large checkpoints; supply authorized checkpoint links separately. Never delete local checkpoints just to upload.

## Final verification (Windows PowerShell)
From the project root, using the existing shared environment (adjust the Python path for your machine, or use the fresh local environment described above):
```powershell
$py = "D:\Deep Project\FP_1\.venv\Scripts\python.exe"
& $py -m pip check
& $py -m pip freeze | Set-Content -Encoding ascii requirements-lock.txt
& $py preflight.py
```
The lock is a snapshot of the shared local environment, not a minimal dependency list or the original training environment. For fresh installation use the CUDA index for PyTorch as above; the lock may include CUDA-specific or unrelated FP1 packages. The structural preflight does not retrain, download, regenerate artifacts or deserialize checkpoints. It checks GPU computation, saved split, histories, checkpoint presence, saved predictions and inference records. It cannot establish checkpoint integrity or external generalization.

## V2 follow-up
Back up the complete project before copying files. Original training versions may differ from the current lock. Run 01–06 in order; default HC3_RUN_MODE=REUSE_RESULTS. TRAIN_MISSING is only for entirely absent run directories; incomplete originals must be restored. Notebook 05 runs 16 full test passes, with fixed validation selections and threshold. New outputs use _v2 or _ablation. No test-based selection. The follow-up evaluation and inference have been completed, and the final report is supplied as Technical_Report.pdf. Original training artifacts were retained. The final structural preflight passed.
