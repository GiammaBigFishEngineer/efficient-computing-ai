# HW2: Voice-controlled IoT sensing con AI in due stadi

Consegna: https://valentinopeluso.github.io/ECAI27/homework/homework-2.html
Scadenza: **7 gennaio 2027, 23:59**. Divisione del lavoro e regole: [../COLLABORAZIONE.md](../COLLABORAZIONE.md).

Una piccola CNN (*gatekeeper*) decide se la frase è un comando. Solo in quel caso parte TinyBERT, che riconosce quale comando è.

| Es. | Cosa | File | Chi | Base di partenza | Punti |
|---|---|---|---|---|---|
| 1 | Training, export ONNX, profiling del gatekeeper | `HW2-Gatekeeper-Training.ipynb` | Filippo | starter kit + lab 4.1 | 2 |
| 2 | PTQ del gatekeeper: 4 bit, 8 bit dinamico, 8 bit statico | stesso notebook | Filippo | lab 5.1 | 1 |
| 3 | Classificatore più piccolo, poi più veloce | `HW2-Intent-Quantization.ipynb` | Gianmaria | lab 5.1 | 1 |
| 4 | 8 soglie τ, tabella, curva, scelta di τ\* | `HW2-E2E.ipynb` | Filippo | nuovo | 1 |
| 5 | Sensore + Redis + Moonshine + motore a due stadi | `voice_monitor.py` | Davide | lab 2, 3, 4 | 1 |
| | Latenza e RAM di tutti i modelli sul Pi (`--repeat 100`) | `measurements/` | Davide | `profile_onnx_runtime.py` | |

## Cartella

```text
hw2/
├── HW2-Gatekeeper-Training.ipynb   # consegna (es. 1-2)
├── HW2-Intent-Quantization.ipynb   # consegna (es. 3)
├── HW2-E2E.ipynb                   # consegna (es. 4)
├── voice_monitor.py                # consegna (es. 5)
├── profile_onnx_runtime.py         # dal docente, non modificare
├── predict_intent.py               # dal lab 4, per prove veloci sul Pi
├── data/                           # train / test / test_e2e .jsonl dello starter kit
├── results/                        # modelli .onnx (non su git), tokenizer.json e labels.json (su git)
├── measurements/                   # log del profiler sul Pi + pi_results.csv
├── report/HW2_GroupN.tex           # report (+ figures/pareto_curve.pdf)
├── starter/                        # notebook originali (starter kit, lab 5.1), solo riferimento
└── tools/
    ├── make_placeholder_gatekeeper.py   # gatekeeper provvisorio (non addestrato)
    ├── inspect_onnx.py                  # operatori e peso per tipo di operatore
    ├── profile_all_pi.sh                # sul Pi: profila tutti i modelli -> pi_results.csv
    ├── parse_profiles.py                # log del profiler -> CSV
    └── package.sh                       # GROUP=<n> -> HW2_Group<n>.zip
```

## Cosa è già pronto negli scheletri

Ogni file ha la struttura completa. Restano da scrivere le parti segnate `TODO(EsX)`, che sono il lavoro dell'esercizio. Gli scheletri sollevano `NotImplementedError` dove manca il codice.

Le trappole del materiale indicate nel piano sono già gestite:

| Trappola | Dove è risolta |
|---|---|
| Notebook 5.1 senza `import json` | import in `HW2-Intent-Quantization.ipynb` |
| `"minmax"` dà errore nella quantizzazione statica | `CalibrationMethod.MinMax` in entrambi i notebook |
| `DataReader` del 5.1 scritto per l'audio | `TextCalibrationReader` con `input_ids` e `attention_mask`, calibrato su `train.jsonl` |
| 4 bit sul gatekeeper senza opset 21 non si carica | `quantize_4bit()` converte a opset 21 (e `ensure_opset()` per il classificatore) |
| Export ONNX senza lunghezza dinamica o senza `logits` rompe il profiler | `export_gatekeeper_onnx()` + `check_onnx_contract()` |
| Nello zip i file sono `train.jsonl`, non `gatekeeper_train.jsonl` | `data_path()` accetta entrambi i nomi |
| Le versioni recenti di torch esportano con dynamo di default | `torch.onnx.export(..., dynamo=False)`, con ripiego per le versioni vecchie |
| Con torch molto recente (provato 2.16) `TinyGatekeeperNet` non riesce a caricare TinyBERT (vecchio `.bin`) | versioni bloccate in `requirements-deepnote.txt`: torch 2.7 + transformers 4.x, provate |
| `onnxruntime.quantization` recente chiede il pacchetto `onnx-ir` | aggiunto in `requirements-deepnote.txt` |

## Come si esegue

**Su Deepnote** (es. 1-4). Mettere in `results/` i tre file del lab 4: `intent_classifier.onnx`, `tokenizer.json`, `labels.json`. Poi eseguire i notebook nell'ordine Gatekeeper → Intent → E2E. Le dipendenze sono in `requirements-deepnote.txt`.

**Sul Raspberry** (Davide):

```bash
pip install -r requirements-pi.txt
gh release download models-hw2 --dir results --pattern '*.onnx' --clobber   # modelli dalla release
./tools/profile_all_pi.sh                     # tutti i modelli, --repeat 100
git add measurements && git commit -m "Pi measurements" && git push

set -a; . ../.env; set +a                      # credenziali Redis
python3 voice_monitor.py --threshold 0.5 --model-dir results --interval 2.0
```

Per le tabelle, ogni riga di `measurements/pi_results.csv` dà:

| Colonna | Dato |
|---|---|
| `storage_bytes` | Storage |
| `median_ms` | Median latency |
| `ram_bytes` | RAM (ORT CPU arena held) |

Le tabelle del report sono in MB: dividere per 10⁶. Il profiler stampa invece MiB, cioè byte diviso 2²⁰: scegliere una unità e usarla in tutto il report.

**Prima che i modelli finali esistano:**

```bash
cp results/intent_classifier.onnx results/intent_classifier_opt.onnx      # sostituto per Filippo e Davide
python tools/make_placeholder_gatekeeper.py                                # results/gatekeeper_opt.onnx finto
```

## Es. 3: risultati ufficiali (Deepnote, 23/12)

Il modello del lab 4 è quello giusto: l'FP32 fa 98,50% sul `test.jsonl` del lab, lo stesso numero del notebook 5.1 del docente. Accuratezza su `test_e2e.jsonl` (`HW2-Intent-Quantization.ipynb`, eseguito su Deepnote):

| Variante | MB | Acc. | Δ (pp) |
|---|---|---|---|
| FP32 | 57,57 | 70,0 | — |
| Uniforme 4 bit | 8,94 | 69,0 | −1,0 |
| Dinamico 8 bit | 43,76 | 50,0 | −20,0 |
| Dinamico 8 bit, `reduce_range` | 43,76 | 70,5 | +0,5 |
| Statico 8 bit | 43,81 | 65,0 | −5,0 |
| mixA (`Gather` 4 bit + INT8) | 10,29 | 50,0 | −20,0 |
| mixA, `reduce_range` | 10,29 | 67,0 | −3,0 |
| **mixB (`Gather`+`MatMul` 4 bit + `Gemm` INT8) = `intent_classifier_opt`** | **8,65** | **70,0** | **0** |

- **Scelta:** mixB è il più piccolo e non perde accuratezza. La latenza la misura Davide sul Pi (`--repeat 100`), su tutti gli `intent_classifier*.onnx`, comprese le varianti `dyn8rr` e `mixArr`.
- **Il crollo al 50% dipende dalla CPU di Deepnote.** È x86, e lì i prodotti INT8 dinamici (u8s8) vanno in saturazione. Sul Mac (ARM) le stesse varianti restano al 70%, e `reduce_range=True` lo risolve anche su Deepnote. Il Pi è ARM.
- **Il classificatore da solo fa il 70% su `test_e2e`:** frasi nuove, rumore ASR e metà `unknown`. È il motivo per cui serve il gatekeeper (es. 4, Filippo).
- **Bug trovato:** con `op_types=("Gemm",)` `quantize_dynamic` trasforma `Gemm` in `MatMul`+`Add` e poi non lo quantizza. Il secondo passaggio deve elencare anche `MatMul`.

## Checklist di consegna

- [ ] Tabelle 1-4 compilate, numeri del Pi presi da `pi_results.csv`, τ\* motivato, `figures/pareto_curve.pdf` inclusa.
- [ ] Tolte le celle "Team notes" e tutti i `TODO`. Ogni notebook gira da zero (*Run all*) senza errori, con gli output salvati.
- [ ] `voice_monitor.py` con τ\* come default di `--threshold` e i modelli finali, provato sul Pi.
- [ ] `report/HW2_GroupN.tex` rinominato in `HW2_Group<n>.tex`, compilato in `report/HW2_Group<n>.pdf`.
- [ ] `GROUP=<n> ./tools/package.sh`, poi mail (vedi COLLABORAZIONE.md).
