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

## Prove di quantizzazione già fatte (dal piano)

Sono state fatte su copie con pesi casuali, su un PC x86. Le dimensioni sono indicative; delle latenze contano solo i rapporti, da confermare sul Pi.

- **Gatekeeper:** gli embedding (`Gather`) sono oltre il 99% del peso.
  - L'8 bit del lab non li tocca, quindi il file resta a 36,4 MiB.
  - Il 4 bit lo porta a 5,0 MiB, ma nella prova era più lento.
- **Classificatore:**

  | Variante | MiB | ms |
  |---|---|---|
  | FP32 | 54,8 | 2,45 |
  | 8 bit dinamico | 41,6 | 1,21 |
  | `mixA`: `Gather` 4 bit + `MatMul`/`Gemm` 8 bit | 9,7 | 1,20 |
  | `mixB`: `Gather` e `MatMul` 4 bit + `Gemm` 8 bit | 8,0 | 2,47 |

  L'hint della consegna porta a `mixA`, ma il criterio "prima la dimensione" favorisce `mixB`. Vanno misurati entrambi sul Pi: c'è anche la domanda aperta al docente.

## Checklist di consegna

- [ ] Tabelle 1-4 compilate, numeri del Pi presi da `pi_results.csv`, τ\* motivato, `figures/pareto_curve.pdf` inclusa.
- [ ] Tolte le celle "Team notes" e tutti i `TODO`. Ogni notebook gira da zero (*Run all*) senza errori, con gli output salvati.
- [ ] `voice_monitor.py` con τ\* come default di `--threshold` e i modelli finali, provato sul Pi.
- [ ] `report/HW2_GroupN.tex` rinominato in `HW2_Group<n>.tex`, compilato in `report/HW2_Group<n>.pdf`.
- [ ] `GROUP=<n> ./tools/package.sh`, poi mail (vedi COLLABORAZIONE.md).
