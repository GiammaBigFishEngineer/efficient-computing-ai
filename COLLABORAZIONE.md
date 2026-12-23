# Come lavoriamo su HW2 e HW3

Gruppo: Gianmaria, Filippo, Davide. Piano di partenza: *ECAI: piano per HW2 e HW3* (PDF condiviso).

| | Scadenza | Consegna |
|---|---|---|
| HW2 | **7 gennaio 2027, 23:59** | `HW2_GroupN.zip` |
| HW3 | **15 gennaio 2027, 23:59** | `HW3_GroupN.zip` |

Invio: mail a `daniele.jahier@polito.it`, in CC `valentino.peluso@polito.it`, oggetto `ECAI27 GroupN`.
Le consegne in ritardo o non conformi vengono scartate in automatico. Gli zip si creano con `tools/package.sh`, che controlla i nomi dei file.

## Chi fa cosa

Il Raspberry ce l'ha solo Davide, quindi a lui va tutto ciò che richiede scheda, sensore o microfono.

| Chi | HW2 | HW3 | File di cui è proprietario |
|---|---|---|---|
| Gianmaria | Es. 3: classificatore quantizzato | Es. 3 e 4: server REST e dashboard, + tabella del report | `hw2/HW2-Intent-Quantization.ipynb`, `hw3/rest_server.ipynb`, `hw3/dashboard.ipynb`, `hw3/report/` |
| Filippo | Es. 1, 2 e 4: gatekeeper e soglie | Rilettura e invio dei due zip | `hw2/HW2-Gatekeeper-Training.ipynb`, `hw2/HW2-E2E.ipynb` |
| Davide | Es. 5: `voice_monitor.py`, + misure sul Raspberry | Es. 1 e 2: `edge_node.py` e bridge | `hw2/voice_monitor.py`, `hw2/measurements/`, `hw3/edge_node.py`, `hw3/bridge.ipynb` |

Ognuno scrive nel report la parte dei propri esercizi. **Da verificare:** HW3 è indicato come "DS-only" nel calendario. Se non riguarda tutti e tre, la divisione va rivista.

---

## GitHub: il repository è l'unica fonte di verità

**Repo:** questo, `GiammaBigFishEngineer/efficient-computing-ai`, che contiene già HW1. HW2 e HW3 stanno in `hw2/` e `hw3/`.

Da fare una volta (Gianmaria):
1. Rendere il repo **privato**, se non lo è già: contiene soluzioni d'esame.
2. Aggiungere Filippo e Davide da *Settings → Collaborators*.

Regole:
- **Un proprietario per file** (tabella sopra). I notebook non si uniscono bene con git: si modifica solo il proprio. Per un problema nel file di un altro si apre una issue o si scrive nel gruppo.
- **Un branch per persona**, per esempio `gianmaria/hw2-es3`, `filippo/hw2-gatekeeper`, `davide/hw2-voice`. Si unisce su `main` con una pull request, che un altro membro guarda velocemente. Così `main` funziona sempre, ed è da lì che si costruiscono gli zip.
- **Cosa va su git:** codice, notebook (con gli output nella versione finale), `hw2/data/`, `hw2/results/tokenizer.json` e `labels.json`, `hw2/measurements/` (log e `pi_results.csv`), report `.tex` e figure.
- **Cosa non va su git:** `.env` con le credenziali e i modelli `.onnx` (fino a 55 MiB l'uno). Sono già esclusi in `.gitignore`.

**Modelli `.onnx`:** si scambiano come allegati di una GitHub Release di prova, `models-hw2`, che fa da cartella condivisa versionata:

```bash
# chi produce i modelli (da Deepnote o dal PC, con gh autenticato)
gh release create models-hw2 --prerelease --title "HW2 models" --notes "work in progress"   # una volta
gh release upload models-hw2 results/gatekeeper_*.onnx --clobber

# Davide sul Raspberry
gh release download models-hw2 --dir results --pattern '*.onnx' --clobber
```

Se `gh` è scomodo su Deepnote o sul Pi, va bene anche una cartella Drive condivisa, purché i **nomi dei file** siano quelli dei contratti qui sotto.

## Deepnote: dove si esegue, non dove si conserva

La consegna impone Deepnote per training e accuratezza (HW2 es. 1-4) e per bridge, server REST e dashboard (HW3). Proposta:

- **Un solo progetto di gruppo**, `ECAI27-GroupN`, nel workspace del corso, con tutti e tre come editor.
  - In HW3 bridge e server REST girano sulla stessa macchina e usano le stesse variabili d'ambiente.
  - In HW2 i notebook di Filippo e Gianmaria leggono la stessa cartella `results/`.
- **Collegare il repo** con l'integrazione GitHub di Deepnote, che clona il repo nei file del progetto. I notebook trovano da soli la cartella `hw2/`, anche se si trova in `/work/efficient-computing-ai/hw2`.
  - Da verificare che il workspace del corso permetta l'integrazione. In alternativa si caricano a mano i file di `hw2/`.
- **Ciclo di lavoro su un notebook:**
  1. Importare il `.ipynb` dal repo (una volta).
  2. Lavorarci su Deepnote.
  3. A ogni traguardo: *Export → .ipynb*, sovrascrivere il file nel repo con **lo stesso nome**, fare commit.

  Il file consegnato è sempre quello del repo.
- **Segreti:** *Integrations → Environment variables*, con le stesse chiavi di `.env.example` (`REDIS_HOST`, `REDIS_PORT`, `REDIS_USERNAME`, `REDIS_PASSWORD`, `ECAI_GROUP`, `REST_BASE_URL`, `DEVICE_MAC`). I notebook le leggono con `os.environ`, quindi nel codice non compare nessuna password.
- **Server REST:** *Machine → Incoming connections*, porta 8080. La macchina si spegne se resta inattiva, quindi per la prova finale della dashboard bridge e server devono restare attivi.

## Redis: un database di gruppo, separato per MAC

- **Un solo database Redis Cloud Free** di gruppo (30 MB, regione Frankfurt, come nel lab 2). Lo crea una persona: proposta Davide, che lo usa già dal Pi.
  - Le credenziali si passano in privato, mai su GitHub.
  - Vanno in `.env` su PC e Pi e nelle variabili d'ambiente di Deepnote.
- **Nessuna collisione tra persone, grazie al MAC nella chiave:**

  | Chi scrive | MAC | Chiavi |
  |---|---|---|
  | Dispositivo finto (sviluppo REST/dashboard) | `0xfa4e00000001` | `0xfa4e00000001:temperature`, `device:0xfa4e00000001:meta`, ... |
  | Pi di Davide, HW3 | `hex(uuid.getnode())`, es. `0xf0b61e0bfe09` | `0xf0b61e0bfe09:temperature`, ... |
  | Pi di Davide, HW2 es. 5 (formato del lab 2) | `a4:bb:6d:12:34:56` | `a4:bb:6d:12:34:56:temperature`, ... |

- **Pulizia:** `python3 hw3/tools/fake_device.py --cleanup` cancella le chiavi del dispositivo finto. I dati finti hanno una retention di 7 giorni, per non riempire i 30 MB.
- **Controllo:** Redis Insight (lab 2) mostra cosa c'è davvero nel database.
- **Rete:** eduroam blocca Redis dal Raspberry, serve l'hotspot del telefono.

---

## Nomi e formati comuni (contratti)

Funzionano solo se tutti li rispettano. Sono già scritti così negli scheletri.

**Modelli** (`hw2/results/`). Input `input_ids` e `attention_mask` (int64, lunghezza dinamica), output `logits`. I notebook lo controllano con `check_onnx_contract()`.

| File | Chi lo produce |
|---|---|
| `intent_classifier.onnx`, `tokenizer.json`, `labels.json` | lab 4 (FP32 di partenza) |
| `gatekeeper_fp32.onnx`, `gatekeeper_4bit.onnx`, `gatekeeper_dyn8.onnx`, `gatekeeper_static8.onnx` | Filippo |
| `gatekeeper_opt.onnx` | Filippo (copia della variante scelta) |
| `intent_classifier_4bit.onnx`, `intent_classifier_dyn8.onnx`, `intent_classifier_static8.onnx`, `intent_classifier_mixA.onnx`, `intent_classifier_mixB.onnx` | Gianmaria |
| `intent_classifier_opt.onnx` | Gianmaria (copia della variante scelta) |

**Misure sul Raspberry:** `hw2/measurements/pi_results.csv`, una riga per modello (`model` = nome del file senza `.onnx`). La produce `tools/profile_all_pi.sh` con `--repeat 100`, ed è la fonte di latenza e RAM per tutte le tabelle.

**HW3:**
- MAC in formato `hex(uuid.getnode())`, per esempio `0xf0b61e0bfe09`.
- Topic: `ecai27/groupN/telemetry` e `ecai27/groupN/config/<mac_address>`.
- Chiavi Redis: `<mac>:temperature`, `<mac>:humidity`, `device:<mac>:meta` (hash `sampling_interval`, `temp_threshold`, `last_seen_ms`), `device:<mac>:alerts` (lista JSON, ultimi 50).
- **Numero di gruppo:** una sola variabile, `ECAI_GROUP`. Finché non la si imposta, tutti usano `groupN` sul broker pubblico, condiviso con chiunque altro se ne sia dimenticato.

## Come lavorare senza aspettarsi

| Chi | Cosa gli manca | Sostituto provvisorio, già pronto |
|---|---|---|
| Gianmaria | Dati del sensore e bridge (HW3) | `python3 hw3/tools/fake_device.py --mode redis`: scrive dati, meta e allarmi finti su Redis e applica la config ricevuta via MQTT |
| Filippo | Classificatore quantizzato (es. 4) | Copiare `intent_classifier.onnx` del lab 4 in `results/intent_classifier_opt.onnx` |
| Davide | Modelli finali (es. 5) | Classificatore come sopra + `python tools/make_placeholder_gatekeeper.py`, gatekeeper non addestrato con il formato giusto |
| Davide | Comandi del server REST (HW3) | `python3 hw3/tools/send_config.py --mac <MAC> --interval 2 --threshold 22.5` |
| Davide | Bridge senza Pi acceso | `python3 hw3/tools/fake_device.py --mode mqtt` pubblica telemetria finta |
| Tutti | Vedere cosa passa sul broker | `python3 hw3/tools/mqtt_monitor.py` |

## Cosa resta da unire alla fine

1. **Misure:** Gianmaria e Filippo pubblicano i modelli nella release. Davide lancia `tools/profile_all_pi.sh` e fa commit di `measurements/`.
2. **Soglie:** Filippo rilancia `HW2-E2E.ipynb` con il classificatore finale e le latenze misurate, poi sceglie τ\*.
3. **App vocale:** Davide sostituisce i modelli provvisori e mette τ\* come default di `--threshold`.
4. **Dashboard:** si riesegue `dashboard.ipynb` una volta con il sensore reale, mentre `edge_node.py`, bridge e server sono attivi, e si salva con gli output.
5. **Consegna:** Filippo rilegge, toglie le "Team notes" e i `TODO`, imposta il numero di gruppo, compila i PDF e lancia `GROUP=<n> tools/package.sh`.

## Punti aperti

- [ ] Numero del gruppo, da impostare in `ECAI_GROUP` e nei nomi `HWx_GroupN`.
- [ ] HW3 "DS-only": riguarda tutti e tre?
- [ ] Domanda al docente, HW2 es. 3: prevale la dimensione minima anche se la latenza raddoppia, o la soluzione mista 4+8 bit?
- [ ] Domanda al docente, HW3 es. 4: la dashboard imposta 1 s, ma `/config` accetta solo valori da 2 a 30. Quale limite vale? (E `window_sec=30` non è nella specifica di `/stats`.)
- [ ] Chi crea il database Redis del gruppo, e il progetto Deepnote.
