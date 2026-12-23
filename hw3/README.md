# HW3: Sistema IoT nel cloud con controllo remoto

Consegna: https://valentinopeluso.github.io/ECAI27/homework/homework-3.html
Scadenza: **15 gennaio 2027, 23:59**. Divisione del lavoro e regole: [../COLLABORAZIONE.md](../COLLABORAZIONE.md).

Il Raspberry invia temperatura e umidità via MQTT, il bridge su Deepnote le salva su Redis, e un'API REST permette di leggerle e di cambiare la configurazione del Pi a distanza.

```text
edge_node.py (Pi) --telemetry--> bridge.ipynb --> Redis Cloud <-- rest_server.ipynb <--HTTP-- dashboard.ipynb
       ^                                                               |
       +-------------------- config/<mac> (MQTT) ----------------------+
```

| Es. | Cosa | File | Chi | Base di partenza | Punti |
|---|---|---|---|---|---|
| 1 | Telemetria via MQTT e ricezione della config | `edge_node.py` | Davide | lab 2 + lab 6 es. 1 | 1,5 |
| 2 | Da MQTT a Redis: TimeSeries, meta, allarmi | `bridge.ipynb` | Davide | subscriber del lab 6 | 1,5 |
| 3 | 4 endpoint CherryPy | `rest_server.ipynb` | Gianmaria | lab 6 es. 4 | 2 |
| 4 | Test ad anello chiuso e grafici | `dashboard.ipynb` | Gianmaria | lab 6 es. 3 | 1 |
| | Report: metodo HTTP e motivazione per endpoint | `report/HW3_GroupN.tex` | Gianmaria | | |

Report proposto: `GET` per `/status`, `/stats` e `/alerts`, perché sono letture sicure e idempotenti. `PUT` per `/config`, perché sostituisce in modo idempotente la configurazione di una risorsa esistente.

## Cartella

```text
hw3/
├── edge_node.py          # consegna (es. 1), gira sul Pi
├── bridge.ipynb          # consegna (es. 2), Deepnote
├── rest_server.ipynb     # consegna (es. 3), Deepnote, porta 8080
├── dashboard.ipynb       # consegna (es. 4), Deepnote
├── report/HW3_GroupN.tex
├── requirements.txt
└── tools/                # solo per lo sviluppo, non si consegnano
    ├── common.py         # legge .env, topic, client Redis/MQTT
    ├── fake_device.py    # dispositivo finto: --mode redis | --mode mqtt | --cleanup
    ├── send_config.py    # pubblica a mano un messaggio di config
    ├── mqtt_monitor.py   # stampa tutto ciò che passa su ecai27/group<N>/#
    └── package.sh        # GROUP=<n> -> HW3_Group<n>.zip
```

## Sviluppo in parallelo

```bash
cp ../.env.example ../.env       # una volta, poi compilare (ECAI_GROUP, REDIS_*)
pip install -r requirements.txt

python3 tools/mqtt_monitor.py                    # in un terminale: vedi tutto il traffico
python3 tools/fake_device.py --mode redis        # Gianmaria: popola Redis per REST e dashboard
python3 tools/fake_device.py --mode mqtt         # Davide: prova il bridge senza Pi
python3 tools/send_config.py --mac 0xfa4e00000001 --interval 2 --threshold 22.5   # Davide: prova edge_node / fake
```

Il dispositivo finto usa il MAC `0xfa4e00000001`, quindi non si sovrappone al Pi reale. Il formato della config ricevuta e i controlli applicati sono gli stessi di `edge_node.py`.

**Su Deepnote:**
- Bridge e server stanno nello stesso progetto di gruppo e leggono le credenziali dalle variabili d'ambiente.
- Per il server: *Machine → Incoming connections*.
- La dashboard usa `REST_BASE_URL` (URL pubblico, oppure `http://localhost:8080` nello stesso progetto) e `DEVICE_MAC`.

## Incongruenze nella consegna (domande aperte)

- **Intervallo a 1 secondo.** La dashboard chiede `sampling_interval = 1`, ma `/config` accetta solo valori da 2 a 30: se il server segue la specifica, risponde 400. `rest_server.ipynb` segue la specifica (`MIN_SAMPLING_INTERVAL = 2`, una costante sola da cambiare) in attesa della risposta del docente.
- **`window_sec=30`.** Compare nella dashboard, ma `/stats` prevede solo `limit`. Il server segue la specifica (`limit`, default 10) e accetta in più `window_sec` come parametro facoltativo, che aggrega i campioni degli ultimi N secondi. Così funzionano entrambe le letture.
- **Grafici.** I grafici del passo 4 richiedono la serie grezza, mentre l'API espone solo aggregati. La dashboard la legge da Redis con `ts().range`.

## Checklist di consegna

- [ ] `ECAI_GROUP` impostato al numero vero in `edge_node.py` e nei tre notebook (`package.sh` avvisa se è rimasto `N`).
- [ ] Prova finale con il Pi reale: `edge_node.py`, bridge e server attivi, `dashboard.ipynb` eseguita e salvata con gli output.
- [ ] Tolte "Team notes" e `TODO`. Nessuna password nei file: si usano le variabili d'ambiente.
- [ ] Tabella dei metodi HTTP nel report, `HW3_Group<n>.pdf` in `report/`.
- [ ] `GROUP=<n> ./tools/package.sh`, poi mail.
