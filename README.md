# CEE690A Lecture 9: running the VIC notebook on your own computer

Everything for Lecture 9 comes packaged in one container: Julia, Pluto, the VIC 4.2 model, and the basin data. You open the notebook in your browser as usual. Nothing gets installed on your computer except the container tool.

## 1. Install a container tool (once)

Install **one** of these:

- **Docker Desktop**: <https://www.docker.com/products/docker-desktop/> (free for education). On Windows, accept the default "Use WSL 2" option. Docker sets it up for you; you never need to open WSL yourself.
- **Podman Desktop**: <https://podman-desktop.io/>. Follow its first-run setup to create a "Podman machine".

Start the app once and wait until it reports that it is running.

## 2. Start the notebook

Make a folder for the course, e.g. `cee690`. Open a terminal there:
- **Windows:** PowerShell, then `cd` to the folder.
- **Mac:** Terminal, then `cd` to the folder.

Create the folder that will hold your work (once; Podman will not create it for you):

```
mkdir cee690-work
```

Then run:

```
docker run --rm -p 127.0.0.1:1234:1234 -v "${PWD}/cee690-work:/work" ghcr.io/kandread/cee690a-vic:fa26
```

(With Podman, type `podman` instead of `docker`.)

The first time, this downloads the image (a few GB, so do it **before class** on a good connection). After a short wait the terminal prints a link like

```
http://localhost:1234/?secret=AbCd1234
```

Copy the **whole** link, including `?secret=...`, into your browser. The secret is new each time you start the container.

Alternatively, save [`compose.yaml`](compose.yaml) into the folder and run `docker compose up` (not `up -d`: you need to see the link).

## 3. Your work

- Your notebook is saved in the `cee690-work` folder, next to its `data` folder and the VIC `output` folder. Edits are saved there automatically, so they survive restarts.
- Running the command again reopens *your* copy. To start over, rename or delete `cee690-work/09_model_calibration.jl`.
- To submit, upload `cee690-work/09_model_calibration.jl` to Canvas.

## 4. Stopping

Press **Ctrl+C** in the terminal (or `docker compose down`).

## Troubleshooting

- **"port is already allocated"**: another program is using port 1234. Change the first number, e.g. `-p 127.0.0.1:8888:1234`, and change `1234` to `8888` in the printed link.
- **Linux, "is not writable"**: add `--user $(id -u):$(id -g)` (Docker) or `--userns=keep-id` (Podman) after `run`.
- **Keep `127.0.0.1:` in the port option.** Without it, anyone on the campus network could reach your notebook server.
- **"Secret required" / blank page**: you opened `http://localhost:1234` without the `?secret=...` part. Use the full link from the terminal.
