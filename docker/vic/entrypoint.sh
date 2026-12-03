#!/bin/bash
# Copy the lecture files into the student's work folder (once), then start Pluto.
set -euo pipefail

WORK=/work
NOTEBOOK=${NOTEBOOK:-09_model_calibration.jl}

if [ ! -w "$WORK" ]; then
    echo "ERROR: $WORK is not writable by this container user ($(id -u))."
    echo "On Linux, add  --user \$(id -u):\$(id -g)  (Docker) or  --userns=keep-id  (Podman)."
    exit 1
fi

# Never overwrite a student's existing notebook: their work lives in /work
if [ ! -f "$WORK/$NOTEBOOK" ]; then
    cp /opt/cee690/"$NOTEBOOK" "$WORK/"
    echo "Copied a fresh $NOTEBOOK into your work folder."
fi
mkdir -p "$WORK/data"
for f in /opt/cee690/data/*; do
    [ -e "$WORK/data/$(basename "$f")" ] || cp "$f" "$WORK/data/"
done

cat <<EOF

=====================================================================
  CEE690A Lecture 9 is starting (about a minute).
  Open the link Pluto prints below, the one that looks like
      http://localhost:1234/?secret=...
  (copy the whole link; the secret keeps other websites out).
  Your notebook is saved in the folder you mounted at /work.
  Stop with Ctrl+C (or: docker compose down).
=====================================================================

EOF

cd "$WORK"
# Pluto's access secret stays ON: publishing on 127.0.0.1 keeps other computers out,
# the secret keeps other websites (running in the student's own browser) out.
exec julia -e '
    import Pluto
    Pluto.run(
        host = "0.0.0.0",
        port = 1234,
        launch_browser = false,
        root_url = "http://localhost:1234/",   # printed link must say localhost, not 0.0.0.0
        notebook = joinpath("/work", ENV["NOTEBOOK"]),
    )'
