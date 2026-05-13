REMOTE_HOST := ou
REMOTE_DIR  := /home/tklee/sionna-lecture
COMPOSE     := docker compose -f docker/docker-compose.yml

.PHONY: help sync build up down restart logs ps ssh smoke test port nuke \
        download-dataset train-radiounet train-bg train-log train-status train-kill \
        infer-test

help:
	@echo "Targets:"
	@echo "  sync     rsync local repo -> $(REMOTE_HOST):$(REMOTE_DIR)"
	@echo "  build    docker compose build on $(REMOTE_HOST)"
	@echo "  up       docker compose up -d on $(REMOTE_HOST)"
	@echo "  down     docker compose down on $(REMOTE_HOST)"
	@echo "  restart  down + up"
	@echo "  logs     follow streamlit logs"
	@echo "  ps       container status"
	@echo "  ssh      bash inside the running container"
	@echo "  smoke    run scripts/smoke_test.py inside the container"
	@echo "  test     pytest -v inside a fresh container"
	@echo "  port     ssh port-forward 8501 -> localhost (keep terminal open)"
	@echo "  nuke     down + remove image (forces full rebuild)"
	@echo ""
	@echo "RadioUNet (Reframing page):"
	@echo "  download-dataset   pull RadioMapSeer (~3 GB) into assets/radiomapseer/"
	@echo "  train-radiounet    train RadioUNet, save weights to assets/radiounet.pt"
	@echo "  train-bg           launch training detached on the server (survives logout)"
	@echo "  train-log          tail the background-training log"
	@echo "  train-status       show the training PID + GPU usage"
	@echo "  train-kill         stop the background training"
	@echo "  infer-test         run a quick CLI inference test → assets/radiounet_test.png"

sync:
	rsync -avz --delete \
		--exclude-from=.rsyncignore \
		./ $(REMOTE_HOST):$(REMOTE_DIR)/

build:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) build"

up:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) up -d"

down:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) down"

restart: down up

logs:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) logs -f --tail=200"

ps:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) ps"

ssh:
	ssh -t $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec app bash"

smoke:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec -T app python scripts/smoke_test.py"

# Run pytest in a one-shot container — no dependency on `make up`. Extra args
# pass through verbatim:  make test ARGS='-k environment'
test:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) run --rm -T app pytest -v $(ARGS)"

port:
	@echo "Forwarding $(REMOTE_HOST):8501 -> localhost:8501  (Ctrl-C to stop)"
	ssh -N -L 8501:localhost:8501 $(REMOTE_HOST)

nuke:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) down --rmi local --volumes --remove-orphans"

# --- RadioUNet pipeline (inside container) ---------------------------------
# `ssh -t` allocates a pseudo-TTY so Ctrl+C propagates through ssh →
# docker exec → python; without it the python process keeps running on
# the server after a local Ctrl+C.
download-dataset:
	ssh -t $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec app python scripts/download_radiomapseer.py"

# Pass extra args verbatim: `make train-radiounet ARGS='--epochs 10 --max-samples 2000'`
train-radiounet:
	ssh -t $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec app python scripts/train_radiounet.py $(ARGS)"

# Emergency: kill the training process if a Ctrl+C didn't propagate.
train-kill:
	ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec -T app pkill -f train_radiounet" || true
	@echo "✓ train_radiounet processes (if any) killed."

# --- Background training (survives ssh disconnect) -------------------------
# `docker compose exec -d` detaches the spawned process from this terminal,
# `python -u` keeps stdout unbuffered so the log file ticks in near-realtime,
# and we redirect both streams into assets/ which is volume-mounted (= readable
# from the host too). Existing run is left alone — call `make train-kill` first
# if you want to restart.
train-bg:
	@ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec -T app pgrep -f train_radiounet" >/dev/null 2>&1 \
		&& echo "✗ training is already running. Run 'make train-kill' first." \
		|| ( \
			ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec -d app sh -c 'python -u scripts/train_radiounet.py $(ARGS) > /workspace/assets/radiounet_train.log 2>&1'" \
			&& echo "✓ training launched in background on $(REMOTE_HOST)." \
			&& echo "  follow log : make train-log" \
			&& echo "  status     : make train-status" \
			&& echo "  stop       : make train-kill" \
		)

# Tail the live log. Ctrl+C here just stops tailing; training keeps running.
train-log:
	ssh -t $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec app tail -f /workspace/assets/radiounet_train.log"

# Show running training processes (or 'not running' if none).
train-status:
	@ssh $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec -T app pgrep -af train_radiounet" \
		|| echo "(no training process running)"
	@ssh $(REMOTE_HOST) "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader" 2>/dev/null \
		| sed 's/^/GPU: /' || true

# Quick CLI inference test — runs even while training is in progress.
# Produces a 4-panel PNG at assets/radiounet_test.png. Pass --sample-idx /
# --num-samples via ARGS just like the training target.
infer-test:
	ssh -t $(REMOTE_HOST) "cd $(REMOTE_DIR) && $(COMPOSE) exec app python scripts/infer_radiounet.py $(ARGS)"
