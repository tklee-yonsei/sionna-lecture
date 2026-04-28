REMOTE_HOST := ou
REMOTE_DIR  := /home/tklee/sionna-lecture
COMPOSE     := docker compose -f docker/docker-compose.yml

.PHONY: help sync build up down restart logs ps ssh smoke test port nuke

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
