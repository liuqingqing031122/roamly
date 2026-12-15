#!/usr/bin/env bash
# Offline smoke test of the Docker setup (used locally and in CI).
#
# Builds both images and starts them as a separate compose project ("roamly-smoke",
# port 18080 by default, its own volume) with the placeholder values of .env.example,
# so a real .env and the real `roamly-data` volume are never touched. It makes no LLM,
# Nominatim, or website request: no run is created, only routing, Host checks, users,
# storage, and image contents are checked. The smoke project is removed at the end.
#
#   scripts/docker_smoke.sh            # ROAMLY_SMOKE_PORT=18081 to use another port
set -euo pipefail

cd "$(dirname "$0")/.."

export COMPOSE_PROJECT_NAME=roamly-smoke
export ROAMLY_ENV_FILE=.env.example
export ROAMLY_HTTP_PORT="${ROAMLY_SMOKE_PORT:-18080}"
BASE="http://127.0.0.1:${ROAMLY_HTTP_PORT}"
IMAGES=(roamly-backend:local roamly-frontend:local)

body="$(mktemp)"
failures=0

cleanup() {
    docker compose down --volumes --remove-orphans >/dev/null 2>&1 || true
    rm -f "$body"
}
trap cleanup EXIT

pass() { echo "ok   $1"; }
fail() {
    echo "FAIL $1"
    failures=$((failures + 1))
}

# check NAME EXPECTED_STATUS [BODY_PATTERN] -- CURL_ARGS...
check() {
    local name=$1 expected=$2 pattern=$3
    shift 4
    local status
    status="$(curl -s -o "$body" -w '%{http_code}' --max-time 10 "$@")" || status=000
    if [[ $status != "$expected" ]]; then
        fail "$name: HTTP $status, expected $expected"
    elif [[ -n $pattern ]] && ! grep -q -- "$pattern" "$body"; then
        fail "$name: HTTP $status, but the body has no '$pattern'"
    else
        pass "$name (HTTP $status)"
    fi
}

backend_exec() { docker compose exec -T backend "$@"; }

echo "== config and build"
docker compose config --quiet
docker compose build
docker compose up -d --wait --wait-timeout 180
pass "both containers are healthy"

echo "== frontend routes and /api proxy"
check "index page" 200 'id="root"' -- "$BASE/"
check "index page with Host: localhost" 200 'id="root"' -- -H "Host: localhost" "$BASE/"
check "BrowserRouter route gets index.html" 200 'id="root"' -- "$BASE/runs/20260101-000000-abcdef"
check "missing asset is a 404" 404 '' -- "$BASE/assets/does-not-exist.js"
check "/api/ reaches the backend" 404 '"run_not_found"' -- "$BASE/api/runs/does-not-exist"

echo "== Host header checks"
check "nginx refuses an untrusted Host" 400 '' -- -H "Host: evil.example" "$BASE/"
check "nginx refuses an untrusted Host on /api/" 400 '' -- -H "Host: evil.example" "$BASE/api/runs/x"
if grep -q "invalid_host" "$body"; then
    fail "the untrusted Host reached the backend instead of being refused by nginx"
fi
check "nginx refuses a request without Host" 400 '' -- --http1.0 -H "Host:" "$BASE/"
backend_status="$(backend_exec python -c '
import urllib.error, urllib.request
req = urllib.request.Request("http://127.0.0.1:8000/health", headers={"Host": "evil.example"})
try:
    urllib.request.urlopen(req, timeout=5)
    print("200")
except urllib.error.HTTPError as exc:
    print(exc.code, "invalid_host" in exc.read().decode())
')"
if [[ $backend_status == "400 True" ]]; then
    pass "backend LocalHostOnly still refuses an untrusted Host"
else
    fail "backend LocalHostOnly: got '$backend_status'"
fi

echo "== backend container"
bindings="$(docker inspect --format '{{json .HostConfig.PortBindings}}' "$(docker compose ps -q backend)")"
if [[ $bindings == "{}" || $bindings == "null" ]]; then
    pass "backend publishes no port to the host"
else
    fail "backend publishes ports: $bindings"
fi
for service in backend frontend; do
    uid="$(docker compose exec -T "$service" id -u | tr -d '\r')"
    if [[ $uid != "0" ]]; then pass "$service runs as uid $uid (not root)"; else fail "$service runs as root"; fi
done
cmd="$(docker image inspect --format '{{json .Config.Cmd}}' roamly-backend:local)"
if [[ $cmd == *'"--workers","1"'* ]]; then pass "backend uses one uvicorn worker"; else fail "backend command: $cmd"; fi
workdir="$(backend_exec pwd | tr -d '\r')"
[[ $workdir == /data ]] && pass "backend works in /data" || fail "backend works in '$workdir'"

echo "== persistent storage"
backend_exec sh -c 'mkdir -p .roamly_runs && echo smoke > .roamly_runs/smoke-marker'
pass "/data is writable by the backend user"
docker compose down
docker compose up -d --wait --wait-timeout 180
marker="$(backend_exec cat .roamly_runs/smoke-marker | tr -d '\r')" || marker=""
[[ $marker == smoke ]] && pass "data survives down/up" || fail "data was lost after down/up"

echo "== image contents (no secrets)"
for image in "${IMAGES[@]}"; do
    env_names="$(docker image inspect --format '{{range .Config.Env}}{{println .}}{{end}}' "$image" | cut -d= -f1)"
    if grep -q '^ROAMLY_' <<<"$env_names"; then fail "$image sets ROAMLY_* variables"; else pass "$image sets no ROAMLY_* variables"; fi
    if docker history --no-trunc --format '{{.CreatedBy}}' "$image" | grep -q -E 'ROAMLY_LLM_API_KEY|replace-with-your-api-key'; then
        fail "$image build history mentions the API key"
    else
        pass "$image build history has no API key"
    fi
    env_files="$(docker run --rm --entrypoint sh "$image" -c \
        'find / -xdev \( -name ".env" -o -name ".env.*" \) -not -path "/proc/*" 2>/dev/null' || true)"
    if [[ -z $env_files ]]; then pass "$image contains no .env file"; else fail "$image contains: $env_files"; fi
done
app_files="$(docker run --rm --entrypoint sh roamly-backend:local -c 'ls -A /app | tr "\n" " "')"
if [[ $app_files == ".venv pyproject.toml src uv.lock " ]]; then
    pass "backend /app holds only the project and its environment"
else
    fail "backend /app holds: $app_files"
fi

echo
if ((failures > 0)); then
    echo "$failures check(s) failed"
    docker compose logs --tail 50 || true
    exit 1
fi
echo "All Docker smoke checks passed."
