#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
export PYROMIND_SANDBOX_ACTOR_URL="${PYROMIND_SANDBOX_ACTOR_URL:-http://127.0.0.1:8081}"
: "${PYROMIND_SANDBOX_ACTOR_TARGET:?请先 export 个人 atespace/actor}"
if [[ ! -f start_inference.sh ]]; then
  echo "请把 start_actor_dev.sh 与个人的 start_inference.sh 放在同一目录。" >&2
  exit 1
fi

actor_url="${PYROMIND_SANDBOX_ACTOR_URL%/}"
deadline=$((SECONDS + 30))
status=""
while (( SECONDS < deadline )); do
  if status="$(curl --noproxy 127.0.0.1,localhost -s --connect-timeout 1 \
    --max-time 2 -o /dev/null -w '%{http_code}' \
    -H "ate-target-actor: ${PYROMIND_SANDBOX_ACTOR_TARGET}" "${actor_url}/readyz")"; then
    case "${status}" in
      2??)
        echo "远端沙箱 ${PYROMIND_SANDBOX_ACTOR_TARGET} 已就绪，启动 start_inference.sh。"
        PYROMIND_PI_TERMINAL_BACKEND=sandbox exec bash ./start_inference.sh
        ;;
      401|403)
        echo "Actor 就绪检查未获授权（HTTP ${status}）。" >&2
        exit 1
        ;;
    esac
  else
    status=""
  fi
  sleep 1
done

if [[ -z "${status}" ]]; then
  echo "Actor 路由 ${actor_url} 无响应，请检查独立转发 supervisor。" >&2
else
  echo "Actor ${PYROMIND_SANDBOX_ACTOR_TARGET} 未就绪（HTTP ${status}）。" >&2
fi
exit 1
