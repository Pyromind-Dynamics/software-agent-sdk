#!/usr/bin/env bash
set -euo pipefail


# Use the caller's routing and cluster settings when provided.
if [[ -z "${KUBECONFIG:-}" ]]; then
export KUBECONFIG="$(cat <<'YAML'
apiVersion: v1
clusters:
- cluster:
    server: https://nlb-n79lqblow7vos478jv.cn-shanghai.nlb.aliyuncsslb.com:6443
    certificate-authority-data: LS0tLS1CRUdJTiBDRVJUSUZJQ0FURS0tLS0tCk1JSUR2VENDQXFXZ0F3SUJBZ0lJQWY2Q0E1MEFESVF3RFFZSktvWklodmNOQVFFTEJRQXdRREVSTUE4R0ExVUUKQ2hNSWFHRnVaM3BvYjNVeEZqQVVCZ05WQkFzVERXRnNhV0poWW1FZ1kyeHZkV1F4RXpBUkJnTlZCQU1UQ210MQpZbVZ5Ym1WMFpYTXdJQmNOTWpZd09ERXdNRGN4T0RBd1doZ1BNakExTmpBNE1ESXdOekl6TWpkYU1FQXhFVEFQCkJnTlZCQW9UQ0doaGJtZDZhRzkxTVJZd0ZBWURWUVFMRXcxaGJHbGlZV0poSUdOc2IzVmtNUk13RVFZRFZRUUQKRXdwcmRXSmxjbTVsZEdWek1JSUJJakFOQmdrcWhraUc5dzBCQVFFRkFBT0NBUThBTUlJQkNnS0NBUUVBeHZEeQp6SVVnMUF3QVhqc2hyMEp5Rmc4LzBXdk0wcEt4SW5jUzZwU3FBTlI5YjczdmRnVmxyZnp1T1IrYjRXaFNqOGljClJXVGJncUJUdWM3dHlXdjFHVjlBZm12Vm5RMFJ1YngvVkRGRUJvSktDM1RwOTlkbWhqRGhwNlZxUGt2Z2d2S2MKQlN5VGVYVnZMTU9yT3VWeGQrbHNzRzFRcjlhQlRaYlhrN25rak1vMEx2OWpjNHIzWlVkT0hZY0JwTGtRbk9wSgpYTjN2TjdQbElJcXp1TlRiSktIeVEwcDRWSmdIcmFaVkpHWmlMZUJBV1hEd1hUb0MvSjBuZnZDODh3WS9XZFhKCmhWSVdVcll3M2RoQk9UWFZNUjlDei9QVkNvUzZFQkQ4aVBHZStVZ2hPUWFvK2liR2NweERaekFyMmExWFBGekwKS2lkTlEwV2hCMUhEMXc3aVV3SURBUUFCbzRHNE1JRzFNQTRHQTFVZER3RUIvd1FFQXdJQ3JEQVBCZ05WSFJNQgpBZjhFQlRBREFRSC9NQjBHQTFVZERnUVdCQlRaSHRlQkExbzR3dDhtM1FQUXg2bUFwcisycmpBOEJnZ3JCZ0VGCkJRY0JBUVF3TUM0d0xBWUlLd1lCQlFVSE1BR0dJR2gwZEhBNkx5OWpaWEowY3k1aFkzTXVZV3hwZVhWdUxtTnYKYlM5dlkzTndNRFVHQTFVZEh3UXVNQ3d3S3FBb29DYUdKR2gwZEhBNkx5OWpaWEowY3k1aFkzTXVZV3hwZVhWdQpMbU52YlM5eWIyOTBMbU55YkRBTkJna3Foa2lHOXcwQkFRc0ZBQU9DQVFFQUhVMW9sMmk5N1RHbHNYQUt5bUIrCkZjbDdTaDVTbWtic3J6U2Z1Qmt0MlNhaDhyRWdPR2tDOHlUa09EZzBrbGx2K3RJQ2l5cDVIVVBRQjhXc2hYYkoKQ1VReFpjOTE4b0xFY1dGNjR4WmlGNis4TzU2cGplYjdjbnA2STlZN1hDTHg4SVlYREt4eU9sYTd1V002clAzRQo1WTBPcGpHamRvczUwZEpkUzdHekRZcFZid3Q2MVlYY2EvTVZnd3Y5QVc3c05EMGJDVnAreTd1RXR0WFJMTTFyClBjUmVmQ0l1ck40MWtja3doNi9HYVRpM1hLZE94R3ZRQkZBTkVCcHRjakJkdVhWK0pZemFLMTJwZGVQNndTZUEKZm9UaVJvcUU1d01RUWEySzEyMGE2bk1MU244c0NVdytUeTFKcGdMVUFiSUc1VzNHcS9qTC84RXgwU3YvRm5DMQplQT09Ci0tLS0tRU5EIENFUlRJRklDQVRFLS0tLS0K
  name: kubernetes
contexts:
- context:
    cluster: kubernetes
    user: "214876195400947478"
  name: 214876195400947478-c44cc2de178ed4523abaa5f6d65fb0f00
current-context: 214876195400947478-c44cc2de178ed4523abaa5f6d65fb0f00
kind: Config
preferences: {}
users:
- name: "214876195400947478"
  user:
    client-certificate-data: LS0tLS1CRUdJTiBDRVJUSUZJQ0FURS0tLS0tCk1JSUR6akNDQXJhZ0F3SUJBZ0lJQWtEV1JiTUFESUV3RFFZSktvWklodmNOQVFFTEJRQXdRREVSTUE4R0ExVUUKQ2hNSWFHRnVaM3BvYjNVeEZqQVVCZ05WQkFzVERXRnNhV0poWW1FZ1kyeHZkV1F4RXpBUkJnTlZCQU1UQ210MQpZbVZ5Ym1WMFpYTXdIaGNOTWpZeE1qRTNNREl5T0RBd1doY05Nall4TWpJd01ESXpNekE1V2pBL01SVXdFd1lEClZRUUtFd3h6ZVhOMFpXMDZkWE5sY25NeENUQUhCZ05WQkFzVEFERWJNQmtHQTFVRUF4TVNNakUwT0RjMk1UazEKTkRBd09UUTNORGM0TUlJQklqQU5CZ2txaGtpRzl3MEJBUUVGQUFPQ0FROEFNSUlCQ2dLQ0FRRUF2M1BZVncyZQpVajhFK0NmUncyaDhJR0RBMlhNWEY2RE9xOWFJTVY2Y1cyN1B3NXZsWUZ4MFgyZTFGc0kzaTNwcThhK1A4a1JMCmNkay94YXQreWZwWHlBdXI0Y0tlb09PdEFtdlBvbGhRKzJZalp6bHVWYUFXeENWSDV5UjRuNFUwVHJLcnlBZ1IKc3hlS1pzMnNoZEphTkZ4U0lYRWJZQ0VEU0RxL1ZGTDVzS24wazhQN09KRS9TTW1SSXpVaks1Z1Jlall5NWNtcgppTGc3NUMwWCtvb3lCYXFGVGpyTTZRcVo1cFJwSWZYRDhaY0tMNnhoejRsZHhmUlQ1SmpINjk3Vjg4cmcvV09VClRsdlNLQjkwQ1R1MnB0UkdtL0c1QTFweU83OGJGKzBYNjBYNGxnZTRUWHJEdTJ5QWxybUVkeTkwNU1zWnI2OSsKY2pjMnJIaFlpRWJ3N3dJREFRQUJvNEhNTUlISk1BNEdBMVVkRHdFQi93UUVBd0lIZ0RBVEJnTlZIU1VFRERBSwpCZ2dyQmdFRkJRY0RBakFNQmdOVkhSTUJBZjhFQWpBQU1COEdBMVVkSXdRWU1CYUFGTmtlMTRFRFdqakMzeWJkCkE5REhxWUNtdjdhdU1Ed0dDQ3NHQVFVRkJ3RUJCREF3TGpBc0JnZ3JCZ0VGQlFjd0FZWWdhSFIwY0RvdkwyTmwKY25SekxtRmpjeTVoYkdsNWRXNHVZMjl0TDI5amMzQXdOUVlEVlIwZkJDNHdMREFxb0NpZ0pvWWthSFIwY0RvdgpMMk5sY25SekxtRmpjeTVoYkdsNWRXNHVZMjl0TDNKdmIzUXVZM0pzTUEwR0NTcUdTSWIzRFFFQkN3VUFBNElCCkFRQnY2U2FRWEdhdENYZ3VtblUzeHJYb0tpMjQyd0N1c05jSytURkZlR2tjazhjWHNCVllkTG5TNVk0WU40dHYKT2NtTWx6S1dxSk5CTy9TTWRqSENmWEpBN3h0aFVaSlZ4dmk5V1ZTTTVXbXQzcFA3c1ZYQ2ZkTWg0T3ZtYk5QOAorTHRWSktOWHhwVEJwQ1dNWEdDU1Zlb2ljazc1dHpLdm0ySmNyUWtsQlFNWHNBRFBDYnA0NDcrbG03ejR1cXhLCnROSjZtL3lWUFBJU0ZwRGRJNmlOQVNhVlBLdXg3ZkF1cTl1SUxkVjY3d3NEMDdkOG5zYkZZU1ZUWVBRQ3BmNmkKOWFybXNCaFdXM1ZTWnU1MGpTQU14eWdWRXk5dG9ERG1LanZ1UmYyZW1Cc3JKd0lVNnE3eExSMlJKbXdPWlpsNAp4MmZZZ0hEWHdOWHJ4WU82SzFVVXRUc2IKLS0tLS1FTkQgQ0VSVElGSUNBVEUtLS0tLQo=
    client-key-data: LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQpNSUlFb3dJQkFBS0NBUUVBdjNQWVZ3MmVVajhFK0NmUncyaDhJR0RBMlhNWEY2RE9xOWFJTVY2Y1cyN1B3NXZsCllGeDBYMmUxRnNJM2kzcHE4YStQOGtSTGNkay94YXQreWZwWHlBdXI0Y0tlb09PdEFtdlBvbGhRKzJZalp6bHUKVmFBV3hDVkg1eVI0bjRVMFRyS3J5QWdSc3hlS1pzMnNoZEphTkZ4U0lYRWJZQ0VEU0RxL1ZGTDVzS24wazhQNwpPSkUvU01tUkl6VWpLNWdSZWpZeTVjbXJpTGc3NUMwWCtvb3lCYXFGVGpyTTZRcVo1cFJwSWZYRDhaY0tMNnhoCno0bGR4ZlJUNUpqSDY5N1Y4OHJnL1dPVVRsdlNLQjkwQ1R1MnB0UkdtL0c1QTFweU83OGJGKzBYNjBYNGxnZTQKVFhyRHUyeUFscm1FZHk5MDVNc1pyNjkrY2pjMnJIaFlpRWJ3N3dJREFRQUJBb0lCQUNmZXFCNzQ1dytac0I4OQpxNkZXRVFOdElyd21DNWtRRS9vVkl5ZWszRXJ1T0xZenNRRHdRQXZlUFFnUVNpRHh6WE9uYkFLMzFqNVBUOGlLCmZrenhwWFl6ZUFmN3o2MFJ2T1hVTGRsUkt3d3ZxUS9HRmdRZTRwN1daTEx1RlhDaS9OR213NzlVYnRzcys5V00KMzNDKzdhb1p6OERISFR4WG82ZFhGS0VxNW5Temt6K0VRRldJMlUwY3o4YllnUnBTU1pwalJHVys5TFNoVTd6TApLT3NYc2pPbjU1bFdKMkNqL1E3SWVhVkFUQmJIdVpmT3UxL3BjME9vWDdFbVRWbHpKUGp0blBXaDFZWTcrZStVClpEcUN0RzR2RGo3OGFUOGxLZnFkL3R6K0xTdWpHMEg4QncrS0dhdmRHZGwwYmc1b1FSUjNpQzdDaktCK3dhTnEKKzFSMEw0RUNnWUVBOTlsSURQbnNVb29CRzJ2dlgrVVRpVGs2RUFTK25tV3Fhc2VRdERmSGdVbC9nWHRSM0RDUApmc1Q3QmRYdGplRTNpOEpmaEJJUkh0dWl2Wjc1ZzFua1QvL0hLWVFoWWd1Y0d5VUhscUoxcUJjS1ZKT3BLV0IwCmxQRFFQV2JVbG1FbFFBUm85c2ozZTREZllPeEJjeldIVnlvMVRmZFFLOWpqSk9rU0s3azl2UnNDZ1lFQXhiKysKM0EzYVhoUG0xSHYrZkdVUTZkcTBJWUp4ZnRCb21HekRURHYvRUk5QzBDNHdEZ0V5T0gyaG9oQnNJQVhNSVJscApVVStKU3Zsb0NIQWdXSzdIMVVIL0dzQm9zOEtTR0FpRzFqZ2dIS2FJU1djNGdCMFRUNlEzNnJEWjVCZ1QvSm1XCkx0ZnNjMVZ2VGcra0N6TnV6YWkzZU1VVGVzSHVTaVVBS0o0Z1BMMENnWUJoRmpRcklSdDVtYVdsWURwOGpmZUIKSVhHbEpMYW14WnhrQjVpZmY5b2V3dk8zZk44c0tibU1KdzFOMCtjaVZMNjFlSWFCN2JIWExLSXJOVUw0T1JZKwpZQ3RjRCs0andmaDhpWnpYWFB4SncveS85TGVuQmFtbFRrL0VQYXU0M0lVQzlyZEhOS0g5TnhaSm1VSnFKdVhGCk56dDZOdzZvbm1VYjZGQzkzK3BYVVFLQmdRQ3dqSXVMRGJjckRSdW1FM25XZDZrTkVGeUlHbHpYK3B1WGttc2UKa2VZY1U3czBBRGlaR0VwTkV5VU9leGo5MGc4NGNlYU1XTFZid2FZMitseDJzTHpxMGZ3L1Z3OWpobEJHc3I0bgpYWDZWOWJ4eHhIMDJMRDlFZUhvUHg0c1JVTW52V1BRenFFV0xodmhUdWpVY1p2UURHeUdLNm5DRXhjWElYcFp3CnJSUmRCUUtCZ0RrVFhoQm1JeG96YTFhZDdzREtvdmVScVVMSE5UbDFvNFQ4U2I4RmNZa0JkZXJ6SXlPL3F6YlYKY0lwQmhYWWpjV2pEOEtqSXFFMVRPLzhKZmxmOGs4M3BIUnBlaDVUdWlDVHhKcEhxb0cvZjVIZURRNWl3WjNqZwpEZzc2N3JYYmsxa3RiejY2L21iaFNCOU5wV2V4SUFrRGQ5UzZCdDU5UDBaREdVcmY2MHZrCi0tLS0tRU5EIFJTQSBQUklWQVRFIEtFWS0tLS0tCg==
YAML
)"
fi
export PYROMIND_SANDBOX_ACTOR_URL="${PYROMIND_SANDBOX_ACTOR_URL:-http://127.0.0.1:8081}"
export PYROMIND_SANDBOX_ACTOR_TARGET="${PYROMIND_SANDBOX_ACTOR_TARGET:-custom-user-1000063388/appv15}"

cd "$(dirname "${BASH_SOURCE[0]}")"
: "${PYROMIND_SANDBOX_ACTOR_URL:?请先 export 远端沙箱路由地址}"
: "${PYROMIND_SANDBOX_ACTOR_TARGET:?请先 export 个人 atespace/actor}"
export KUBECONFIG="${KUBECONFIG:-${HOME}/.kube/config}"
if [[ ! -f start_inference.sh ]]; then
  echo "请把 start_actor_dev.sh 与个人的 start_inference.sh 放在同一目录。" >&2
  exit 1
fi

actor_url="${PYROMIND_SANDBOX_ACTOR_URL%/}"
forward_pid=""
kubeconfig_temp=""
cleanup() {
  if [[ -n "${forward_pid}" ]]; then
    kill "${forward_pid}" 2>/dev/null || true
    wait "${forward_pid}" 2>/dev/null || true
  fi
  if [[ -n "${kubeconfig_temp}" ]]; then
    rm -f -- "${kubeconfig_temp}"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "${KUBECONFIG}" == *$'\n'* ]]; then
  mkdir -p .agent_tmp
  kubeconfig_temp="$(umask 077; mktemp "${PWD}/.agent_tmp/actor-kubeconfig.XXXXXX")"
  printf '%s' "${KUBECONFIG}" > "${kubeconfig_temp}"
  export KUBECONFIG="${kubeconfig_temp}"
fi

forward_actor() {
  local child="" failures=0
  trap 'exit 0' TERM INT
  trap 'if [[ -n "${child}" ]]; then kill "${child}" 2>/dev/null || true; wait "${child}" 2>/dev/null || true; fi' EXIT
  while true; do
    kubectl -n ate-system port-forward --address 127.0.0.1 svc/atenet-router 8081:80 &
    child=$!
    failures=0
    while kill -0 "${child}" 2>/dev/null; do
      sleep 5
      # Any HTTP response proves the tunnel is alive. Actor readiness can be
      # slow independently; reconnecting cannot repair that upstream state.
      if curl --noproxy 127.0.0.1,localhost -sS --connect-timeout 1 --max-time 10 \
        -o /dev/null "${actor_url}/healthz" 2>/dev/null; then
        failures=0
      else
        failures=$((failures + 1))
        if (( failures >= 3 )); then
          echo "Actor port-forward is unresponsive; reconnecting." >&2
          kill "${child}" 2>/dev/null || true
          break
        fi
      fi
    done
    wait "${child}" || true
    child=""
    echo "Actor port-forward exited; reconnecting in 2 seconds." >&2
    sleep 2
  done
}

if [[ "${actor_url}" == "http://127.0.0.1:8081" ]] &&
   ! curl --noproxy 127.0.0.1,localhost -s --connect-timeout 1 --max-time 2 \
     -o /dev/null "${actor_url}/healthz"; then
  mkdir -p .agent_tmp
  forward_actor > .agent_tmp/actor-dev-forward.log 2>&1 &
  forward_pid=$!
fi

ready=0
for attempt in {1..30}; do
  if curl --noproxy 127.0.0.1,localhost -fsS --connect-timeout 1 --max-time 2 -o /dev/null \
    -H "ate-target-actor: ${PYROMIND_SANDBOX_ACTOR_TARGET}" "${actor_url}/readyz" 2>/dev/null; then
    ready=1
    break
  fi
  if [[ -n "${forward_pid}" ]] && ! kill -0 "${forward_pid}" 2>/dev/null; then
    echo "转发失败，请查看 .agent_tmp/actor-dev-forward.log。" >&2
    break
  fi
  sleep 1
done
if [[ "${ready}" != 1 ]]; then
  echo "沙箱 ${PYROMIND_SANDBOX_ACTOR_TARGET} 未就绪，请检查路由、Actor 和 KubeConfig。" >&2
  exit 1
fi

echo "远端沙箱 ${PYROMIND_SANDBOX_ACTOR_TARGET} 已就绪，启动 start_inference.sh。"
PYROMIND_PI_TERMINAL_BACKEND=sandbox bash ./start_inference.sh