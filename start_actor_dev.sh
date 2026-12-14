#!/usr/bin/env bash
set -euo pipefail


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
    client-certificate-data: LS0tLS1CRUdJTiBDRVJUSUZJQ0FURS0tLS0tCk1JSUR6akNDQXJhZ0F3SUJBZ0lJQWo5S0tXb0FESXd3RFFZSktvWklodmNOQVFFTEJRQXdRREVSTUE4R0ExVUUKQ2hNSWFHRnVaM3BvYjNVeEZqQVVCZ05WQkFzVERXRnNhV0poWW1FZ1kyeHZkV1F4RXpBUkJnTlZCQU1UQ210MQpZbVZ5Ym1WMFpYTXdIaGNOTWpZeE1qRTBNREl5TVRBd1doY05Nall4TWpFM01ESXlOak0wV2pBL01SVXdFd1lEClZRUUtFd3h6ZVhOMFpXMDZkWE5sY25NeENUQUhCZ05WQkFzVEFERWJNQmtHQTFVRUF4TVNNakUwT0RjMk1UazEKTkRBd09UUTNORGM0TUlJQklqQU5CZ2txaGtpRzl3MEJBUUVGQUFPQ0FROEFNSUlCQ2dLQ0FRRUFvb29BTmNXZApTakw3d2xPdlZxL2lNYzduVU5jOUE5QjBLQmFyTEx5UE8rZDJSVzJHbVpXN3BtbDVRRFNxREV3aVBmZ0NCNXNnClQxZlF3d0hZRk9PU2N6VlM0VXhJL24zRmZ3ZG9tMmFLclVXVzNlYkhCUHFRUEVZaVJXNGVGaW56OWlIN0VmcWgKTTRtSmUvNHBvZFRFdGpQeEwrZUxpenZydkF3ZkJTWGVuSUNZK2FIcFcvU3M4SWFmT2hvZDZhNGc5WTE5YkJNVAovYzJlOWVuRHpxRFZIK1ZRcHZlWW91QklMcHduaVJodUI5VnBpSHhpWUNEb284Q3dxTWRCcmplRlJJODU4ZmRjCkFaS0N4QThzc0ZFMDZzb1hQSEV2RnpucjVrSk9rVW5qa3pOUFZpR3I0Y2doa012MExzRVZSOWFhSjhwbmVSb0oKRVZuY3ZFN2paTDA3VXdJREFRQUJvNEhNTUlISk1BNEdBMVVkRHdFQi93UUVBd0lIZ0RBVEJnTlZIU1VFRERBSwpCZ2dyQmdFRkJRY0RBakFNQmdOVkhSTUJBZjhFQWpBQU1COEdBMVVkSXdRWU1CYUFGTmtlMTRFRFdqakMzeWJkCkE5REhxWUNtdjdhdU1Ed0dDQ3NHQVFVRkJ3RUJCREF3TGpBc0JnZ3JCZ0VGQlFjd0FZWWdhSFIwY0RvdkwyTmwKY25SekxtRmpjeTVoYkdsNWRXNHVZMjl0TDI5amMzQXdOUVlEVlIwZkJDNHdMREFxb0NpZ0pvWWthSFIwY0RvdgpMMk5sY25SekxtRmpjeTVoYkdsNWRXNHVZMjl0TDNKdmIzUXVZM0pzTUEwR0NTcUdTSWIzRFFFQkN3VUFBNElCCkFRQ0JBdHRkblVHcEN1L0wwaFdZNkVlYjJ6d2Q2SUQ3Mm9LMGErUFBBUUxSR1o4ekpIOHliMUtEQlJMOFBBVTUKZHI0RDkxdTNQZFdWeEZRZzJNazZGdExrRVdrY3VBNklYdkFNT21hVmZpSWNnelFiSmdnV2h4WEFVZFNoQUJ4TQoxZUdwMkNicXBlMWlLQ3k5VGd3NTRlUG82bTVxWXpYdnpTTWdpbG5hZlVSWm1oTGRkcXQzT250RU5lbE9EdlhNCm4zREF2ZmN6UGw3T3JVeDFoN2FueURIOTE3Sy9CRjdxQzFIZnB4L2dhdkhoK2pVSlplVWM5bUNudmpXSmJxUnIKazRWQUdvWmI5clA2eU93dHEvRVpXc2s0U1hnemJnaWlEWjg2dk5FczdBczVSRjY5YWxnMWxENEJnUCtwSGFZZApmdDNaUVJTYXliNmJGajR1M2J4dmp0YmYKLS0tLS1FTkQgQ0VSVElGSUNBVEUtLS0tLQo=
    client-key-data: LS0tLS1CRUdJTiBSU0EgUFJJVkFURSBLRVktLS0tLQpNSUlFcFFJQkFBS0NBUUVBb29vQU5jV2RTakw3d2xPdlZxL2lNYzduVU5jOUE5QjBLQmFyTEx5UE8rZDJSVzJHCm1aVzdwbWw1UURTcURFd2lQZmdDQjVzZ1QxZlF3d0hZRk9PU2N6VlM0VXhJL24zRmZ3ZG9tMmFLclVXVzNlYkgKQlBxUVBFWWlSVzRlRmluejlpSDdFZnFoTTRtSmUvNHBvZFRFdGpQeEwrZUxpenZydkF3ZkJTWGVuSUNZK2FIcApXL1NzOElhZk9ob2Q2YTRnOVkxOWJCTVQvYzJlOWVuRHpxRFZIK1ZRcHZlWW91QklMcHduaVJodUI5VnBpSHhpCllDRG9vOEN3cU1kQnJqZUZSSTg1OGZkY0FaS0N4QThzc0ZFMDZzb1hQSEV2RnpucjVrSk9rVW5qa3pOUFZpR3IKNGNnaGtNdjBMc0VWUjlhYUo4cG5lUm9KRVZuY3ZFN2paTDA3VXdJREFRQUJBb0lCQVFDY3JIRXZZK0VOMkw4Ywp2aFhSZFpDUGVtVTJZNE1JM2pKWlFpQ1Y2dHdXWGpKL0VlZ2d1MWc2UElrSC9ydTdSdGZxNjlqcEEvck5BRlRXCjVEd3BSb093VWNJbU1hWmF5VmxKN1JaRVZUOXZiaGpTcE5WS1Uwd2REVzJUaDJXdzc1ZWR0WHVTQlFqRjZObUIKajZrSnVWSTBYelVwZkFQaW5rdkk0OVl5M0NJTXI4OStxOTltTzZqWEc2S0piV1pTWnVzc0NFcXB4VzJtcHZneApwbHJ4ZHJyWDJQOHIzbDYwTnc2enFFc1RoVVQySCtLdGhDMWU0bk5NY25lSFlKVWloc3VGZWNDZDYzZDB0ZncyCk5SVC8zNGNRYmY3ZndHVmdPd1V2SVpFVEhNcHloUGl5RUg2NENDUE4yWHg0R200WE9hejFRTXJIN2trYUZKTVoKUEVSTE1lc2hBb0dCQU00Y0VKNVd1S1F0NzN3WExtQWVmRk8rNlhZNG1oSDlZcnpjVUlHdGJyM2REM0RRL1gxOQpZVDdQaGRId3Q3OEx6WGJUMGJaTDRLYjlaanpGR2hPQlZiRExTUDlBdjh5MHFGTCtPbTZaVWsxUXRod3M1eU9BCll1Z3BtNVBBLzhnWFV6QjA1WWQ2VUhZU0w2NEdZU2UvVDIyT0JBdlZ4MFErOVlnODlLNHZNbjY5QW9HQkFNbmkKQXZhZnlCOVFGVUlrSzFWR09LSy9qTlphVTdZc0dhVVJZdDlRNU9IOFNwcS9IWEx4cXFsTk9td2NmRVZBUVJtcgpEeGlLeHZOSHd6TXdYVHRqelFwemN5dWFNdXNRR3plZUZGNXV0RS9Zd2JnZnE3MmVNbyt5OW9OYmdkUjg5c0NvCkcybGYxbG43N0NtT3JiM25DQmJlS0JIcHpIL2xpNFUzYnJUNTdndFBBb0dBUEsycWZ0TU5ITmloTHFrc2NBUEoKbW1ZVUdVZmtvL016QkdMZ0dLMVVjdlVIdkxEcVQrMS9tWnhDeTJIUTFwL0U1M3pJdXFCd0RQbUJCZGNKTEVEaApWMkVocG5RTGcxcVVTNHFvN1RLYU5rVFN1RXpINTMyK29KYlBSSnFITXdNYTdLTWRoOXNNb1JZTmozQTFYaHhHCloveHRXSWFoV1lnbmhPcGRKb0tpblFrQ2dZRUF4SGsrRXhEN3JXVzkycW5pdGxIcDZwSHJHZTI4akkyc3c1WUIKR0g3YzBnWThBUkJBTTg1NEhkNTRIaUUyM0JxbGdMcVdyWGJhR29mYnRDUzhoNEVnV3F4ekNKdEFOTDV2RHBpOQpFQTVEVTNZTFNnc2dsQ0N5Nm1Ec1FuaTdDTFk1V3RRQUlYUlE0ekFtN1diYk5mYnpTM1lYbng5Zms1VXRUSS9mCklTZ2ZnRWNDZ1lFQXVoNW5TN3Vtc0xZZ21HRUhMemFodHEyT2FVOHdTYkZFTktQMlV3by9VRE04Y0NZa2RkVkQKc3Zxa3d1dTU4dGtWbnUwMWk2SFluRHZ3RW1JK253Uk4zd2VuVExMN0NPL003K1I0dHIzbFpidlZFSTNpQlFGMwpocHB5cjRmNnlIbCs0UWVtQXpZSWRGMkYyeFlaNkNPcjE5bm44aExKN0RBU1d6N09SQU5VK1NvPQotLS0tLUVORCBSU0EgUFJJVkFURSBLRVktLS0tLQo=
YAML
)"
export PYROMIND_SANDBOX_ACTOR_URL=http://127.0.0.1:8081
export PYROMIND_SANDBOX_ACTOR_TARGET="custom-user-1000063388/appv15"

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
