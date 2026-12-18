#!/usr/bin/env bash
# Disposable OpenSearch role launcher for AWS benchmark clusters.
set -euo pipefail

role=${1:?usage: bash infra/deploy-opensearch.sh ROLE}
run_id=${BENCH_RUN_ID:?set a unique BENCH_RUN_ID}
[[ $run_id =~ ^[a-z][a-z0-9-]{2,40}$ ]] || { echo "Invalid BENCH_RUN_ID" >&2; exit 2; }
label="search-node-article=$run_id"

if [[ $role == cleanup ]]; then
    for id in $(docker ps -aq --filter "label=$label"); do docker rm -f "$id"; done
    for volume in $(docker volume ls -q --filter "label=$label"); do docker volume rm "$volume"; done
    exit
fi

opensearch='opensearchproject/opensearch:3.6.0@sha256:b5dd1512af2a99748c942cfbbd7f32162623336b210667d0fc6333c6321f171d'
host_ip=${BENCH_PRIVATE_IP:?set this host private IP}

container() {
    local name=$1
    shift
    docker run -d --label "$label" --name "$run_id-$name" --network host "$@"
}

volume() {
    docker volume create --label "$label" "$run_id-$1" > /dev/null
}

os_role() {
    local name=$1 roles=$2 http=$3 transport=$4 heap=$5
    shift 5
    local support_ip=${BENCH_SUPPORT_IP:?set OpenSearch manager host private IP}
    volume "$name"
    container "$name" -v "$run_id-$name:/usr/share/opensearch/data" \
        -e "cluster.name=$run_id" -e "node.name=$name" -e "node.roles=$roles" \
        -e "network.host=$host_ip" -e "http.port=$http" -e "transport.port=$transport" \
        -e "discovery.seed_hosts=$support_ip:9300" -e "OPENSEARCH_JAVA_OPTS=-Xms$heap -Xmx$heap" \
        -e DISABLE_INSTALL_DEMO_CONFIG=true -e DISABLE_SECURITY_PLUGIN=true "$@" "$opensearch"
}

case "$role" in
    opensearch-support)
        os_role manager cluster_manager 9201 9300 1g -e cluster.initial_cluster_manager_nodes=manager
        os_role coordinator '[]' 9200 9301 "${BENCH_COORDINATOR_HEAP:-2g}"
        ;;
    worker-a|worker-b)
        os_role "$role" data 9200 9300 "${BENCH_WORKER_HEAP:-3g}" \
            --cpus "${BENCH_WORKER_CPUS:-2}" --memory "${BENCH_WORKER_MEMORY:-7g}"
        ;;
    *) echo "Unknown role: $role" >&2; exit 2 ;;
esac
