#!/usr/bin/env bash
# Disposable Milvus role launcher with dedicated Proxy host(s) for AWS benchmark clusters.
set -euo pipefail

role=${1:?usage: bash infra/deploy-milvus.sh ROLE}
run_id=${BENCH_RUN_ID:?set a unique BENCH_RUN_ID}
[[ $run_id =~ ^[a-z][a-z0-9-]{2,40}$ ]] || { echo "Invalid BENCH_RUN_ID" >&2; exit 2; }
label="search-node-article=$run_id"

if [[ $role == cleanup ]]; then
    for id in $(docker ps -aq --filter "label=$label"); do docker rm -f "$id"; done
    for volume in $(docker volume ls -q --filter "label=$label"); do docker volume rm "$volume"; done
    exit
fi

milvus='milvusdb/milvus:v3.0.5@sha256:b9b79b4a284b41cd12d60abc418310f84621fa4c977d409b38f501519a7ccf8a'
etcd='quay.io/coreos/etcd:v3.5.25@sha256:52f17f7e56e4f7239f0320dbfcbcc24721163d7d78ae710b466af3254ccf6366'
minio='milvusdb/minio:RELEASE.2024-12-18T13-15-44Z@sha256:1dce27c494a16bae114774f1cec295493f3613142713130c2d22dd5696be6ad3'
host_ip=${BENCH_PRIVATE_IP:?set this host private IP}
config_file=${BENCH_MILVUS_CONFIG:-$PWD/infra/milvus-single-segment.yaml}

container() {
    local name=$1
    shift
    docker run -d --label "$label" --name "$run_id-$name" --network host "$@"
}

volume() {
    docker volume create --label "$label" "$run_id-$1" > /dev/null
}

milvus_role() {
    local component=$1 metrics_port=$2
    shift 2
    local support_ip=${BENCH_SUPPORT_IP:?set Milvus support host private IP}
    container "$component" --security-opt seccomp=unconfined \
        -e "ETCD_ENDPOINTS=$support_ip:2379" -e "MINIO_ADDRESS=$support_ip:9000" \
        -e MINIO_REGION=us-east-1 -e MQ_TYPE=woodpecker -e WOODPECKER_STORAGE_TYPE=minio \
        -e "METRICS_PORT=$metrics_port" "$@" "$milvus" milvus run "$component"
}

case "$role" in
    milvus-support-core)
        volume etcd
        volume minio
        container etcd -v "$run_id-etcd:/etcd" "$etcd" etcd \
            --listen-client-urls "http://$host_ip:2379" --advertise-client-urls "http://$host_ip:2379" --data-dir=/etcd
        container minio -v "$run_id-minio:/data" \
            -e MINIO_ROOT_USER=minioadmin -e MINIO_ROOT_PASSWORD=minioadmin "$minio" minio server /data
        milvus_role mixcoord 9092 -v "$config_file:/milvus/configs/user.yaml:ro"
        milvus_role datanode 9093
        milvus_role streamingnode 9095 -v "$config_file:/milvus/configs/user.yaml:ro"
        ;;
    milvus-proxy)
        milvus_role proxy 9094
        ;;
    milvus-streaming)
        milvus_role streamingnode 9091 -v "$config_file:/milvus/configs/user.yaml:ro"
        ;;
    milvus-worker)
        milvus_role querynode 9091 --cpus "${BENCH_WORKER_CPUS:-2}" --memory "${BENCH_WORKER_MEMORY:-7g}"
        ;;
    *) echo "Unknown role: $role" >&2; exit 2 ;;
esac
