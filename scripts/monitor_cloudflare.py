"""Synthetic /api/* probe and Cloudflare GraphQL security/error monitor."""

import datetime
import json
import os
import sys
import urllib.error
import urllib.request

BASE_URL = os.environ.get("MONITOR_BASE_URL", "https://c4star.com").rstrip("/")
CF_API_TOKEN = os.environ.get("CF_API_TOKEN", "").strip()
CF_ZONE_ID = os.environ.get("CF_ZONE_ID", "").strip()
LOOKBACK_MINUTES = int(os.environ.get("LOOKBACK_MINUTES", "60"))
TIMEOUT_SEC = int(os.environ.get("MONITOR_TIMEOUT", "20"))


def _http_json(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    req_headers = {
        "User-Agent": "c4star-monitor/1.0",
        "Accept": "application/json",
    }
    if headers:
        req_headers.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    if not url.startswith(("https://", "http://")):
        raise ValueError(f"Unsupported URL scheme: {url}")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:  # nosec B310
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(body)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"{method} {url} -> HTTP {exc.code}: {body}") from exc


def run_synthetic_probe() -> list[str]:
    """Verify GET /api/info, GET /api/models, and POST /api/move succeed through Cloudflare."""
    errors = []

    try:
        status, info = _http_json(f"{BASE_URL}/api/info")
        print(f"[probe] GET /api/info -> HTTP {status} (version={info.get('version')})")
    except Exception as exc:
        errors.append(f"Synthetic /api/info failed: {exc}")

    model_name = None
    try:
        status, models_data = _http_json(f"{BASE_URL}/api/models")
        models = models_data.get("models") if isinstance(models_data, dict) else models_data
        if not models:
            errors.append(f"Synthetic /api/models returned empty list: {models_data}")
        else:
            model_name = models[0]
            print(f"[probe] GET /api/models -> HTTP {status} (using {model_name})")
    except Exception as exc:
        errors.append(f"Synthetic /api/models failed: {exc}")

    if model_name:
        move_payload = {
            "model": model_name,
            "board": [[0] * 7 for _ in range(6)],
            "current_player": 1,
            "simulations": 10,
            "difficulty": "hard",
        }
        try:
            status, move = _http_json(f"{BASE_URL}/api/move", method="POST", payload=move_payload)
            if "move" not in move:
                errors.append(f"Synthetic /api/move missing 'move' key: {move}")
            else:
                print(f"[probe] POST /api/move -> HTTP {status} (move={move.get('move')})")
        except Exception as exc:
            errors.append(f"Synthetic /api/move failed: {exc}")

    return errors


def run_cloudflare_graphql() -> list[str]:
    """Query Cloudflare GraphQL Analytics API for /api/* 403s, challenges, and 5xxs."""
    if not CF_API_TOKEN or not CF_ZONE_ID:
        print("[cf-graphql] Skipped (CF_API_TOKEN / CF_ZONE_ID not configured).")
        return []

    now = datetime.datetime.now(datetime.timezone.utc)
    since = (now - datetime.timedelta(minutes=LOOKBACK_MINUTES)).strftime("%Y-%m-%dT%H:%M:%SZ")
    until = now.strftime("%Y-%m-%dT%H:%M:%SZ")

    query = """
    query($zoneTag: string, $since: Time, $until: Time) {
      viewer {
        zones(filter: {zoneTag: $zoneTag}) {
          firewallEventsAdaptive(
            filter: {
              datetime_geq: $since,
              datetime_leq: $until,
              clientRequestPath_like: "/api/%"
            },
            limit: 50,
            orderBy: [datetime_DESC]
          ) {
            action
            source
            clientRequestHTTPMethodName
            clientRequestPath
            clientCountryName
            datetime
          }
          httpRequestsAdaptiveGroups(
            filter: {
              datetime_geq: $since,
              datetime_leq: $until,
              clientRequestPath_like: "/api/%",
              edgeResponseStatus_in: [403, 500, 502, 503, 504]
            },
            limit: 20
          ) {
            count
            dimensions {
              edgeResponseStatus
              clientRequestPath
            }
          }
        }
      }
    }
    """
    status, resp = _http_json(
        "https://api.cloudflare.com/client/v4/graphql",
        method="POST",
        payload={"query": query, "variables": {"zoneTag": CF_ZONE_ID, "since": since, "until": until}},
        headers={"Authorization": f"Bearer {CF_API_TOKEN}"},
    )
    if resp.get("errors"):
        return [f"Cloudflare GraphQL error (HTTP {status}): {resp['errors']}"]

    zones = resp.get("data", {}).get("viewer", {}).get("zones", [])
    if not zones:
        return ["Cloudflare GraphQL returned no zone data (check CF_ZONE_ID)."]

    fw_events = zones[0].get("firewallEventsAdaptive", [])
    err_groups = zones[0].get("httpRequestsAdaptiveGroups", [])

    errors = []
    blocking_actions = {"block", "managed_challenge", "js_challenge", "challenge"}
    blocked = [e for e in fw_events if e.get("action") in blocking_actions]
    if blocked:
        errors.append(f"Cloudflare blocked/challenged {len(blocked)} /api/* request(s) in last {LOOKBACK_MINUTES}m: {blocked[:5]}")
    else:
        print(f"[cf-graphql] 0 blocked/challenged /api/* firewall events in last {LOOKBACK_MINUTES}m.")

    for g in err_groups:
        cnt = g.get("count", 0)
        dims = g.get("dimensions", {})
        code = dims.get("edgeResponseStatus")
        path = dims.get("clientRequestPath")
        print(f"[cf-graphql] {path} -> HTTP {code} x{cnt}")
        if code == 403 or cnt >= 5:
            errors.append(f"Cloudflare /api/* HTTP {code} x{cnt} on {path} in last {LOOKBACK_MINUTES}m")

    return errors


def report_to_gcp_logging(errors: list[str]) -> None:
    """Optionally emit an ERROR log entry to GCP Cloud Logging so connect4-error alerts."""
    if not errors:
        return
    try:
        from google.cloud import logging as cloud_logging
        client = cloud_logging.Client()
        logger = client.logger("cloudflare-monitor")
        resource = cloud_logging.Resource(
            type="gce_instance",
            labels={
                "project_id": os.environ.get("GCP_PROJECT_ID", "gen-lang-client-0269772194"),
                "instance_id": "c4star-monitor",
                "zone": "asia-southeast1-b",
            },
        )
        logger.log_text("\n".join(errors), severity="ERROR", resource=resource)
        print("[gcp-logging] Sent ERROR entry to Cloud Logging.")
    except Exception as exc:
        print(f"[gcp-logging] Skipped ({exc}).")


def main() -> int:
    errors = []
    errors.extend(run_synthetic_probe())
    errors.extend(run_cloudflare_graphql())

    if errors:
        print("\nMONITORING FAILURES:")
        for err in errors:
            print(f" - {err}")
        report_to_gcp_logging(errors)
        return 1

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
